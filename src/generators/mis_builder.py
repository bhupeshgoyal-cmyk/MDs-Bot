"""
OUTCOME 1: Investor MIS (Management Information System) report builder.

Aggregates operational/financial KPIs retrieved from the ingestion engine
into a professional, board-ready MIS pack: executive summary, variance
analysis (actual vs. budget vs. prior period), and performance commentary.

Design intent: this module never invents a KPI value. Every figure must
arrive via `src.agent.extraction.extract_kpis()` (grounded retrieval +
schema-constrained LLM extraction, never a guess) or be explicitly passed
in by the caller after the orchestrator's GroundingGate has confirmed it's
either grounded in the corpus or supplied by the user. Past MIS documents
in data_source/mis/ are mined for the client's own formatting conventions
(section order, terminology, rounding) so the output matches what the
client has produced before, rather than imposing a generic template.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Optional

from config.settings import OUTPUT_DIR
from src.agent.persona import GroundingGate, build_system_prompt
from src.ingestion.vector_store import VectorStore


class VarianceDirection(str, Enum):
    FAVORABLE = "favorable"
    UNFAVORABLE = "unfavorable"
    FLAT = "flat"


@dataclass
class KPIValue:
    """A single KPI for a single period, with full source attribution."""

    name: str                      # e.g. "Revenue", "EBITDA", "Cash Balance"
    period: str                    # e.g. "Q3 FY25", "Jun-2026"
    value: float
    unit: str = "currency"         # "currency" | "percent" | "count" | "ratio"
    source_document: str = ""
    source_location: str = ""


@dataclass
class VarianceResult:
    kpi_name: str
    period: str
    actual: float
    comparable: float
    comparable_label: str          # "Budget" | "Prior Period" | "Prior Year"
    delta_abs: float
    delta_pct: Optional[float]
    direction: VarianceDirection


@dataclass
class MISReport:
    """Fully assembled MIS pack, ready to render to a document/deck."""

    period_label: str
    executive_summary: list[str] = field(default_factory=list)
    kpi_table: list[KPIValue] = field(default_factory=list)
    variances: list[VarianceResult] = field(default_factory=list)
    commentary: list[str] = field(default_factory=list)
    generated_on: date = field(default_factory=date.today)

    def render_text(self) -> str:
        lines = [f"INVESTOR MIS — {self.period_label}", f"Generated: {self.generated_on.isoformat()}", ""]
        lines.append("EXECUTIVE SUMMARY")
        lines.extend(f"- {line}" for line in self.executive_summary)
        lines.append("")

        if self.kpi_table:
            lines.append("KPI TABLE")
            for kpi in self.kpi_table:
                source = f" [{kpi.source_document} :: {kpi.source_location}]" if kpi.source_document else ""
                lines.append(f"- {kpi.name}: {kpi.value:,.2f}{source}")
            lines.append("")

        if self.commentary:
            lines.append("PERFORMANCE COMMENTARY")
            lines.extend(f"- {line}" for line in self.commentary)
            lines.append("")

        return "\n".join(lines)


class MISBuilder:
    """
    Builds investor MIS reports from ingested operational/financial data.

    Usage:
        builder = MISBuilder(store, gate)
        kpis = extract_kpis(store, llm, period="Q3 FY25")  # src.agent.extraction
        report = builder.build_report(period="Q3 FY25", kpis=kpis.value, prior_kpis=prior_kpis.value)
    """

    # KPIs that should always be present in a baseline MIS. Mirrors
    # config.settings.GUARDRAILS.required_fields_mis but expressed as
    # human labels for retrieval queries.
    CORE_KPI_QUERIES = {
        "revenue": "total revenue for the period",
        "ebitda": "EBITDA for the period",
        "cash_balance": "closing cash balance",
        "gross_margin": "gross margin percentage",
        "net_burn": "net cash burn for the period",
        "headcount": "total headcount",
    }

    def __init__(self, store: VectorStore, gate: Optional[GroundingGate] = None, output_dir: Path = OUTPUT_DIR):
        self.store = store
        self.gate = gate
        self.output_dir = output_dir

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def find_prior_template(self) -> Optional[str]:
        """
        Cross-reference past MIS documents to infer the client's preferred
        section ordering / terminology, so generated reports match house
        style rather than a generic template.

        Returns the raw text of the most structurally relevant prior MIS
        chunk, or None if no prior MIS exists in the corpus (in which case
        the orchestrator should ask the user for a template/example).
        """
        hit = self.store.best_match("monthly MIS report executive summary structure")
        return hit.chunk.text if hit else None

    # ------------------------------------------------------------------
    # Variance analysis
    # ------------------------------------------------------------------

    @staticmethod
    def compute_variance(
        kpi_name: str,
        period: str,
        actual: float,
        comparable: float,
        comparable_label: str,
        higher_is_favorable: bool = True,
    ) -> VarianceResult:
        delta_abs = actual - comparable
        delta_pct = (delta_abs / comparable) if comparable not in (0, None) else None

        if delta_abs == 0:
            direction = VarianceDirection.FLAT
        elif (delta_abs > 0) == higher_is_favorable:
            direction = VarianceDirection.FAVORABLE
        else:
            direction = VarianceDirection.UNFAVORABLE

        return VarianceResult(
            kpi_name=kpi_name,
            period=period,
            actual=actual,
            comparable=comparable,
            comparable_label=comparable_label,
            delta_abs=delta_abs,
            delta_pct=delta_pct,
            direction=direction,
        )

    def compute_all_variances(
        self,
        current_kpis: list[KPIValue],
        comparable_kpis: list[KPIValue],
        comparable_label: str = "Prior Period",
        unfavorable_if_higher: tuple[str, ...] = ("net_burn",),
    ) -> list[VarianceResult]:
        comparable_by_name = {k.name: k for k in comparable_kpis}
        results = []
        for kpi in current_kpis:
            comparable = comparable_by_name.get(kpi.name)
            if comparable is None:
                continue
            results.append(
                self.compute_variance(
                    kpi_name=kpi.name,
                    period=kpi.period,
                    actual=kpi.value,
                    comparable=comparable.value,
                    comparable_label=comparable_label,
                    higher_is_favorable=kpi.name not in unfavorable_if_higher,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Commentary generation (LLM hand-off point)
    # ------------------------------------------------------------------

    def draft_commentary(self, variances: list[VarianceResult], llm: Optional["LLMClient"] = None) -> list[str]:
        """
        Produce one variance-first commentary line per KPI, in the MD
        persona's voice (number -> variance -> driver).

        The number/variance/direction segment is always Python-computed
        and interpolated verbatim — the LLM never touches it, so there is
        no path for a hallucinated figure in the part of the line that
        matters most. Only the driver clause is LLM-drafted, and only from
        retrieved commentary/notes text; if no supporting text is found for
        a given KPI, the line says so explicitly rather than inventing a
        plausible-sounding cause.

        If `llm` is None (e.g. no ANTHROPIC_API_KEY configured), falls back
        to the unconfirmed-driver stub so the rest of the pipeline still
        works without an LLM.
        """
        lines = []
        for v in variances:
            sign = "+" if v.delta_abs >= 0 else ""
            pct = f" ({sign}{v.delta_pct:.1%})" if v.delta_pct is not None else ""
            prefix = (
                f"{v.kpi_name.upper()}: {v.actual:,.0f} vs. {v.comparable_label} "
                f"{v.comparable:,.0f}{pct} — {v.direction.value}."
            )
            driver = self._draft_driver_clause(v, llm) if llm is not None else (
                "[DRIVER UNCONFIRMED — retrieve supporting commentary before finalizing]"
            )
            lines.append(f"{prefix} {driver}")
        return lines

    def _draft_driver_clause(self, variance: VarianceResult, llm: "LLMClient") -> str:
        from src.agent.llm_client import LLMError, LLMMalformedOutputError

        hits = self.store.query(
            f"driver reason explanation for {variance.kpi_name} variance {variance.period}", top_k=5
        )
        context = "\n\n".join(f"[{h.chunk.source_path.name} :: {h.chunk.location}]\n{h.chunk.text}" for h in hits)
        payload = (
            f"KPI: {variance.kpi_name}\nPeriod: {variance.period}\n"
            f"Direction: {variance.direction.value}\n\n"
            f"Retrieved notes/commentary context:\n{context or '(none found)'}\n\n"
            "Write ONE short clause (no more than 20 words) stating the driver behind this "
            "variance, using ONLY what's stated in the context above. If the context does not "
            "state a driver for this specific KPI/period, respond with exactly: "
            "[DRIVER UNCONFIRMED — retrieve supporting commentary before finalizing]"
        )
        try:
            return llm.draft_prose(build_system_prompt(), payload)
        except (LLMError, LLMMalformedOutputError):
            return "[DRIVER UNCONFIRMED — retrieve supporting commentary before finalizing]"

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------

    def build_report(
        self,
        period: str,
        kpis: list[KPIValue],
        prior_kpis: Optional[list[KPIValue]] = None,
        comparable_label: str = "Prior Period",
        llm: Optional["LLMClient"] = None,
    ) -> MISReport:
        variances = (
            self.compute_all_variances(kpis, prior_kpis, comparable_label)
            if prior_kpis
            else []
        )
        commentary = self.draft_commentary(variances, llm=llm) if variances else []
        exec_summary = [
            f"Period: {period}",
            f"KPIs tracked: {len(kpis)}",
            f"Variances flagged: {len(variances)} "
            f"({sum(1 for v in variances if v.direction == VarianceDirection.UNFAVORABLE)} unfavorable)",
        ]
        return MISReport(
            period_label=period,
            executive_summary=exec_summary,
            kpi_table=kpis,
            variances=variances,
            commentary=commentary,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, report: MISReport, filename: str) -> Path:
        """Renders the report to readable text and writes it to
        OUTPUT_DIR. MIS packs are tabular/text-first artifacts in most
        client workflows — a deck-ifying step belongs to DeckBuilder, not
        here, if a slide version is also wanted."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not filename.lower().endswith(".txt"):
            filename += ".txt"
        out_path = self.output_dir / filename
        out_path.write_text(report.render_text(), encoding="utf-8")
        return out_path
