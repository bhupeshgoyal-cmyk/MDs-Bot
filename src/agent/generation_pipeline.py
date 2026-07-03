"""
Dispatches a ready-to-generate RoutingDecision to the right generator,
running the matching extraction step first.

Every pipeline function follows the same shape: extract -> if anything's
missing, return clarifying questions and DO NOT call the generator -> else
call the generator and its persistence method -> catch the generator's own
guardrail exceptions (BalanceCheckError, announcement ValueError/RuntimeError)
and report "generation blocked: <reason>" rather than a stack trace, since
those are expected outcomes (the mechanical backstops working as designed),
not bugs. Nothing is ever partially written: generators only persist after
full success, so a failure here never leaves a corrupt file in outputs/.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.agent import extraction
from src.agent.llm_client import LLMClient
from src.agent.orchestrator import Orchestrator, Workstream
from src.generators.announcement_builder import AnnouncementBuilder, EventType
from src.generators.deck_builder import DeckStructure
from src.generators.html_deck_builder import HtmlDeckBuilder
from src.generators.html_deck_converter import html_deck_to_pptx
from src.ingestion.brand_loader import DEFAULT_INVESTOR_PLAYBOOK
from src.generators.mis_builder import MISBuilder
from src.generators.model_builder import BalanceCheckError, FinancialModelEngine


@dataclass
class GenerationResult:
    success: bool
    output_path: Optional[Path] = None
    message: str = ""
    clarifying_questions: list[str] = field(default_factory=list)
    # Parallel to clarifying_questions, same order — the literal field name
    # (e.g. "revenue", "company_name") each question is about, so a caller
    # can capture the user's next answer back into known_fields under the
    # correct key instead of a meaningless placeholder.
    missing_field_names: list[str] = field(default_factory=list)
    # Additional artifacts produced alongside the primary output_path — e.g.
    # the deck pipeline emits an HTML preview next to the .pptx. Callers
    # (CLI/Streamlit) offer each as a separate download.
    extra_output_paths: list[Path] = field(default_factory=list)


_EVENT_TYPE_PATTERNS: dict[EventType, list[str]] = {
    EventType.FUNDING_ROUND: [r"funding round", r"series [a-z]\b", r"equity raise"],
    EventType.DEBT_FACILITY_CLOSURE: [r"debt facility", r"credit facility", r"loan closing"],
    EventType.STRATEGIC_PIVOT: [r"strategic pivot", r"\bpivot\b"],
    EventType.MANAGEMENT_CHANGE: [r"management change", r"new ceo", r"\bappoint"],
    EventType.INVESTOR_UPDATE: [r"investor update"],
}


def _classify_event_type(user_message: str) -> EventType:
    text = user_message.lower()
    for event_type, patterns in _EVENT_TYPE_PATTERNS.items():
        if any(re.search(p, text) for p in patterns):
            return event_type
    return EventType.OTHER_MATERIAL_EVENT


def _resolve_company_name(orch: Orchestrator, llm: LLMClient, known_fields: dict[str, str]) -> Optional[str]:
    if "company_name" in known_fields:
        return known_fields["company_name"]
    # Soft inference (identity of the corpus), not the strict scalar extractor —
    # the latter returns null on stricter models and produced decks titled
    # "Company". Fall back to the strict extractor only if inference is unsure.
    return (
        extraction.infer_company_name(orch.store, llm)
        or extraction.extract_text_field(orch.store, llm, "company_name", "company name")
    )


# ---------------------------------------------------------------------------
# (1) MIS
# ---------------------------------------------------------------------------

def run_mis_pipeline(orch: Orchestrator, llm: LLMClient, known_fields: dict[str, str]) -> GenerationResult:
    period = extraction.extract_period(orch.store, llm, known_fields)
    if not period:
        return GenerationResult(
            success=False,
            clarifying_questions=["What period is this MIS for (e.g. 'Q3 FY25', 'March 2026')?"],
            missing_field_names=["period"],
        )

    outcome = extraction.extract_kpis(
        orch.store, llm, period,
        extra_kpi_queries=extraction.MIS_EXTRA_KPI_QUERIES,
        source_filter=extraction.MIS_SOURCE_HINT,
    )
    if not outcome.is_complete:
        return GenerationResult(
            success=False,
            clarifying_questions=[
                f"Could not extract a literal value for **{f}** for {period} — what is it?"
                for f in outcome.missing_fields
            ],
            missing_field_names=list(outcome.missing_fields),
        )

    builder = MISBuilder(orch.store, orch.gate)

    prior_period = extraction.extract_text_field(
        orch.store, llm, "prior_period", "prior comparable reporting period (previous month/quarter)"
    )
    prior_kpis = None
    if prior_period:
        prior_outcome = extraction.extract_kpis(
            orch.store, llm, prior_period,
            extra_kpi_queries=extraction.MIS_EXTRA_KPI_QUERIES,
            source_filter=extraction.MIS_SOURCE_HINT,
        )
        prior_kpis = prior_outcome.value or None

    report = builder.build_report(period=period, kpis=outcome.value, prior_kpis=prior_kpis, llm=llm)
    path = builder.save(report, filename=f"MIS_{period.replace(' ', '_')}")
    return GenerationResult(success=True, output_path=path, message=f"MIS report saved to {path}")


# ---------------------------------------------------------------------------
# (2) Deck
# ---------------------------------------------------------------------------

def _emit_deck(structure: DeckStructure, brand, stem: str) -> tuple[Path, Path]:
    """The two-stage deck emission: (1) render the grounded DeckStructure to a
    branded HTML preview, then (2) convert that HTML file into the native
    .pptx. Returns (html_path, pptx_path). The .pptx is genuinely built from
    the HTML file on disk (html_deck_to_pptx parses it back), so an edited HTML
    re-converted later yields a matching deck."""
    html_path = HtmlDeckBuilder(brand=brand).build_html_deck(structure, filename=f"{stem}.html")
    pptx_path = html_deck_to_pptx(html_path, brand=brand, filename=f"{stem}.pptx")
    return html_path, pptx_path


def _section_has_content(section) -> bool:
    """True if a drafted deck section carries any real content (bullets, a
    table, or a populated callout) — i.e. not a bare DATA MISSING slide."""
    return bool(section.bullets or section.table_rows or section.callout_value)


def run_deck_pipeline(
    orch: Orchestrator, llm: LLMClient, known_fields: dict[str, str], user_message: str
) -> GenerationResult:
    """
    Builds the deck in two explicit stages (see _emit_deck): first an HTML
    version of the presentation, then a PowerPoint converted FROM that HTML.

    The slide flow is the brand bible's own resolved playbook when available,
    else the built-in DEFAULT_INVESTOR_PLAYBOOK — but in BOTH cases every
    section is drafted by the same grounded, per-section synthesis
    (extraction.draft_deck_section). There is no blank-scaffold path: a deck
    is always assembled section-by-section from real retrieved data, so the
    output reflects what the data source actually supports rather than empty
    placeholders.
    """
    company_name = _resolve_company_name(orch, llm, known_fields) or "Company"

    # Pick the deck structure: the brand bible's own playbook if it resolved,
    # otherwise the built-in DEFAULT_INVESTOR_PLAYBOOK. Either way the deck is
    # built by the SAME per-section synthesis (extraction.draft_deck_section) —
    # there is no longer a separate "blank scaffold" path. Each section is an
    # independent, grounded sub-task: retrieve for that topic, then draft only
    # what the data supports.
    playbooks = orch.get_resolved_deck_playbooks(llm)
    playbook = Orchestrator.select_deck_variant(user_message, playbooks) or DEFAULT_INVESTOR_PLAYBOOK
    brand = orch.get_effective_brand_style()

    period = extraction.extract_period(orch.store, llm, known_fields)
    sections = [
        extraction.draft_deck_section(orch.store, llm, spec, company_name, period=period)
        for spec in playbook.sections
    ]
    for section in sections:
        if section.title.lower() in ("cover", "title"):
            section.title = company_name
            section.subtitle = playbook.label

    # If EVERY section came back empty, do not emit a silently-blank deck and
    # report it as success. An all-empty result across a 10-14 section deck
    # almost always means the LLM calls are systematically failing (e.g. the
    # selected model rejected the requests, an auth/rate-limit error, or the
    # corpus is empty) — not that the data genuinely has nothing for any
    # section. Surface that as an actionable error instead. (Individual empty
    # sections in an otherwise-populated deck remain honest DATA MISSING
    # placeholders, as before.)
    if not any(_section_has_content(s) for s in sections):
        return GenerationResult(
            success=False,
            message=(
                "Every deck section came back empty — no content could be grounded. "
                "This usually means the selected model rejected the requests or the API "
                "call failed (check the model selection and ANTHROPIC_API_KEY), not that "
                "the data source is missing everything. No deck was written."
            ),
        )

    html_path, pptx_path = _emit_deck(structure=DeckStructure(sections=sections), brand=brand, stem=f"{company_name}_deck")
    return GenerationResult(
        success=True,
        output_path=pptx_path,
        extra_output_paths=[html_path],
        message=(
            f"Deck generated in two stages — PowerPoint: {pptx_path.name} "
            f"(converted from HTML preview: {html_path.name}). Saved to {pptx_path.parent}."
        ),
    )


# ---------------------------------------------------------------------------
# (3) Announcement
# ---------------------------------------------------------------------------

_DRAFT_METHOD_BY_EVENT = {
    EventType.FUNDING_ROUND: "draft_funding_round_announcement",
    EventType.DEBT_FACILITY_CLOSURE: "draft_debt_facility_announcement",
    EventType.STRATEGIC_PIVOT: "draft_strategic_pivot_announcement",
    EventType.INVESTOR_UPDATE: "draft_investor_update",
}


def run_announcement_pipeline(
    orch: Orchestrator, llm: LLMClient, known_fields: dict[str, str], user_message: str
) -> GenerationResult:
    event_type = _classify_event_type(user_message)
    method_name = _DRAFT_METHOD_BY_EVENT.get(event_type)
    if method_name is None:
        return GenerationResult(
            success=False,
            message=(
                f"'{event_type.value}' announcements aren't wired to a drafting method yet "
                f"(only funding rounds, debt facility closures, strategic pivots, and routine "
                f"investor updates are). Please rephrase the request to match one of those."
            ),
        )

    company_name = _resolve_company_name(orch, llm, known_fields)
    if not company_name:
        return GenerationResult(
            success=False,
            clarifying_questions=["What is the company name for this announcement?"],
            missing_field_names=["company_name"],
        )

    outcome = extraction.extract_announcement_data(orch.store, llm, event_type, known_fields, company_name)
    if not outcome.is_complete:
        return GenerationResult(
            success=False,
            clarifying_questions=[
                f"Could not determine **{f}** for this {event_type.value.replace('_', ' ')} "
                f"announcement — what is it?"
                for f in outcome.missing_fields
            ],
            missing_field_names=list(outcome.missing_fields),
        )

    builder = AnnouncementBuilder()
    draft_method = getattr(builder, method_name)
    try:
        draft = draft_method(outcome.value, company_name, llm=llm)
        path = builder.save(draft, filename=f"{company_name}_{event_type.value}")
    except (ValueError, RuntimeError) as exc:
        return GenerationResult(success=False, message=f"generation blocked: {exc}")

    return GenerationResult(success=True, output_path=path, message=f"Announcement saved to {path}")


# ---------------------------------------------------------------------------
# (4) Capital-raise models
# ---------------------------------------------------------------------------

def run_model_pipeline(
    orch: Orchestrator, llm: LLMClient, known_fields: dict[str, str], workstream: Workstream
) -> GenerationResult:
    company_name = _resolve_company_name(orch, llm, known_fields) or "Company"
    engine = FinancialModelEngine(company_name=company_name)

    if workstream == Workstream.EQUITY_MODEL:
        outcome = extraction.extract_model_assumptions(orch.store, llm, known_fields)
        if not outcome.is_complete:
            return GenerationResult(
                success=False,
                clarifying_questions=[
                    f"Could not determine **{f}** for the equity model — what is it?" for f in outcome.missing_fields
                ],
                missing_field_names=list(outcome.missing_fields),
            )
        engine.generate_equity_projections(outcome.value)
        filename = f"{company_name}_equity_model"
    else:
        debt_outcome = extraction.extract_debt_assumptions(orch.store, llm, known_fields)
        if not debt_outcome.is_complete:
            return GenerationResult(
                success=False,
                clarifying_questions=[
                    f"Could not determine **{f}** for the debt schedule — what is it?"
                    for f in debt_outcome.missing_fields
                ],
                missing_field_names=list(debt_outcome.missing_fields),
            )
        engine.generate_debt_sizing(debt_outcome.value)
        filename = f"{company_name}_debt_schedule"

    try:
        path = engine.save(filename)
    except BalanceCheckError as exc:
        return GenerationResult(success=False, message=f"generation blocked: {exc}")

    return GenerationResult(success=True, output_path=path, message=f"Model saved to {path}")


# ---------------------------------------------------------------------------
# Top-level dispatch
# ---------------------------------------------------------------------------

def run_generation(
    orch: Orchestrator,
    llm: LLMClient,
    workstream: Workstream,
    known_fields: dict[str, str],
    user_message: str,
) -> GenerationResult:
    """
    Single chokepoint for every workstream's pipeline. The individual
    pipeline functions only guard their own known failure modes
    (BalanceCheckError, the announcement compliance ValueError/RuntimeError)
    around their *final* save/draft step — earlier generator calls
    (DeckBuilder.generate_pitch_deck, MISBuilder.build_report,
    FinancialModelEngine.generate_equity_projections, etc.) are not
    individually wrapped. Anything unexpected from any of them is caught
    here so it always comes back as a clean GenerationResult, never a raw
    traceback — a frontend (main.py, app.py) depends on this function
    always returning rather than raising, since an uncaught exception mid
    pipeline would abort the caller before it can persist updated
    conversation state (see conversation.handle_turn).
    """
    try:
        if workstream == Workstream.MIS:
            return run_mis_pipeline(orch, llm, known_fields)
        if workstream == Workstream.DECK:
            return run_deck_pipeline(orch, llm, known_fields, user_message)
        if workstream == Workstream.ANNOUNCEMENT:
            return run_announcement_pipeline(orch, llm, known_fields, user_message)
        if workstream in (Workstream.EQUITY_MODEL, Workstream.DEBT_MODEL):
            return run_model_pipeline(orch, llm, known_fields, workstream)
        return GenerationResult(success=False, message=f"No generation pipeline for workstream {workstream.value}.")
    except Exception as exc:  # noqa: BLE001 - last-resort containment, see docstring
        return GenerationResult(success=False, message=f"generation failed unexpectedly: {exc}")
