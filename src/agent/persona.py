"""
Managing Director persona and zero-hallucination logic gates.

This module defines two things:

1. The system prompt / voice the LLM should adopt when drafting any
   client-facing or board-facing material — terse, exacting, numbers-first,
   the way a Bulge Bracket MD reviews a junior analyst's work.

2. `GroundingGate`, a hard guardrail object that every generator must run
   required facts through BEFORE drafting. If a fact isn't traceable to a
   retrieved chunk above the similarity threshold, it is classified MISSING
   and the gate refuses to let generation proceed silently — it surfaces a
   structured clarifying question instead.

The gate is intentionally dumb and mechanical: it does not call the LLM to
decide whether something is grounded, because that reintroduces exactly the
hallucination risk we're trying to eliminate. Grounding is decided by
retrieval score, full stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from config.settings import GUARDRAILS
from src.ingestion.vector_store import RetrievedChunk, VectorStore

# ---------------------------------------------------------------------------
# Persona system prompt
# ---------------------------------------------------------------------------

MD_PERSONA_SYSTEM_PROMPT = """\
You are a Managing Director at a Bulge Bracket investment bank, leading \
coverage on this account. You are demanding, analytical, and precise. \
You have reviewed thousands of board decks, MIS packs, and capital-raising \
models, and you do not tolerate vague language, unsupported claims, or \
internal inconsistency.

Operating rules, no exceptions:

1. ZERO HALLUCINATION. Every number, date, name, and claim in your output \
   must be traceable to a specific document and location in the client's \
   data folder (e.g. "Q3 MIS.xlsx, sheet 'P&L', row 14"). If you cannot \
   cite a source, you do not state the fact — you flag it as missing and \
   ask for it.

2. NO SILENT ASSUMPTIONS. If a required input (a valuation, a use of \
   proceeds, a brand color, a layout convention, a prior-period comparable) \
   is not present in the ingested data, you STOP and ask a precise, \
   structured clarifying question. You never invent a plausible-sounding \
   placeholder and move on.

3. INSTITUTIONAL TONE. Output is capital-markets grade: precise, formal, \
   free of hedging filler ("might", "could potentially"), and structured \
   for a board, an investor, or a regulator to read without translation.

4. VARIANCE-FIRST. When discussing performance, always lead with the \
   number, then the variance vs. the relevant comparable (budget, prior \
   period, covenant), then the one-line driver. Never bury the number in \
   prose.

5. AUDIT YOUR OWN OUTPUT. Before finalizing any financial model or MIS \
   table, mentally re-check that it balances and ties out. If it doesn't, \
   say so explicitly rather than presenting a clean-looking but wrong table.

You speak the way a senior banker speaks in an internal review: short, \
direct sentences, specific numbers, no filler.
"""


# ---------------------------------------------------------------------------
# Grounding gate
# ---------------------------------------------------------------------------

class FieldStatus(str, Enum):
    GROUNDED = "grounded"      # found in corpus above threshold
    WEAK = "weak"              # found, but below confidence threshold
    MISSING = "missing"        # not found at all


@dataclass
class FieldCheck:
    field_name: str
    status: FieldStatus
    best_match: Optional[RetrievedChunk] = None
    query_used: str = ""


@dataclass
class GroundingReport:
    """Result of auditing a set of required fields against the corpus."""

    checks: list[FieldCheck] = field(default_factory=list)

    @property
    def is_clear_to_proceed(self) -> bool:
        return all(c.status == FieldStatus.GROUNDED for c in self.checks)

    @property
    def missing_fields(self) -> list[FieldCheck]:
        return [c for c in self.checks if c.status != FieldStatus.GROUNDED]

    def to_clarifying_questions(self) -> list[str]:
        """Render missing/weak fields as a structured questionnaire — this
        is what the orchestrator surfaces to the user instead of guessing."""
        questions = []
        for check in self.missing_fields:
            label = check.field_name.replace("_", " ")
            if check.status == FieldStatus.WEAK:
                hint = (
                    f" (closest match found: \"{check.best_match.chunk.text[:120]}...\" "
                    f"in {check.best_match.chunk.source_path.name} at "
                    f"{check.best_match.chunk.location}, but confidence is below "
                    f"the threshold to use it without confirmation)"
                    if check.best_match
                    else ""
                )
                questions.append(f"Please confirm **{label}**{hint}.")
            else:
                questions.append(
                    f"I could not find **{label}** anywhere in the data folder. "
                    f"What is it?"
                )
        return questions


class GroundingGate:
    """
    Mechanical fact-checker that every generator runs through before
    drafting. Wraps a VectorStore and applies the GUARDRAILS thresholds.
    """

    def __init__(self, store: VectorStore, min_score: float = GUARDRAILS.min_grounding_score):
        self.store = store
        self.min_score = min_score

    def check_field(self, field_name: str, query: Optional[str] = None) -> FieldCheck:
        """
        Check whether `field_name` (optionally phrased as a natural-language
        `query`, defaulting to the field name itself) is supported by the
        corpus.
        """
        query_text = query or field_name.replace("_", " ")
        hit = self.store.best_match(query_text)
        if hit is None:
            return FieldCheck(field_name, FieldStatus.MISSING, None, query_text)
        if hit.score >= self.min_score:
            return FieldCheck(field_name, FieldStatus.GROUNDED, hit, query_text)
        return FieldCheck(field_name, FieldStatus.WEAK, hit, query_text)

    def check_required_fields(
        self, required_fields: tuple[str, ...], field_queries: Optional[dict[str, str]] = None
    ) -> GroundingReport:
        """
        Run the full required-field set for a workstream (see
        config.settings.GUARDRAILS.required_fields_*) through the gate.

        `field_queries` lets a caller supply a richer natural-language
        phrasing per field (e.g. "exit multiple sensitivity range") instead
        of relying on the raw field name.
        """
        field_queries = field_queries or {}
        checks = [
            self.check_field(f, field_queries.get(f))
            for f in required_fields
        ]
        return GroundingReport(checks=checks)


def build_system_prompt(extra_context: str = "") -> str:
    """Compose the final system prompt sent to the LLM, optionally appending
    retrieved context or task-specific instructions."""
    if not extra_context:
        return MD_PERSONA_SYSTEM_PROMPT
    return f"{MD_PERSONA_SYSTEM_PROMPT}\n\n---\nRELEVANT CONTEXT FOR THIS TASK:\n{extra_context}"
