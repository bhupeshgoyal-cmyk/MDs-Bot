"""
Frontend-agnostic conversation/turn logic for the MD Agent.

Both the CLI (main.py) and the Streamlit UI (app.py) share this module, so
"ask one required-field clarifying question at a time, capture the
answer, then dispatch to generation" exists in exactly one place.
Frontends only handle rendering — printing for the CLI, st.chat_message
for Streamlit — never the turn logic itself.

Brand style and deck-template choice are NOT part of this question queue
— both are resolved automatically (see Orchestrator._augment_deck_decision
and brand_loader.resolve_brand_style) rather than asked, since they're
inferable defaults, not hard facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.agent import generation_pipeline
from src.agent.llm_client import LLMClient
from src.agent.orchestrator import Orchestrator, RoutingDecision, Workstream


@dataclass
class PendingQuestions:
    """Tracks exactly which 'slots' remain to be filled, in the same order
    they were printed, and how many have been answered so far. Each turn
    while this is active consumes the user's entire input as the answer
    to the NEXT unanswered slot — this advances one question per turn
    rather than expecting every answer pasted/typed at once, since neither
    a CLI input() call nor a chat_input submission ever returns more than
    one message at a time."""

    original_message: str
    workstream: Workstream
    question_texts: list[str] = field(default_factory=list)  # parallel to slots, for re-prompting
    required_field_names: list[str] = field(default_factory=list)
    answered_count: int = 0

    @property
    def slots(self) -> list[str]:
        return list(self.required_field_names)

    @property
    def is_complete(self) -> bool:
        return self.answered_count >= len(self.slots)

    @property
    def next_question(self) -> Optional[str]:
        if self.is_complete or self.answered_count >= len(self.question_texts):
            return None
        return self.question_texts[self.answered_count]

    def apply_next_answer(self, answer: str, known_fields: dict[str, str]) -> None:
        slot = self.slots[self.answered_count]
        known_fields[slot] = answer
        self.answered_count += 1


def build_pending(decision: RoutingDecision, user_message: str) -> Optional[PendingQuestions]:
    """Derive the ordered answer-slot plan for a decision's required-field
    clarifying questions (one slot per missing field, in the same order
    GroundingGate reported them).

    Returns None if there's nothing with a structured slot to capture
    (e.g. an UNKNOWN-intent "be more specific" prompt) — the caller should
    treat the next input as a fresh message in that case, not an answer.
    """
    if not decision.clarifying_questions:
        return None

    required_field_names = (
        [c.field_name for c in decision.grounding_report.missing_fields] if decision.grounding_report else []
    )
    question_texts = list(decision.clarifying_questions[: len(required_field_names)])

    pending = PendingQuestions(
        original_message=user_message,
        workstream=decision.workstream,
        question_texts=question_texts,
        required_field_names=required_field_names,
    )
    return pending if pending.slots else None


def build_pending_from_generation_gap(
    result: generation_pipeline.GenerationResult, workstream: Workstream, user_message: str
) -> PendingQuestions:
    """Extraction found a gap the mechanical gate didn't catch (e.g. a
    retrieval hit existed but didn't structure cleanly) — re-enter the
    answer-capture loop, keyed by the real field names so the next answer
    lands in known_fields under the correct key."""
    return PendingQuestions(
        original_message=user_message,
        workstream=workstream,
        question_texts=list(result.clarifying_questions),
        required_field_names=result.missing_field_names,
    )


@dataclass
class TurnOutcome:
    """Everything a frontend needs to render after one turn. Exactly one
    of {clarifying questions pending, blocked_no_llm, generation_result,
    plain ready-to-generate} is meaningfully set per turn."""

    decision: Optional[RoutingDecision] = None
    generation_result: Optional[generation_pipeline.GenerationResult] = None
    awaiting_answer: bool = False
    next_question: Optional[str] = None
    blocked_no_llm: bool = False


def handle_turn(
    orch: Orchestrator,
    llm: Optional[LLMClient],
    user_input: str,
    known_fields: dict[str, str],
    pending: Optional[PendingQuestions],
) -> tuple[TurnOutcome, Optional[PendingQuestions]]:
    """
    Pure (no I/O) handling of one user message. Returns (outcome, new
    pending state) — the caller owns rendering and owns persisting
    `known_fields`/`pending` across turns (e.g. main.py's local
    variables, or Streamlit's st.session_state).
    """
    if pending is not None and pending.is_complete:
        # Should not normally happen — every path that completes a pending
        # also clears it to None before returning. This is a self-healing
        # guard in case some prior turn ever leaves a stale, already-
        # exhausted pending behind (e.g. an exception elsewhere aborted a
        # turn before it could persist the cleared state): treat this input
        # as a fresh message rather than indexing past the end of slots.
        pending = None

    if pending is not None:
        pending.apply_next_answer(user_input, known_fields)
        if not pending.is_complete:
            return TurnOutcome(awaiting_answer=True, next_question=pending.next_question), pending

        decision = orch.handle_request(pending.original_message, known_fields=known_fields, llm=llm)
        user_message_for_generation = pending.original_message
        pending = None
    else:
        decision = orch.handle_request(user_input, known_fields=known_fields, llm=llm)
        user_message_for_generation = user_input

    outcome = TurnOutcome(decision=decision)

    if decision.ready_to_generate and not decision.clarifying_questions:
        if llm is None:
            outcome.blocked_no_llm = True
            return outcome, pending

        gen_result = generation_pipeline.run_generation(
            orch, llm, decision.workstream, known_fields, user_message_for_generation
        )
        outcome.generation_result = gen_result
        if not gen_result.success and gen_result.clarifying_questions:
            pending = build_pending_from_generation_gap(gen_result, decision.workstream, user_message_for_generation)
            outcome.awaiting_answer = True
            outcome.next_question = pending.next_question
    elif decision.clarifying_questions:
        pending = build_pending(decision, user_message_for_generation)
        if pending:
            outcome.awaiting_answer = True
            outcome.next_question = pending.next_question

    return outcome, pending
