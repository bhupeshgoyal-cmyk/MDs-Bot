"""
OUTCOME 3: Investor announcements, press releases, and material event
communications.

Drafts high-stakes, capital-markets-facing corporate communication: funding
round announcements, strategic pivots, debt facility closures, and routine
investor update letters. Tone is polished, regulatory-aware, and assumes
the reader is a journalist, an institutional investor, or a regulator —
not an internal colleague.

Design intent: this is the highest blast-radius generator in the
framework — a wrong number or an unauthorized forward-looking claim in a
press release is a real legal/reputational risk. Every required fact
(`config.settings.GUARDRAILS.required_fields_announcement` plus the
event-specific fields below) MUST be confirmed grounded by the
orchestrator's GroundingGate before `AnnouncementBuilder` is invoked. This
module also runs its own lightweight compliance lint pass on the drafted
text as a second line of defense.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Optional

from config.settings import OUTPUT_DIR
from src.agent.persona import build_system_prompt


class EventType(str, Enum):
    FUNDING_ROUND = "funding_round"
    STRATEGIC_PIVOT = "strategic_pivot"
    DEBT_FACILITY_CLOSURE = "debt_facility_closure"
    INVESTOR_UPDATE = "investor_update"
    MANAGEMENT_CHANGE = "management_change"
    OTHER_MATERIAL_EVENT = "other_material_event"


# Fields required per event type, beyond the baseline
# (event_type, headline_facts) already enforced by GUARDRAILS.
EVENT_REQUIRED_FIELDS: dict[EventType, tuple[str, ...]] = {
    EventType.FUNDING_ROUND: ("round_name", "amount_raised", "lead_investor", "post_money_valuation", "use_of_proceeds"),
    EventType.STRATEGIC_PIVOT: ("prior_strategy", "new_strategy", "rationale", "effective_date"),
    EventType.DEBT_FACILITY_CLOSURE: ("facility_size", "lender", "tenor", "interest_rate", "use_of_proceeds"),
    EventType.INVESTOR_UPDATE: ("period", "key_metrics", "milestones"),
    EventType.MANAGEMENT_CHANGE: ("role", "outgoing_name", "incoming_name", "effective_date"),
    EventType.OTHER_MATERIAL_EVENT: ("event_summary",),
}

# Phrases that should never appear unhedged in regulatory-facing copy
# without an accompanying safe-harbor / forward-looking-statement disclaimer.
FORWARD_LOOKING_TRIGGERS = (
    r"\bwill\s+(grow|reach|achieve|deliver|generate)\b",
    r"\bexpects? to\b",
    r"\bprojects?\b",
    r"\banticipates?\b",
    r"\bguarantee[sd]?\b",
    r"\bguaranteed returns?\b",
)

SAFE_HARBOR_BOILERPLATE = (
    "This communication contains forward-looking statements that are subject to "
    "risks and uncertainties. Actual results may differ materially from those "
    "expressed or implied. [COUNSEL TO CONFIRM EXACT SAFE-HARBOR LANGUAGE BEFORE "
    "RELEASE.]"
)


@dataclass
class ComplianceFlag:
    rule: str
    detail: str
    severity: str  # "block" | "warn"


@dataclass
class AnnouncementDraft:
    event_type: EventType
    headline: str
    body_paragraphs: list[str] = field(default_factory=list)
    quote_block: str = ""
    boilerplate: str = ""
    compliance_flags: list[ComplianceFlag] = field(default_factory=list)
    release_date: date = field(default_factory=date.today)

    @property
    def is_release_ready(self) -> bool:
        return not any(f.severity == "block" for f in self.compliance_flags)

    def to_text(self) -> str:
        parts = [self.headline, ""]
        if self.quote_block:
            parts.append(self.quote_block)
            parts.append("")
        parts.extend(self.body_paragraphs)
        if self.boilerplate:
            parts.append("")
            parts.append(self.boilerplate)
        return "\n".join(parts)


class AnnouncementBuilder:
    """
    Drafts institutional-grade investor announcements and material event
    communications.

    Usage:
        builder = AnnouncementBuilder()
        missing = builder.required_fields_for(EventType.FUNDING_ROUND)
        draft = builder.draft_funding_round_announcement(data={...})
        builder.save(draft, "series_b_announcement")
    """

    def __init__(self, output_dir: Path = OUTPUT_DIR):
        self.output_dir = output_dir

    # ------------------------------------------------------------------
    # Field requirements
    # ------------------------------------------------------------------

    @staticmethod
    def required_fields_for(event_type: EventType) -> tuple[str, ...]:
        return EVENT_REQUIRED_FIELDS.get(event_type, ())

    @staticmethod
    def missing_fields(event_type: EventType, data: dict) -> list[str]:
        return [f for f in EVENT_REQUIRED_FIELDS.get(event_type, ()) if not data.get(f)]

    # ------------------------------------------------------------------
    # LLM-assisted body drafting
    # ------------------------------------------------------------------

    def _draft_body_paragraphs(
        self,
        llm: Optional["LLMClient"],
        headline: str,
        facts: dict,
        instruction: str,
        fallback: list[str],
    ) -> list[str]:
        """
        Drafts body prose from `facts` ONLY — every fact passed in here is
        already confirmed present (the caller's hard `missing_fields` raise
        happens before this is ever called). The LLM has latitude over
        phrasing/tone, never over which facts to state: the instruction
        explicitly forbids introducing any number, name, or claim not in
        `facts`. Falls back to the deterministic f-string `fallback` body
        if `llm` is None (no API key configured) or the call fails.
        """
        if llm is None:
            return fallback

        from src.agent.llm_client import LLMError, LLMMalformedOutputError

        facts_text = "\n".join(f"- {k}: {v}" for k, v in facts.items())
        payload = (
            f"Headline: {headline}\n\n"
            f"Confirmed facts — use ONLY these, do not introduce any other fact, number, "
            f"name, or claim:\n{facts_text}\n\n{instruction}\n\n"
            "Return each paragraph separated by a blank line. No headline, no boilerplate — "
            "body paragraphs only."
        )
        try:
            prose = llm.draft_prose(build_system_prompt(), payload)
        except (LLMError, LLMMalformedOutputError):
            return fallback

        paragraphs = [p.strip() for p in prose.split("\n\n") if p.strip()]
        return paragraphs or fallback

    # ------------------------------------------------------------------
    # Event-specific drafting
    # ------------------------------------------------------------------

    def draft_funding_round_announcement(
        self, data: dict, company_name: str, llm: Optional["LLMClient"] = None
    ) -> AnnouncementDraft:
        missing = self.missing_fields(EventType.FUNDING_ROUND, data)
        if missing:
            raise ValueError(
                f"Cannot draft funding round announcement — missing required fields: {missing}. "
                f"These must be confirmed via the orchestrator's clarifying-question flow first."
            )

        headline = (
            f"{company_name} Closes {data['round_name']} of {data['amount_raised']} "
            f"Led by {data['lead_investor']}"
        )
        fallback = [
            f"{company_name} today announced the completion of its {data['round_name']}, "
            f"raising {data['amount_raised']} at a post-money valuation of "
            f"{data['post_money_valuation']}. The round was led by {data['lead_investor']}.",
            f"Proceeds from the financing will be used for {data['use_of_proceeds']}.",
        ]
        body = self._draft_body_paragraphs(
            llm, headline,
            facts={"company": company_name, **data},
            instruction="Write 2 short, polished, capital-markets-facing body paragraphs announcing this funding round.",
            fallback=fallback,
        )
        draft = AnnouncementDraft(
            event_type=EventType.FUNDING_ROUND,
            headline=headline,
            body_paragraphs=body,
            quote_block=data.get("executive_quote", ""),
            boilerplate=SAFE_HARBOR_BOILERPLATE,
        )
        draft.compliance_flags = self.run_compliance_lint(draft)
        return draft

    def draft_debt_facility_announcement(
        self, data: dict, company_name: str, llm: Optional["LLMClient"] = None
    ) -> AnnouncementDraft:
        missing = self.missing_fields(EventType.DEBT_FACILITY_CLOSURE, data)
        if missing:
            raise ValueError(
                f"Cannot draft debt facility announcement — missing required fields: {missing}."
            )

        headline = f"{company_name} Secures {data['facility_size']} Debt Facility from {data['lender']}"
        fallback = [
            f"{company_name} today announced the closing of a {data['facility_size']} debt "
            f"facility with {data['lender']}, with a tenor of {data['tenor']} at an interest "
            f"rate of {data['interest_rate']}.",
            f"The facility will be used for {data['use_of_proceeds']}.",
        ]
        body = self._draft_body_paragraphs(
            llm, headline,
            facts={"company": company_name, **data},
            instruction="Write 2 short, polished, capital-markets-facing body paragraphs announcing this debt facility closure.",
            fallback=fallback,
        )
        draft = AnnouncementDraft(
            event_type=EventType.DEBT_FACILITY_CLOSURE,
            headline=headline,
            body_paragraphs=body,
            quote_block=data.get("executive_quote", ""),
            boilerplate=SAFE_HARBOR_BOILERPLATE,
        )
        draft.compliance_flags = self.run_compliance_lint(draft)
        return draft

    def draft_strategic_pivot_announcement(
        self, data: dict, company_name: str, llm: Optional["LLMClient"] = None
    ) -> AnnouncementDraft:
        missing = self.missing_fields(EventType.STRATEGIC_PIVOT, data)
        if missing:
            raise ValueError(
                f"Cannot draft strategic pivot announcement — missing required fields: {missing}."
            )

        headline = f"{company_name} Announces Strategic Shift to {data['new_strategy']}"
        fallback = [
            f"Effective {data['effective_date']}, {company_name} is transitioning from "
            f"{data['prior_strategy']} to {data['new_strategy']}.",
            f"Rationale: {data['rationale']}.",
        ]
        body = self._draft_body_paragraphs(
            llm, headline,
            facts={"company": company_name, **data},
            instruction="Write 2 short, polished, capital-markets-facing body paragraphs announcing this strategic pivot.",
            fallback=fallback,
        )
        draft = AnnouncementDraft(
            event_type=EventType.STRATEGIC_PIVOT,
            headline=headline,
            body_paragraphs=body,
            quote_block=data.get("executive_quote", ""),
            boilerplate=SAFE_HARBOR_BOILERPLATE,
        )
        draft.compliance_flags = self.run_compliance_lint(draft)
        return draft

    def draft_investor_update(
        self, data: dict, company_name: str, llm: Optional["LLMClient"] = None
    ) -> AnnouncementDraft:
        missing = self.missing_fields(EventType.INVESTOR_UPDATE, data)
        if missing:
            raise ValueError(
                f"Cannot draft investor update — missing required fields: {missing}."
            )

        headline = f"{company_name} Investor Update — {data['period']}"
        fallback = [f"Key metrics for {data['period']}: {data['key_metrics']}.", f"Milestones: {data['milestones']}."]
        body = self._draft_body_paragraphs(
            llm, headline,
            facts={"company": company_name, **data},
            instruction="Write 2 short, polished body paragraphs for this routine investor update.",
            fallback=fallback,
        )
        draft = AnnouncementDraft(
            event_type=EventType.INVESTOR_UPDATE,
            headline=headline,
            body_paragraphs=body,
            boilerplate="",
        )
        draft.compliance_flags = self.run_compliance_lint(draft)
        return draft

    # ------------------------------------------------------------------
    # Compliance lint
    # ------------------------------------------------------------------

    def run_compliance_lint(self, draft: AnnouncementDraft) -> list[ComplianceFlag]:
        """
        Mechanical second-pass check over the drafted text:
        - Flags forward-looking language that requires safe-harbor boilerplate.
        - Blocks release if a forward-looking claim is present WITHOUT
          boilerplate attached.
        This is not a substitute for legal/compliance review — it is a
        guardrail that prevents the agent from shipping a release with an
        obvious, mechanically-detectable compliance gap.
        """
        flags: list[ComplianceFlag] = []
        full_text = draft.to_text()

        has_forward_looking = any(re.search(p, full_text, re.IGNORECASE) for p in FORWARD_LOOKING_TRIGGERS)
        if has_forward_looking and not draft.boilerplate:
            flags.append(
                ComplianceFlag(
                    rule="forward_looking_statement_missing_boilerplate",
                    detail="Draft contains forward-looking language but no safe-harbor boilerplate.",
                    severity="block",
                )
            )
        elif has_forward_looking:
            flags.append(
                ComplianceFlag(
                    rule="forward_looking_statement_present",
                    detail="Draft contains forward-looking language — counsel should confirm boilerplate is sufficient.",
                    severity="warn",
                )
            )

        if "[COUNSEL TO CONFIRM" in draft.boilerplate:
            flags.append(
                ComplianceFlag(
                    rule="boilerplate_unconfirmed",
                    detail="Safe-harbor boilerplate is a placeholder and has not been confirmed by counsel.",
                    severity="warn",
                )
            )

        return flags

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, draft: AnnouncementDraft, filename: str) -> Path:
        if not draft.is_release_ready:
            blocking = [f for f in draft.compliance_flags if f.severity == "block"]
            raise RuntimeError(
                f"Refusing to save — release-blocking compliance flags present: {blocking}"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not filename.lower().endswith(".txt"):
            filename += ".txt"
        out_path = self.output_dir / filename
        out_path.write_text(draft.to_text(), encoding="utf-8")
        return out_path
