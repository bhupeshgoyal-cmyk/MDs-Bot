"""
Main router for the MD Agent.

Responsibilities:

1. Classify user intent into one of the four workstreams (MIS, Deck,
   Announcement, Capital-Raise Model) or "general / unclassified."
2. Run the GroundingGate against that workstream's required fields BEFORE
   touching a generator.
3. If grounding is incomplete, return a structured questionnaire to the
   user instead of calling a builder.
4. If grounding is complete, instantiate and invoke the right generator
   with the supporting context bundled in.

This is the one place where "should we proceed" is decided, so every
generator can assume — by the time it receives a request — that the
required inputs are either present in the corpus or explicitly supplied by
the user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional

from config.settings import BRAND_STYLE, GUARDRAILS, BrandStyle
from src.agent.llm_client import LLMClient, LLMError, LLMMalformedOutputError
from src.agent.persona import GroundingGate, GroundingReport, build_system_prompt
from src.ingestion.brand_loader import BrandGuidelineLoader, BrandExtractionReport, DeckPlaybook
from src.ingestion.parser import Document, DocumentParser
from src.ingestion.template_selector import DeckTemplateSelector, TemplateSelectionResult
from src.ingestion.vector_store import VectorStore

# Parses the user's free-text answer to a brand-ambiguity clarifying
# question (e.g. "primary: 0B2545, accent: D4AF37, heading font: Georgia,
# body font: Calibri") mechanically — no LLM call needed for a fixed,
# small-vocabulary format like this, consistent with the rest of the
# framework's "don't guess, parse what's literally said" approach.
_ROLE_ANSWER_RE = re.compile(
    r"(primary|secondary|accent|positive|negative)\s*[:=]\s*#?([0-9A-Fa-f]{6})", re.IGNORECASE
)
_HEADING_FONT_RE = re.compile(r"heading\s*font\s*[:=]\s*([A-Za-z0-9 ]+?)(?:[,;\n]|$)", re.IGNORECASE)
_BODY_FONT_RE = re.compile(r"body\s*font\s*[:=]\s*([A-Za-z0-9 ]+?)(?:[,;\n]|$)", re.IGNORECASE)


class Workstream(str, Enum):
    MIS = "mis"
    DECK = "deck"
    ANNOUNCEMENT = "announcement"
    EQUITY_MODEL = "equity_model"
    DEBT_MODEL = "debt_model"
    UNKNOWN = "unknown"


# Lightweight keyword-based intent router. This is deliberately NOT an LLM
# call: classifying "which of 5 buckets does this request fall into" does
# not need generation, and keeping it mechanical means intent routing can
# never itself hallucinate a workstream.
_INTENT_PATTERNS: dict[Workstream, list[str]] = {
    Workstream.MIS: [
        r"\bmis\b", r"investor report", r"variance", r"monthly pack",
        r"quarterly pack", r"performance commentary", r"executive summary",
    ],
    Workstream.DECK: [
        r"\bdeck\b", r"pitch", r"slides?", r"presentation", r"board pack",
        r"investor update deck", r"company overview", r"one[- ]pager", r"teaser",
    ],
    Workstream.ANNOUNCEMENT: [
        r"announcement", r"press release", r"\bpr\b", r"material event",
        r"funding round", r"strategic pivot", r"debt facility clos",
        r"investor update letter",
    ],
    Workstream.EQUITY_MODEL: [
        r"equity (projection|model)", r"3.?statement", r"cap(ital)? rais(e|ing)",
        r"equity raise",
    ],
    Workstream.DEBT_MODEL: [
        r"debt siz", r"debt schedule", r"dscr", r"leverage", r"amortization schedule",
    ],
}


@dataclass
class RoutingDecision:
    workstream: Workstream
    grounding_report: Optional[GroundingReport]
    clarifying_questions: list[str]
    ready_to_generate: bool


class Orchestrator:
    """
    Top-level entry point that ties ingestion, retrieval, the grounding
    gate, and the four generators together.

    Usage:
        orch = Orchestrator()
        orch.load_corpus()
        decision = orch.handle_request("Build a deck for our latest round")
        if decision.ready_to_generate:
            ... hand off to the relevant generator ...
        else:
            print("\\n".join(decision.clarifying_questions))
    """

    def __init__(self):
        self.parser = DocumentParser()
        self.store = VectorStore()
        self.gate: Optional[GroundingGate] = None
        self.brand_loader = BrandGuidelineLoader()
        self.template_selector: Optional[DeckTemplateSelector] = None
        self._documents: list[Document] = []
        self._loaded = False
        # Resolved once per session the first time brand ambiguity is hit
        # and answered — brand colors/fonts don't change between requests,
        # so re-asking every DECK request would be a regression. See
        # resolve_brand_style_from_answer().
        self.resolved_brand_style: Optional[BrandStyle] = None
        # Resolved once per session, same rationale as resolved_brand_style
        # — the brand bible's recommended deck flows don't change between
        # requests. None means "not yet attempted"; [] means "attempted,
        # found nothing usable" (still cached, so we don't retry every
        # request) — see get_resolved_deck_playbooks().
        self.resolved_deck_playbooks: Optional[list[DeckPlaybook]] = None

    # ------------------------------------------------------------------
    # Corpus lifecycle
    # ------------------------------------------------------------------

    def load_corpus(self) -> int:
        """Ingest data_source/ and build the retrieval index. Returns the
        number of documents loaded. Safe to call again to refresh.

        Resets resolved_brand_style/resolved_deck_playbooks — both are
        resolved once and cached against a specific corpus snapshot (see
        their docstrings), so a reload (new/changed files) must invalidate
        them rather than keep serving brand colors/fonts or a deck flow
        resolved against the corpus as it was before the reload."""
        documents = self.parser.ingest_all()
        self._documents = documents
        self.store.build(documents)
        self.gate = GroundingGate(self.store)
        self.template_selector = DeckTemplateSelector(self.store)
        self._loaded = True
        self.resolved_brand_style = None
        self.resolved_deck_playbooks = None
        return len(documents)

    # ------------------------------------------------------------------
    # Brand guidelines (b) and deck template selection (d)
    # ------------------------------------------------------------------

    def audit_brand_guidelines(self) -> BrandExtractionReport:
        """Extract color/font candidates from data_source/brand/. See
        src.ingestion.brand_loader for why this never silently resolves
        ambiguity on its own."""
        self._ensure_loaded()
        return self.brand_loader.extract(self._documents)

    def select_deck_template(self, user_message: str) -> TemplateSelectionResult:
        """Pick the prior deck in data_source/decks/ whose structure best
        matches this request, or flag ambiguity/absence. See
        src.ingestion.template_selector."""
        self._ensure_loaded()
        assert self.template_selector is not None
        profiles = self.template_selector.build_profiles(self._documents)
        return self.template_selector.select(profiles, user_message)

    def resolve_brand_style_from_answer(self, answer_text: str) -> BrandStyle:
        """
        Mechanically parses the user's answer to a brand-ambiguity
        clarifying question (role:hex pairs + heading/body font lines) and
        caches the result on `self.resolved_brand_style` for the rest of
        the session. Any role/font not mentioned in the answer falls back
        to the framework default (BRAND_STYLE) — the user had the chance
        to specify it and chose not to, which is different from the
        corpus-ambiguity case this is resolving.
        """
        role_to_field = {
            "primary": "primary_hex", "secondary": "secondary_hex", "accent": "accent_hex",
            "positive": "positive_hex", "negative": "negative_hex",
        }
        overrides: dict[str, str] = {}
        for role, hexcode in _ROLE_ANSWER_RE.findall(answer_text):
            field_name = role_to_field.get(role.lower())
            if field_name:
                overrides[field_name] = hexcode.upper()

        heading_match = _HEADING_FONT_RE.search(answer_text)
        if heading_match:
            overrides["heading_font"] = heading_match.group(1).strip()
        body_match = _BODY_FONT_RE.search(answer_text)
        if body_match:
            overrides["body_font"] = body_match.group(1).strip()

        style = replace(BRAND_STYLE, **overrides) if overrides else BRAND_STYLE
        self.resolved_brand_style = style
        return style

    def get_effective_brand_style(self) -> BrandStyle:
        """The brand style to actually use for generation: the resolved
        one if brand ambiguity has been answered this session, else the
        framework default."""
        return self.resolved_brand_style or BRAND_STYLE

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                "Corpus not loaded. Call Orchestrator.load_corpus() before "
                "handling requests."
            )

    # ------------------------------------------------------------------
    # Intent classification
    # ------------------------------------------------------------------

    @staticmethod
    def classify_intent(user_message: str) -> Workstream:
        text = user_message.lower()
        for workstream, patterns in _INTENT_PATTERNS.items():
            if any(re.search(p, text) for p in patterns):
                return workstream
        return Workstream.UNKNOWN

    @staticmethod
    def _classify_intent_llm(user_message: str, llm: LLMClient) -> Workstream:
        """Fallback classifier for when the fast keyword match returns UNKNOWN.
        Lets the agent infer the workstream from intent/paraphrase (e.g. "put
        together something to show investors next week" -> deck) rather than
        forcing the user to use an exact keyword. Returns UNKNOWN if the model
        can't confidently map the request or the call fails — never guesses a
        workstream into existence, and never blocks (a wrong 'unknown' just
        asks the user to clarify)."""
        options = [w.value for w in Workstream if w != Workstream.UNKNOWN] + ["unknown"]
        schema = {
            "type": "object",
            "properties": {"workstream": {"type": "string", "enum": options}},
            "required": ["workstream"],
        }
        payload = (
            "Classify this request into exactly one investment-banking workstream, or "
            "'unknown' if it genuinely doesn't fit any:\n"
            "- mis: a management/investor reporting pack, KPI report, variance commentary\n"
            "- deck: a slide presentation (pitch, investor update, board, product, company overview)\n"
            "- announcement: a press release / material-event or investor announcement\n"
            "- equity_model: a 3-statement / equity projection / capital-raise model\n"
            "- debt_model: a debt sizing / schedule / DSCR / amortization model\n\n"
            f"Request: {user_message!r}"
        )
        try:
            result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="classify_workstream")
        except (LLMError, LLMMalformedOutputError):
            return Workstream.UNKNOWN
        try:
            return Workstream(result.get("workstream", "unknown"))
        except ValueError:
            return Workstream.UNKNOWN

    # ------------------------------------------------------------------
    # Required-field resolution per workstream
    # ------------------------------------------------------------------

    @staticmethod
    def _required_fields_for(workstream: Workstream) -> tuple[str, ...]:
        return {
            Workstream.MIS: GUARDRAILS.required_fields_mis,
            Workstream.DECK: GUARDRAILS.required_fields_deck,
            Workstream.ANNOUNCEMENT: GUARDRAILS.required_fields_announcement,
            Workstream.EQUITY_MODEL: GUARDRAILS.required_fields_equity_model,
            Workstream.DEBT_MODEL: GUARDRAILS.required_fields_debt_model,
        }.get(workstream, ())

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def handle_request(
        self,
        user_message: str,
        known_fields: Optional[dict[str, str]] = None,
        skip_template_check: bool = False,
        llm: Optional[LLMClient] = None,
    ) -> RoutingDecision:
        """
        Classify the request, audit required fields against the corpus
        (treating anything in `known_fields` as already-answered by the
        user in this conversation), and decide whether a generator may run.

        For the DECK workstream specifically, this also resolves brand
        style automatically (see _augment_deck_decision) — a deck is the
        one deliverable where "wrong color" is a first-class failure mode,
        but it's resolved as a best-effort default, not a blocking gate.

        `llm`: optional — when supplied, brand-style resolution reads the
        brand document text via the LLM (handles section-heading-based
        roles, single-typeface bibles, and "don't use X" callouts that the
        mechanical keyword heuristic misses). Without it, the mechanical
        heuristic in brand_loader.resolve_brand_style is used instead.
        Never required: this never blocks deck generation either way.

        `skip_template_check`: unused — kept for call-site compatibility
        with existing callers; deck generation no longer asks which prior
        deck to mirror (see _augment_deck_decision).
        """
        self._ensure_loaded()
        assert self.gate is not None

        workstream = self.classify_intent(user_message)
        if workstream == Workstream.UNKNOWN and llm is not None:
            # Keyword match missed; let the LLM infer intent from a paraphrase.
            workstream = self._classify_intent_llm(user_message, llm)
        required_fields = self._required_fields_for(workstream)

        if not required_fields:
            # Unknown intent or a workstream with no hard-required fields:
            # nothing to gate on, but we still don't silently invent scope.
            decision = RoutingDecision(
                workstream=workstream,
                grounding_report=None,
                clarifying_questions=(
                    [] if workstream != Workstream.UNKNOWN else
                    ["I couldn't classify this request into MIS, Deck, "
                     "Announcement, or Capital-Raise Model. Which workstream "
                     "is this, and what's the specific deliverable you need?"]
                ),
                ready_to_generate=workstream != Workstream.UNKNOWN,
            )
        else:
            known_fields = known_fields or {}
            outstanding = tuple(f for f in required_fields if f not in known_fields)

            if not outstanding:
                decision = RoutingDecision(workstream, GroundingReport(checks=[]), [], True)
            else:
                report = self.gate.check_required_fields(outstanding)
                decision = RoutingDecision(
                    workstream=workstream,
                    grounding_report=report,
                    clarifying_questions=report.to_clarifying_questions(),
                    ready_to_generate=report.is_clear_to_proceed,
                )

        if workstream == Workstream.DECK:
            decision = self._augment_deck_decision(decision, user_message, skip_template_check, llm)

        return decision

    def _augment_deck_decision(
        self,
        decision: RoutingDecision,
        user_message: str,
        skip_template_check: bool = False,
        llm: Optional[LLMClient] = None,
    ) -> RoutingDecision:
        """Resolve brand style for a DECK routing decision automatically,
        without asking — brand color/font roles are inferred from the
        brand-folder corpus (preferring a canonical "brand bible" document
        if one exists, and reading it via the LLM when one is available —
        see brand_loader.resolve_brand_style_via_llm) rather than gated on
        the user confirming every ambiguity. `/brand` remains available
        separately to inspect what was picked.

        `skip_template_check` and `select_deck_template` are kept available
        for the `/decktemplate` inspection command, but deck generation no
        longer blocks on, or varies its structure by, the template match —
        see deck_builder.py::generate_pitch_deck.
        """
        if self.resolved_brand_style is None:
            report = self.audit_brand_guidelines()
            if llm is not None:
                self.resolved_brand_style = self.brand_loader.resolve_brand_style_via_llm(
                    report, self._documents, llm
                )
            else:
                self.resolved_brand_style = self.brand_loader.resolve_brand_style(report)
        # Note: deck playbooks are deliberately NOT pre-warmed here. They are
        # resolved lazily at generation time (run_deck_pipeline) with the real
        # LLM, so a routing pass (which may run with llm=None) can never cache
        # an empty result and poison the rest of the session.
        return decision

    def get_resolved_deck_playbooks(self, llm: Optional[LLMClient]) -> list[DeckPlaybook]:
        """Resolve the brand bible's own recommended deck-flow playbooks,
        caching the result for the session. Returns [] without blocking if no
        bible/LLM is available or nothing usable was found — callers
        (generation_pipeline.run_deck_pipeline) then fall back to the built-in
        DEFAULT_INVESTOR_PLAYBOOK.

        Only NON-EMPTY resolutions are cached. An empty/failed resolution
        (transient LLM error, a weaker model that couldn't parse the bible,
        or llm=None) is returned but not cached, so the next attempt retries
        rather than permanently degrading the session to the fallback."""
        if self.resolved_deck_playbooks:
            return self.resolved_deck_playbooks
        if llm is None:
            return []
        self._ensure_loaded()
        playbooks = self.brand_loader.resolve_deck_playbooks_via_llm(self._documents, llm, self.store)
        if playbooks:
            self.resolved_deck_playbooks = playbooks
        return playbooks

    @staticmethod
    def select_deck_variant(user_message: str, playbooks: list[DeckPlaybook]) -> Optional[DeckPlaybook]:
        """Mechanically pick which resolved playbook best matches the
        request — same keyword-routing style as _INTENT_PATTERNS, no LLM
        call needed for this small, fixed-vocabulary decision. Returns
        None if no playbooks were resolved at all (sparse corpus / no
        bible / no LLM), signaling the caller to use the fixed-skeleton
        fallback."""
        if not playbooks:
            return None
        if len(playbooks) == 1:
            return playbooks[0]

        by_variant = {p.variant_name: p for p in playbooks}
        text = user_message.lower()
        if re.search(r"\bboard\b", text) and "board_deck" in by_variant:
            return by_variant["board_deck"]
        if re.search(r"\bproduct\b", text) and "product_deck" in by_variant:
            return by_variant["product_deck"]
        if re.search(r"company overview|one[- ]pager|teaser", text) and "company_overview" in by_variant:
            return by_variant["company_overview"]
        return by_variant.get("investor_deck", playbooks[0])

    # ------------------------------------------------------------------
    # Convenience: system prompt with live context for an LLM call
    # ------------------------------------------------------------------

    def build_contextual_prompt(self, user_message: str, top_k: int = 8) -> str:
        """Retrieve the most relevant chunks for this request and fold them
        into the MD persona system prompt, ready to send to the LLM."""
        self._ensure_loaded()
        hits = self.store.query(user_message, top_k=top_k)
        context_blocks = [
            f"[{h.chunk.source_path.name} :: {h.chunk.location} :: score={h.score:.2f}]\n{h.chunk.text}"
            for h in hits
        ]
        return build_system_prompt("\n\n".join(context_blocks))
