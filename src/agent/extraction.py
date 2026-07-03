"""
Turns grounded retrieval hits (+ user-confirmed known_fields) into the
exact structured input shape each generator needs.

This module runs strictly AFTER the mechanical GroundingGate
(src/agent/persona.py) has already decided a request has enough grounded
material to proceed — it never decides "is this missing," it only
structures what's already been judged present. If a targeted extraction
call still can't find a literal value for a field, that field is reported
back as missing, exactly like a corpus gap — never defaulted, never
guessed, never silently dropped to zero/empty.

Every LLM call here uses `LLMClient.extract_structured()` (forced tool-use,
schema-validated) with a system prompt that explicitly instructs: extract
ONLY values literally present in the supplied context; return null
otherwise.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional

from src.agent.llm_client import LLMClient, LLMError, LLMMalformedOutputError
from src.agent.persona import build_system_prompt
from src.generators.announcement_builder import EVENT_REQUIRED_FIELDS, EventType
from src.generators.deck_builder import SlideContent
from src.generators.mis_builder import KPIValue, MISBuilder
from src.generators.model_builder import DebtAssumptions, ModelAssumptions
from src.ingestion.brand_loader import DeckSectionSpec
from src.ingestion.vector_store import RetrievedChunk, VectorStore

_EXTRACTION_INSTRUCTION = (
    "Extract ONLY values that are literally present in the retrieved context "
    "and/or user-confirmed values below. Do not infer, estimate, or round to a "
    "plausible-sounding number. If a target field's value is not literally "
    "present, return null for that field — do not guess."
)


@dataclass
class ExtractionOutcome:
    """`value` is the constructed object (list[KPIValue] / dict / dataclass)
    on success, or None if any blocking field couldn't be resolved.
    `missing_fields` lists exactly the fields still unresolved."""

    value: Optional[Any]
    missing_fields: list[str]

    @property
    def is_complete(self) -> bool:
        return not self.missing_fields


def _format_hits(hits: list[RetrievedChunk]) -> str:
    if not hits:
        return "(no retrieved context found)"
    return "\n\n".join(
        f"[{h.chunk.source_path.name} :: {h.chunk.location} :: score={h.score:.2f}]\n{h.chunk.text}"
        for h in hits
    )


def _format_known(known_fields: dict[str, str], relevant: tuple[str, ...]) -> str:
    relevant_items = {k: v for k, v in known_fields.items() if k in relevant}
    if not relevant_items:
        return "(none)"
    return "\n".join(f"{k}: {v}" for k, v in relevant_items.items())


# ---------------------------------------------------------------------------
# (1) MIS — KPI values
# ---------------------------------------------------------------------------

# These three are gated by GUARDRAILS.required_fields_mis; the rest of
# MISBuilder.CORE_KPI_QUERIES are "nice to have" — a real MIS pack doesn't
# always carry every KPI, so failure to extract those just omits them.
#
# PR 1b-extract: EBITDA is replaced with pre_tax_profit. The client's MIS is a
# lending book that reports Net Revenue and Pre-tax Profit / ROA — there is NO
# EBITDA line. We map the EBITDA requirement to its nearest grounded equivalent
# (Pre-tax Profit) rather than invent an EBITDA figure. The substitution is
# surfaced in the eval report via MIS_KPI_SUBSTITUTIONS.
_REQUIRED_MIS_KPIS = ("revenue", "pre_tax_profit", "cash_balance")

# The MIS workstream scopes KPI retrieval to the MIS file itself (by source_file
# substring) so "total revenue" resolves to the MIS Net Revenue row rather than
# a revenue-ish table in some other document.
MIS_SOURCE_HINT = "Stashfin MIS"
# Overrides/additions applied ONLY to the MIS extraction (merged over
# CORE_KPI_QUERIES), aligning query wording to this MIS's own taxonomy: the
# revenue line is labelled "Net Revenue", so the generic "total revenue" query
# is restated to match. The deck KPI path keeps CORE_KPI_QUERIES unchanged.
MIS_EXTRA_KPI_QUERIES = {
    "revenue": "net revenue (total revenue) for the period",
    "pre_tax_profit": "pre-tax profit / profit before tax for the period",
}
MIS_KPI_SUBSTITUTIONS = [
    {
        "requested": "ebitda",
        "used": "pre_tax_profit",
        "reason": "The MIS reports Net Revenue and Pre-tax Profit/ROA; it has no EBITDA line. "
        "Nearest grounded equivalent used — EBITDA is not invented.",
    }
]

# --- KPI grounding guard ----------------------------------------------------
# Enforces the null-if-absent rule on the KPI extraction path: a value is only
# accepted if it is actually present in a retrieved chunk (verbatim, or a 6-sig
# round/truncate of a fuller figure). Some CORE_KPI_QUERIES are *derived*
# metrics (net cash burn, gross margin) with no literal source cell — the model
# would compute them and attribute the result to a citation it cannot support.
# The guard drops those to None so the slide shows DATA MISSING rather than an
# ungrounded number, and re-cites accepted values to the chunk that actually
# contains them.
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _sig6(x: float) -> str:
    if x == 0:
        return "0"
    return repr(float(f"{x:.6g}"))


def _sig6_trunc(x: float) -> str:
    if x == 0:
        return "0"
    exp = math.floor(math.log10(abs(x)))
    factor = 10 ** (5 - exp)
    t = math.trunc(x * factor) / factor
    return repr(float(f"{t:.6g}"))


def _value_grounded_in(value: float, chunk_text: str) -> bool:
    """True if `value` appears in `chunk_text` verbatim or as a 6-sig
    round/truncate of a number present there (magnitude only)."""
    try:
        target = _sig6(abs(float(value)))
    except (TypeError, ValueError):
        return False
    for m in _NUM_RE.finditer(chunk_text):
        raw = m.group().replace(",", "")
        if raw in ("", "-", "."):
            continue
        try:
            cv = abs(float(raw))
        except ValueError:
            continue
        if _sig6(cv) == target or _sig6_trunc(cv) == target:
            return True
    return False


def extract_text_field(store: VectorStore, llm: LLMClient, field_name: str, query_text: str) -> Optional[str]:
    """Shared single-field text extraction, used wherever a literal scalar
    (e.g. the MIS reporting period) needs to be resolved from retrieval
    rather than supplied directly in known_fields."""
    hits = store.query(query_text, top_k=5)
    payload = (
        f"{_EXTRACTION_INSTRUCTION}\n\nTarget field: {field_name} ({query_text})\n\n"
        f"Retrieved context:\n{_format_hits(hits)}"
    )
    schema = {"type": "object", "properties": {"value": {"type": ["string", "null"]}}, "required": ["value"]}
    try:
        result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="extract_field")
        return result.get("value") or None
    except (LLMError, LLMMalformedOutputError):
        return None


def infer_company_name(store: VectorStore, llm: LLMClient) -> Optional[str]:
    """Resolve the company the corpus is ABOUT — deliberately softer than
    extract_text_field's strict 'literally present or null' rule. A company's
    identity is the subject of the material (every doc, the brand bible, etc.),
    not a number/claim to guard against fabrication, so inferring 'these
    documents are about Stashfin' is legitimate. This matters because the strict
    scalar extractor returns null here (there is rarely a literal 'company name:
    X' line), which surfaced as decks titled 'Company' on stricter models."""
    hits = store.query("company name brand who we are about the business overview", top_k=8)
    if not hits:
        return None
    schema = {"type": "object", "properties": {"company": {"type": ["string", "null"]}}, "required": ["company"]}
    payload = (
        "Which company is the material below about? Respond with ONLY the company's name "
        "(as it brands itself), inferred from the content and branding. Respond with null "
        "ONLY if the material genuinely doesn't identify a company.\n\n"
        f"Context:\n{_format_hits(hits)}"
    )
    try:
        result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="infer_company")
    except (LLMError, LLMMalformedOutputError):
        return None
    company = result.get("company")
    return company.strip() if isinstance(company, str) and company.strip() else None


def extract_period(store: VectorStore, llm: LLMClient, known_fields: dict[str, str]) -> Optional[str]:
    """Resolves the MIS reporting period: prefers the user-confirmed value
    from known_fields, else attempts to extract it from the most recent
    MIS document in the corpus."""
    if "period" in known_fields:
        return known_fields["period"]
    return extract_text_field(store, llm, "period", "most recent reporting period covered by this MIS pack")


def extract_kpis(
    store: VectorStore,
    llm: LLMClient,
    period: str,
    extra_kpi_queries: Optional[dict[str, str]] = None,
    source_filter: Optional[str] = None,
) -> ExtractionOutcome:
    """`source_filter`: when set (e.g. "Stashfin MIS"), KPI retrieval is scoped
    to chunks whose source file name contains that substring, so an MIS pack's
    revenue resolves to the MIS Net Revenue row rather than a revenue-ish table
    in another document. Deck KPI extraction leaves this None (retrieves across
    the whole corpus, unchanged)."""
    queries = {**MISBuilder.CORE_KPI_QUERIES, **(extra_kpi_queries or {})}
    kpis: list[KPIValue] = []
    missing: list[str] = []

    schema = {
        "type": "object",
        "properties": {"value": {"type": ["number", "null"]}},
        "required": ["value"],
    }

    for kpi_name, query_text in queries.items():
        if source_filter:
            # Rank WITHIN the scoped source, not a post-filter of a global top-k:
            # the MIS Net Revenue row can sit far down the global ranking (a
            # number-heavy chunk) yet be the top revenue row among MIS chunks.
            ranked = store.query(f"{query_text} {period}", top_k=len(store._chunks))
            hits = [h for h in ranked if source_filter.lower() in h.chunk.source_path.name.lower()][:5]
        else:
            hits = store.query(f"{query_text} {period}", top_k=5)
        payload = (
            f"{_EXTRACTION_INSTRUCTION}\n\nTarget field: {kpi_name} ({query_text}) for period {period}.\n\n"
            f"Retrieved context:\n{_format_hits(hits)}"
        )
        try:
            result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="extract_kpi_value")
            value = result.get("value")
        except (LLMError, LLMMalformedOutputError):
            value = None

        # Grounding guard: accept the value only if it is actually present in a
        # retrieved chunk, and cite THAT chunk. A value the model derived rather
        # than retrieved (e.g. a computed net burn) grounds in no chunk -> treat
        # as absent (null-if-absent), never show an ungrounded number.
        grounding_hit = None
        if value is not None:
            grounding_hit = next((h for h in hits if _value_grounded_in(value, h.chunk.text)), None)

        if grounding_hit is None:
            if kpi_name in _REQUIRED_MIS_KPIS:
                missing.append(kpi_name)
            continue

        kpis.append(
            KPIValue(
                name=kpi_name,
                period=period,
                value=float(value),
                source_document=grounding_hit.chunk.source_path.name,
                source_location=grounding_hit.chunk.location,
            )
        )

    return ExtractionOutcome(value=kpis, missing_fields=missing)


# ---------------------------------------------------------------------------
# (2) Deck — data dict for DeckBuilder.generate_pitch_deck
# ---------------------------------------------------------------------------

# Scalar fields only — table fields (tam_sam_som, financial_table_*) are left
# for the caller to populate from MIS/model extraction if available;
# DeckBuilder already renders an explicit "DATA MISSING" callout for any of
# these left empty, so omitting them here is a safe, visible degradation,
# not a silent one.
#
# Unlike extract_text_field (literal-phrase-match only — right for hard
# numbers), these are narrative/framing fields: real company materials
# don't contain a literal "problem statement:" string, so each one is
# *drafted* by the LLM from retrieved real facts + the user's own request
# (see _draft_deck_field) rather than required to match verbatim. The
# zero-hallucination line is drawn at the fact level, not the prose level:
# the model may choose phrasing freely, but is instructed to never state a
# number/date/claim absent from the retrieved context, and to return
# nothing rather than invent one.
# "stat" fields render in a small callout box (deck_builder.add_callout_box)
# and must stay a short headline figure; "sentence" fields render as a
# slide bullet and can be a fuller line. Mixing these up renders badly (a
# whole cited paragraph crammed into a stat box), so the drafting prompt
# below is shaped per-style, not generic.
_DECK_FIELD_SPECS: dict[str, dict[str, str]] = {
    "problem_statement": {
        "query": "theory of change formal credit financial inclusion convenience transparency underserved",
        "style": "sentence",
    },
    "solution_summary": {
        "query": "what does the company offer product platform business overview core offering",
        "style": "sentence",
    },
    "market_size": {
        "query": "total addressable market size opportunity TAM market growth",
        "style": "stat",
    },
    "financial_headline": {
        "query": "revenue ARR profitability growth headline financial metric run-rate",
        "style": "stat",
    },
    "raise_amount": {
        "query": "funding round raise amount target capital being raised this round",
        "style": "stat",
    },
    "use_of_proceeds": {
        "query": "use of proceeds capital allocation plan for the raise",
        "style": "sentence",
    },
}
_DECK_REQUIRED_FIELDS = ("company_name",)


def _draft_deck_field(store: VectorStore, llm: LLMClient, field_name: str, user_message: str) -> Optional[str]:
    spec = _DECK_FIELD_SPECS.get(field_name, {"query": field_name.replace("_", " "), "style": "sentence"})
    # Deliberately query on the field's own topic only, not the user's
    # generic request text ("build a deck for...") — appending that to
    # every query dilutes the embedding toward generic deck-request words
    # and away from the actual topic. user_message is still passed to the
    # LLM below as drafting context, just not as retrieval input.
    hits = store.query(spec["query"], top_k=8)
    if not hits:
        return None

    if spec["style"] == "stat":
        style_instruction = (
            "Respond with ONLY a short headline figure for a slide's stat callout box — a "
            "number or very short phrase, max 6 words (e.g. '$600M+ TAM' or '$50M Series C'). "
            "No full sentence, no citation, no markdown formatting."
        )
    else:
        style_instruction = (
            "Respond with ONLY a single punchy sentence for a slide bullet, max 25 words. No "
            "citation, no markdown formatting."
        )

    inference_note = (
        " The context may describe the solution/offering rather than stating the problem "
        "outright — in that case you may phrase the problem the solution is clearly addressing, "
        "using ONLY the qualitative concepts already in the context (e.g. a solution offering "
        "'transparent, accessible credit' implies a problem of 'opaque, hard-to-access credit'). "
        "Do NOT add any number, scale, or quantity word (e.g. 'millions of', 'hundreds of', "
        "'most') that is not the exact figure literally stated in the context — omit scale "
        "entirely rather than estimate it."
        if field_name == "problem_statement"
        else ""
    )
    payload = (
        f"{style_instruction} Use only facts/numbers literally present in the context below — "
        f"never invent or estimate one.{inference_note} If the context below has nothing "
        "substantive to say on this specific topic, your ENTIRE response must be the single "
        "word NONE — no punctuation, no explanation of why, nothing else.\n\n"
        f"Topic: {field_name.replace('_', ' ')} for an investor deck.\n"
        f"User's request: {user_message or '(none given)'}\n\n"
        f"Retrieved context:\n{_format_hits(hits)}"
    )
    try:
        text = llm.draft_prose(build_system_prompt(), payload).strip()
    except (LLMError, LLMMalformedOutputError):
        return None

    if not text or text.strip("*_ \t").upper().startswith("NONE"):
        return None
    return text.strip("*_ \t")


def extract_deck_data(
    store: VectorStore,
    llm: LLMClient,
    known_fields: dict[str, str],
    user_message: str = "",
) -> ExtractionOutcome:
    data: dict[str, str] = {}
    missing: list[str] = []

    if "company_name" in known_fields:
        data["company_name"] = known_fields["company_name"]
    else:
        company_name = extract_text_field(store, llm, "company_name", "company name")
        if company_name:
            data["company_name"] = company_name
        else:
            missing.append("company_name")

    for field_name in _DECK_FIELD_SPECS:
        if field_name in known_fields:
            data[field_name] = known_fields[field_name]
            continue
        value = _draft_deck_field(store, llm, field_name, user_message)
        if value:
            data[field_name] = value

    return ExtractionOutcome(value=data, missing_fields=missing)


# Anti-fabrication instruction shared by every narrative-style deck
# section draft — generalized from what was originally only applied to
# the fallback path's problem_statement field (see _draft_deck_field
# above). A real fabrication ("hundreds of millions of borrowers," no
# source) was caught and fixed here once already; this must hold for
# every section, not just one field.
_DECK_NARRATIVE_GUARDRAIL = (
    "Use only facts, numbers, and claims literally present in the context below — never "
    "invent, estimate, or add a number/date/scale word (e.g. 'millions of', 'most', 'leading') "
    "that isn't the exact figure stated in the context. Every number you write must be COPIED "
    "verbatim from one single place in the context — never calculate, sum, average, or derive a "
    "new number yourself (e.g. adding two share counts together, or turning a share count into a "
    "percentage), even if the arithmetic looks simple and even if a related percentage/total is "
    "visible elsewhere in the context — if the specific figure you want isn't already written "
    "as-is somewhere in the context, omit it rather than compute it. If the context has nothing "
    "substantive to say on this topic, respond with ONLY the single word NONE — no explanation."
)


def _derive_kpi_queries(llm: LLMClient, content_hint: str) -> dict[str, str]:
    """Turns a playbook section's free-text content_hint (e.g. 'Originations,
    AUM, ROA, key trend') into 2-4 short KPI query phrases via one small
    LLM call — more robust than a brittle comma-split, since hints aren't
    always comma-delimited lists."""
    schema = {
        "type": "object",
        "properties": {"queries": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
        "required": ["queries"],
    }
    payload = (
        "Turn this slide content description into 2-4 short search-query phrases for looking "
        "up the underlying numbers, one phrase per distinct metric/topic it mentions. "
        f"Description: {content_hint!r}"
    )
    try:
        result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="derive_kpi_queries")
    except (LLMError, LLMMalformedOutputError):
        return {}
    queries = [q.strip() for q in (result.get("queries") or []) if isinstance(q, str) and q.strip()]
    return {q.lower().replace(" ", "_")[:40]: q for q in queries}


def _draft_stat_callout(llm: LLMClient, label: str, hits: list[RetrievedChunk]) -> tuple[str, str]:
    """Fallback for a metrics-flavored section where extract_kpis found no
    citable KPI rows — one forced-tool-use call for a short headline
    figure from already-retrieved context. Uses extract_structured (schema-
    validated), not draft_prose + 'respond with NONE' parsing, since a
    forced-null schema is strictly more reliable than asking a free-text
    model to self-censor to an exact sentinel string."""
    if not hits:
        return "", ""
    schema = {"type": "object", "properties": {"value": {"type": ["string", "null"]}}, "required": ["value"]}
    payload = (
        "Respond with ONLY a short headline figure (a number or very short phrase, max 6 "
        "words, e.g. '$600M+ TAM') for this metric, if and only if it's literally present in "
        f"the context below. {_DECK_NARRATIVE_GUARDRAIL}\n\nMetric: {label}\n\n"
        f"Retrieved context:\n{_format_hits(hits)}"
    )
    try:
        result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="extract_stat_callout")
    except (LLMError, LLMMalformedOutputError):
        return "", ""
    value = result.get("value")
    if not isinstance(value, str) or not value.strip() or value.strip("*_ \t").upper().startswith("NONE"):
        return "", ""
    return label, value.strip()


def _derive_narrative_query(llm: LLMClient, company_name: str, title: str, content_hint: str) -> str:
    """Generic playbook section titles/hints (e.g. 'What we do' / 'Business
    in one slide; primary product image') are slide-DESIGN instructions,
    not content search queries — they embed near-zero against the
    specific vocabulary a real corpus actually uses (verified: literal
    playbook phrasing scored 0.00 against this corpus for several
    sections). This asks the LLM to rewrite the section's intent into
    concrete search terms likely to appear in the company's own
    materials. It only sees the section's own title/hint, never the
    corpus, so it can guess better phrasing but cannot fabricate facts —
    a bad guess here just means a retrieval miss (silent SlideContent
    fallback), not a wrong fact on the slide."""
    schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    payload = (
        f"A slide titled '{title}' (intended content: {content_hint!r}) needs source material "
        f"from {company_name}'s own documents. Titles/descriptions like this are often generic "
        "slide-design instructions, not search terms. Rewrite this into a single concrete "
        f"search query (5-12 words) likely to match how {company_name}'s actual documents "
        "describe this topic in their own industry's vocabulary."
    )
    try:
        result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="derive_narrative_query")
    except (LLMError, LLMMalformedOutputError):
        return f"{title} {content_hint}".strip()
    query = result.get("query")
    return query.strip() if isinstance(query, str) and query.strip() else f"{title} {content_hint}".strip()


def _merge_hits(hit_lists: list[list[RetrievedChunk]], top_k: int = 8) -> list[RetrievedChunk]:
    """Union several retrieval result lists, de-duplicating by source chunk
    and keeping the highest score seen for each, then return the top_k. Used
    to raise recall: a single query phrasing often misses content that exists
    under different wording, so we pool hits from a few formulations."""
    best: dict[tuple[str, str], RetrievedChunk] = {}
    for hits in hit_lists:
        for h in hits:
            key = (str(h.chunk.source_path), str(h.chunk.location))
            if key not in best or h.score > best[key].score:
                best[key] = h
    return sorted(best.values(), key=lambda h: h.score, reverse=True)[:top_k]


def _gather_section_hits(
    store: VectorStore, llm: LLMClient, company_name: str, title: str, content_hint: str, top_k: int = 8
) -> list[RetrievedChunk]:
    """Retrieve context for one deck section from MULTIPLE query formulations
    and merge them — the LLM-derived corpus-specific query (good vocabulary
    match) AND the raw title+hint (literal intent). Pooling the two means the
    section gets content if EITHER formulation finds the data, which fixes the
    'data clearly exists but the section came out blank' failure mode that a
    single derived query is prone to."""
    derived = _derive_narrative_query(llm, company_name, title, content_hint)
    raw = f"{title} {content_hint}".strip()
    hit_lists = [store.query(derived, top_k=top_k)]
    if raw.lower() != derived.lower():
        hit_lists.append(store.query(raw, top_k=top_k))
    return _merge_hits(hit_lists, top_k=top_k)


def _draft_bullets(llm: LLMClient, hits: list[RetrievedChunk], topic: str) -> list[str]:
    """Shared multi-bullet drafting for narrative/team sections — 2-4
    short bullets from already-retrieved context, same NONE-on-empty and
    no-invented-figures discipline as every other drafting call in this
    module."""
    if not hits:
        return []
    payload = (
        f"Write 2-4 short bullet points (max ~20 words each, one per line, no numbering, no "
        f"markdown) for a slide about: {topic}. Use any relevant facts present in the context "
        f"below — partial or indirect coverage is fine; draft whatever the data genuinely "
        f"supports rather than holding out for a perfect match. {_DECK_NARRATIVE_GUARDRAIL} "
        f"Respond with the single word NONE ONLY if the context is entirely unrelated to "
        f"'{topic}'; if it contains ANY relevant fact, use it.\n\n"
        f"Retrieved context:\n{_format_hits(hits)}"
    )
    try:
        text = llm.draft_prose(build_system_prompt(), payload).strip()
    except (LLMError, LLMMalformedOutputError):
        return []
    if not text or text.strip("*_ \t").upper().startswith("NONE"):
        return []
    bullets = [line.strip("*_-• \t") for line in text.splitlines() if line.strip("*_-• \t")]
    return [b for b in bullets if b.upper() != "NONE"]


def draft_deck_section(
    store: VectorStore,
    llm: LLMClient,
    section: DeckSectionSpec,
    company_name: str,
    period: Optional[str] = None,
) -> SlideContent:
    """
    Drafts one playbook section (src.ingestion.brand_loader.DeckSectionSpec)
    into a renderable SlideContent, dispatching by section.section_type:

    - "metrics"/"table": try extraction.extract_kpis() first (already does
      grounded numeric extraction with citations) using KPI query phrases
      derived from the section's content_hint; render as a cited table.
      Falls back to a single stat callout if no KPI rows are found — never
      silently degrades a metrics section to vague prose.
    - everything else ("narrative"/"cover"/"closing"/"team"): 2-4 drafted
      bullets from real retrieved context, located via a corpus-specific
      query rewritten from the section's (often generic, slide-design-
      flavored) title/hint — see _derive_narrative_query. No section-type-
      specific hardcoded query (e.g. a "team" section can't be assumed to
      mean founder bios — "Cap table & investors" is also tagged "team" by
      some playbooks but needs an ownership/equity-flavored query instead;
      the per-section LLM rewrite handles both correctly from title+hint
      alone, a hardcoded query can't).

    Returns a SlideContent with empty bullets/table/callout if nothing
    grounded was found for this section at all — deck_builder.py's
    existing add_body_bullets/add_table/add_callout_box already render
    the explicit "DATA MISSING" placeholder for empty content, so no new
    missing-data handling is needed here.
    """
    if section.section_type in ("metrics", "table"):
        kpi_queries = _derive_kpi_queries(llm, section.content_hint)
        outcome = extract_kpis(store, llm, period or "most recent available period", extra_kpi_queries=kpi_queries)
        rows = [
            [kpi.name.replace("_", " ").title(), f"{kpi.value:g}", kpi.period, f"{kpi.source_document} :: {kpi.source_location}"]
            for kpi in outcome.value or []
        ]
        if rows:
            return SlideContent(
                title=section.title,
                table_headers=["Metric", "Value", "Period", "Source"],
                table_rows=rows,
            )
        # Graceful degradation for a metrics section: cited table -> single
        # stat callout -> qualitative bullets -> (only then) blank. Stricter
        # models often decline to return a bare numeric value, so without the
        # bullet fallback a data-rich section like "Business metrics" would go
        # fully blank; reuse the already-gathered hits so it's at most one more
        # draft call and no extra retrieval.
        hits = _gather_section_hits(store, llm, company_name, section.title, section.content_hint, top_k=6)
        label, value = _draft_stat_callout(llm, section.title, hits)
        if value:
            return SlideContent(title=section.title, callout_label=label, callout_value=value)
        bullets = _draft_bullets(llm, hits, section.title)
        return SlideContent(title=section.title, bullets=bullets)

    hits = _gather_section_hits(store, llm, company_name, section.title, section.content_hint)
    bullets = _draft_bullets(llm, hits, section.title)
    return SlideContent(title=section.title, bullets=bullets)


# ---------------------------------------------------------------------------
# (3) Announcement — data dict keyed by EVENT_REQUIRED_FIELDS[event_type]
# ---------------------------------------------------------------------------

def extract_announcement_data(
    store: VectorStore,
    llm: LLMClient,
    event_type: EventType,
    known_fields: dict[str, str],
    company_name: str,
) -> ExtractionOutcome:
    required = EVENT_REQUIRED_FIELDS.get(event_type, ())
    data: dict[str, str] = {}
    missing: list[str] = []

    for field_name in required:
        if field_name in known_fields:
            data[field_name] = known_fields[field_name]
            continue

        value = extract_text_field(store, llm, field_name, f"{field_name.replace('_', ' ')} {company_name}")
        if value:
            data[field_name] = value
        else:
            missing.append(field_name)

    return ExtractionOutcome(value=data, missing_fields=missing)


# ---------------------------------------------------------------------------
# (4) Capital-raise models — ModelAssumptions / DebtAssumptions
# ---------------------------------------------------------------------------

_GROUP_INCOME_STATEMENT = (
    "base_revenue", "revenue_growth_rates", "gross_margin_pct", "opex_pct_revenue",
    "da_pct_revenue", "tax_rate", "capex_pct_revenue", "nwc_pct_revenue",
)
_GROUP_BALANCE_SHEET = ("starting_cash", "starting_ppe", "starting_nwc", "starting_debt", "starting_equity")
_GROUP_FINANCING = ("interest_rate_on_debt", "raise_amount", "use_of_proceeds")

_NUMERIC_FIELDS = set(_GROUP_INCOME_STATEMENT + _GROUP_BALANCE_SHEET) - {"revenue_growth_rates"}


def _schema_for_group(field_names: tuple[str, ...]) -> dict:
    properties = {}
    for f in field_names:
        if f == "revenue_growth_rates":
            properties[f] = {"type": ["array", "null"], "items": {"type": "number"}}
        elif f == "use_of_proceeds":
            properties[f] = {"type": ["string", "null"]}
        else:
            properties[f] = {"type": ["number", "null"]}
    return {"type": "object", "properties": properties, "required": list(field_names)}


def extract_model_assumptions(
    store: VectorStore,
    llm: LLMClient,
    known_fields: dict[str, str],
) -> ExtractionOutcome:
    groups = [
        ("income statement drivers: base revenue, annual revenue growth rates, "
         "gross margin %, opex % of revenue, D&A % of revenue, tax rate, "
         "capex % of revenue, net working capital change % of revenue",
         _GROUP_INCOME_STATEMENT),
        ("opening balance sheet as of the most recent historical balance sheet: "
         "cash, net PP&E, net working capital, debt, equity",
         _GROUP_BALANCE_SHEET),
        ("financing terms: interest rate on existing debt, capital raise amount, use of proceeds",
         _GROUP_FINANCING),
    ]

    collected: dict[str, Any] = {}
    missing: list[str] = []

    for query_text, field_names in groups:
        hits = store.query(query_text, top_k=8)
        payload = (
            f"{_EXTRACTION_INSTRUCTION}\n\nTarget fields: {', '.join(field_names)}\n\n"
            f"Retrieved context:\n{_format_hits(hits)}\n\n"
            f"User-confirmed values:\n{_format_known(known_fields, field_names)}"
        )
        schema = _schema_for_group(field_names)
        try:
            result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="extract_group")
        except (LLMError, LLMMalformedOutputError):
            missing.extend(field_names)
            continue

        for field_name in field_names:
            value = result.get(field_name)
            if value is None:
                missing.append(field_name)
            else:
                collected[field_name] = value

    if missing:
        return ExtractionOutcome(value=None, missing_fields=sorted(set(missing)))

    try:
        collected["revenue_growth_rates"] = [float(x) for x in collected["revenue_growth_rates"]]
        for f in _NUMERIC_FIELDS:
            collected[f] = float(collected[f])
        assumptions = ModelAssumptions(**collected)
    except (TypeError, ValueError, KeyError) as exc:
        return ExtractionOutcome(value=None, missing_fields=[f"(assembly error: {exc})"])

    return ExtractionOutcome(value=assumptions, missing_fields=[])


_DEBT_FIELDS = ("ebitda_by_year", "facility_size", "tenor_years", "interest_rate", "amortization_profile")


def extract_debt_assumptions(
    store: VectorStore,
    llm: LLMClient,
    known_fields: dict[str, str],
) -> ExtractionOutcome:
    hits = store.query(
        "debt schedule facility size tenor interest rate EBITDA amortization covenant", top_k=8
    )
    payload = (
        f"{_EXTRACTION_INSTRUCTION}\n\nTarget fields: {', '.join(_DEBT_FIELDS)}\n\n"
        f"Retrieved context:\n{_format_hits(hits)}\n\n"
        f"User-confirmed values:\n{_format_known(known_fields, _DEBT_FIELDS)}\n\n"
        "amortization_profile must be exactly 'straight_line' or 'bullet' if present."
    )
    schema = {
        "type": "object",
        "properties": {
            "ebitda_by_year": {"type": ["array", "null"], "items": {"type": "number"}},
            "facility_size": {"type": ["number", "null"]},
            "tenor_years": {"type": ["integer", "null"]},
            "interest_rate": {"type": ["number", "null"]},
            "amortization_profile": {"type": ["string", "null"]},
        },
        "required": list(_DEBT_FIELDS),
    }
    try:
        result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="extract_debt")
    except (LLMError, LLMMalformedOutputError):
        return ExtractionOutcome(value=None, missing_fields=list(_DEBT_FIELDS))

    missing = [f for f in _DEBT_FIELDS if result.get(f) is None]
    if missing:
        return ExtractionOutcome(value=None, missing_fields=missing)

    try:
        debt = DebtAssumptions(
            ebitda_by_year=[float(x) for x in result["ebitda_by_year"]],
            facility_size=float(result["facility_size"]),
            tenor_years=int(result["tenor_years"]),
            interest_rate=float(result["interest_rate"]),
            amortization_profile=result["amortization_profile"],
        )
    except (TypeError, ValueError) as exc:
        return ExtractionOutcome(value=None, missing_fields=[f"(assembly error: {exc})"])

    return ExtractionOutcome(value=debt, missing_fields=[])
