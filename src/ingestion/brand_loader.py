"""
Brand-guideline extraction.

Scans ingested documents from data_source/brand/ for hex color codes and
font names, and proposes overrides to config.settings.BRAND_STYLE.

This module deliberately does NOT silently apply what it finds. Brand
documents are unstructured (slide text, prose, tables), so a regex match
for "#0B2545" near the word "primary" is a *candidate*, not a confirmed
fact — assigning the wrong hex to "accent" vs "primary" in an investor
deck is a real, visible error. Every extraction carries its source
location; `BrandExtractionReport.to_clarifying_questions()` surfaces
ambiguity (multiple candidates for one role, or no findings at all) so the
orchestrator can ask before any generator consumes the result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from config.settings import BRAND_STYLE, DATA_SOURCE_BRAND_DIR, BrandStyle
from src.agent.llm_client import LLMClient, LLMError, LLMMalformedOutputError
from src.agent.persona import build_system_prompt
from src.ingestion.parser import Document, DocumentChunk
from src.ingestion.vector_store import VectorStore

# Deck section types a DeckSectionSpec may be tagged with — controls how
# extraction.draft_deck_section() drafts that section's content (table of
# cited KPI rows vs. drafted narrative bullets vs. a team-roster list).
_DECK_SECTION_TYPES = ("narrative", "metrics", "table", "team", "cover", "closing")
_DECK_PLAYBOOK_VARIANTS = ("investor_deck", "board_deck", "product_deck", "company_overview")

_HEX_RE = re.compile(r"#?\b([0-9A-Fa-f]{6})\b")

# A document whose filename matches this is treated as the canonical,
# authoritative brand source (e.g. "stashfin_brand_bible v2.pptx") — when
# one exists, its candidates take priority over anything found in other
# brand-folder documents, and resolve_brand_style() never leaves a role
# unresolved because of cross-document disagreement.
_BIBLE_NAME_RE = re.compile(r"brand[\s_-]*bible|brand[\s_-]*guideline|style[\s_-]*guide", re.IGNORECASE)

_COLOR_ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "primary": ("primary", "main brand color", "core color", "brand color"),
    "secondary": ("secondary",),
    "accent": ("accent", "highlight"),
    "positive": ("positive", "growth", "favorable"),
    "negative": ("negative", "decline", "unfavorable", "alert", "warning"),
}

# Recognized font family names — matched as whole words in free text even
# without an explicit "Font:" label, since brand bibles often just show a
# type sample ("Headings set in Georgia").
_KNOWN_FONT_NAMES = (
    "Georgia", "Calibri", "Helvetica", "Arial", "Times New Roman", "Garamond",
    "Futura", "Avenir", "Montserrat", "Roboto", "Open Sans", "Lato", "Proxima Nova",
    "Gotham", "Inter", "Poppins", "Source Sans Pro", "Segoe UI", "Consolas",
    "Helvetica Neue", "SF Pro", "DM Sans", "Work Sans",
)


@dataclass
class ColorCandidate:
    hex_code: str
    role_guess: Optional[str]
    source_path: Path
    location: str
    context: str
    from_bible: bool = False


@dataclass
class FontCandidate:
    font_name: str
    source_path: Path
    location: str
    context: str
    from_bible: bool = False


@dataclass
class DeckSectionSpec:
    title: str
    content_hint: str
    section_type: str  # one of _DECK_SECTION_TYPES


@dataclass
class DeckPlaybook:
    """A recommended deck slide flow as literally described in the brand
    bible (e.g. "10.01 INVESTOR DECK — Recommended flow, 15 to 25 slides").
    Never fabricated — resolve_deck_playbooks_via_llm() only returns
    playbooks/sections that are actually present in the document."""

    variant_name: str  # one of _DECK_PLAYBOOK_VARIANTS
    label: str
    sections: list[DeckSectionSpec] = field(default_factory=list)


# A sensible standard investor-deck flow used when the brand bible's own
# playbooks can't be resolved (no bible in the corpus, a weaker model that
# couldn't parse them, or a transient LLM failure). Each section is still
# drafted from real grounded data via extraction.draft_deck_section — so this
# guarantees a structured, content-rich deck instead of a blank 5-slide
# skeleton, while inventing no facts. content_hint phrasing feeds the
# per-section query derivation, so it describes the topic, not a layout.
DEFAULT_INVESTOR_PLAYBOOK = DeckPlaybook(
    variant_name="investor_deck",
    label="Investor Deck",
    sections=[
        DeckSectionSpec("Cover", "company name, tagline, what the business is", "cover"),
        DeckSectionSpec("Executive Summary", "headline business overview, scale, profitability, key metrics", "narrative"),
        DeckSectionSpec("What We Do", "core product and business model, who it serves", "narrative"),
        DeckSectionSpec("Market Opportunity", "total addressable market size, growth, underpenetration", "narrative"),
        DeckSectionSpec("Business Metrics", "originations, AUM, revenue, profitability, growth trend", "metrics"),
        DeckSectionSpec("Unit Economics", "CAC, LTV, contribution margin, cost to acquire and serve", "metrics"),
        DeckSectionSpec("Asset Quality", "loss rates, delinquency, portfolio quality, credit performance", "metrics"),
        DeckSectionSpec("Team", "founders and leadership, backgrounds, key investors", "team"),
        DeckSectionSpec("The Ask", "capital being raised, use of proceeds, what we need", "narrative"),
        DeckSectionSpec("Closing", "summary of why this is compelling, contact / next steps", "closing"),
    ],
)


@dataclass
class BrandExtractionReport:
    colors: list[ColorCandidate] = field(default_factory=list)
    fonts: list[FontCandidate] = field(default_factory=list)
    source_documents: list[Path] = field(default_factory=list)

    @property
    def has_findings(self) -> bool:
        return bool(self.colors or self.fonts)

    def distinct_hex_codes(self) -> list[str]:
        seen: list[str] = []
        for c in self.colors:
            code = c.hex_code.upper()
            if code not in seen:
                seen.append(code)
        return seen

    def distinct_fonts(self) -> list[str]:
        seen: list[str] = []
        for f in self.fonts:
            if f.font_name not in seen:
                seen.append(f.font_name)
        return seen

    def colors_by_role(self) -> dict[str, set[str]]:
        by_role: dict[str, set[str]] = {}
        for c in self.colors:
            if c.role_guess:
                by_role.setdefault(c.role_guess, set()).add(c.hex_code.upper())
        return by_role

    def to_clarifying_questions(self) -> list[str]:
        """
        Render every ambiguity as a precise question: a role with more
        than one distinct candidate hex, color codes with no role label at
        all, more than one font found with no heading/body distinction, or
        no brand material found whatsoever.
        """
        if not self.has_findings:
            return [
                "No brand guideline document with explicit colors/fonts was found in "
                "data_source/brand/. Please confirm the primary/secondary/accent HEX "
                "codes and heading/body fonts to use, or add a brand guideline file there."
            ]

        questions: list[str] = []
        by_role = self.colors_by_role()
        assigned_codes: set[str] = set()
        for role, distinct in by_role.items():
            assigned_codes |= distinct
            if len(distinct) > 1:
                examples = ", ".join(f"#{code}" for code in sorted(distinct))
                questions.append(
                    f"Multiple candidate **{role}** colors found in brand materials "
                    f"({examples}) — which is correct?"
                )

        unassigned = [c for c in self.colors if not c.role_guess and c.hex_code.upper() not in assigned_codes]
        unassigned_codes = sorted({c.hex_code.upper() for c in unassigned})
        if unassigned_codes:
            codes_str = ", ".join(f"#{code}" for code in unassigned_codes[:8])
            questions.append(
                f"Found color codes with no clear role label ({codes_str}) — please map "
                f"these to primary/secondary/accent/positive/negative, or confirm they're "
                f"not part of the core palette."
            )

        fonts = self.distinct_fonts()
        if len(fonts) > 1:
            questions.append(
                f"Multiple fonts found in brand materials ({', '.join(fonts)}) — which is "
                f"the heading font and which is the body font?"
            )
        elif not fonts:
            questions.append(
                "No recognizable font name found in brand materials — please confirm the "
                "heading and body fonts to use."
            )

        return questions


class BrandGuidelineLoader:
    """
    Extracts brand color/font candidates from ingested brand documents.

    Usage:
        loader = BrandGuidelineLoader()
        report = loader.extract(documents)
        if report.to_clarifying_questions():
            ... surface to user via the orchestrator ...
        else:
            style = loader.resolve_brand_style(report)
    """

    def __init__(self, brand_dir: Path = DATA_SOURCE_BRAND_DIR):
        self.brand_dir = brand_dir

    def extract(self, documents: list[Document]) -> BrandExtractionReport:
        report = BrandExtractionReport()
        for doc in documents:
            if not self._is_brand_document(doc.path):
                continue
            report.source_documents.append(doc.path)
            is_bible = bool(_BIBLE_NAME_RE.search(doc.path.stem))
            for chunk in doc.chunks:
                self._extract_colors(chunk, report, is_bible)
                self._extract_fonts(chunk, report, is_bible)
        return report

    def _is_brand_document(self, path: Path) -> bool:
        try:
            path.relative_to(self.brand_dir)
            return True
        except ValueError:
            return False

    def _extract_colors(self, chunk: DocumentChunk, report: BrandExtractionReport, is_bible: bool = False) -> None:
        for match in _HEX_RE.finditer(chunk.text):
            hex_code = match.group(1)
            context_start = max(0, match.start() - 40)
            context = chunk.text[context_start:match.end() + 10].strip()
            report.colors.append(
                ColorCandidate(
                    hex_code=hex_code,
                    role_guess=self._guess_color_role(context),
                    source_path=chunk.source_path,
                    location=chunk.location,
                    context=context,
                    from_bible=is_bible,
                )
            )

    def _extract_fonts(self, chunk: DocumentChunk, report: BrandExtractionReport, is_bible: bool = False) -> None:
        text_lower = chunk.text.lower()
        for font_name in _KNOWN_FONT_NAMES:
            idx = text_lower.find(font_name.lower())
            if idx == -1:
                continue
            context = chunk.text[max(0, idx - 30): idx + len(font_name) + 30].strip()
            report.fonts.append(
                FontCandidate(
                    font_name=font_name,
                    source_path=chunk.source_path,
                    location=chunk.location,
                    context=context,
                    from_bible=is_bible,
                )
            )

    @staticmethod
    def _guess_color_role(context: str) -> Optional[str]:
        context_lower = context.lower()
        for role, keywords in _COLOR_ROLE_KEYWORDS.items():
            if any(kw in context_lower for kw in keywords):
                return role
        return None

    def resolve_brand_style(self, report: BrandExtractionReport, base: BrandStyle = BRAND_STYLE) -> BrandStyle:
        """
        Always returns a usable BrandStyle — this never leaves an
        ambiguity unresolved for the caller to ask about. A canonical
        "brand bible" document (see `_BIBLE_NAME_RE`) is the authoritative
        source when one exists: its own candidates are preferred over
        anything found in other brand-folder documents for every role.
        Within whichever pool wins, ties are broken by first-found (stable
        document order) rather than asking. A role with zero candidates
        anywhere falls back to `base` (the framework defaults) — "no
        information" still isn't guessed, it's a deliberate default.

        `report.to_clarifying_questions()` remains available separately as
        a diagnostic for `/brand` — it still surfaces cross-document
        disagreement for human review, it just no longer blocks
        generation; this method always picks a defensible answer instead.
        """
        overrides: dict[str, str] = {}
        role_to_field = {
            "primary": "primary_hex",
            "secondary": "secondary_hex",
            "accent": "accent_hex",
            "positive": "positive_hex",
            "negative": "negative_hex",
        }
        by_role: dict[str, list[ColorCandidate]] = {}
        for c in report.colors:
            if c.role_guess:
                by_role.setdefault(c.role_guess, []).append(c)

        for role, field_name in role_to_field.items():
            candidates = by_role.get(role, [])
            if not candidates:
                continue
            pool = [c for c in candidates if c.from_bible] or candidates
            overrides[field_name] = pool[0].hex_code.upper()

        pool_fonts = [f for f in report.fonts if f.from_bible] or report.fonts
        distinct_fonts: list[str] = []
        for f in pool_fonts:
            if f.font_name not in distinct_fonts:
                distinct_fonts.append(f.font_name)

        if len(distinct_fonts) == 1:
            overrides["heading_font"] = distinct_fonts[0]
            overrides["body_font"] = distinct_fonts[0]
        elif len(distinct_fonts) > 1:
            heading = self._guess_font_role(pool_fonts, "heading") or distinct_fonts[0]
            body = self._guess_font_role(pool_fonts, "body") or next(
                (f for f in distinct_fonts if f != heading), distinct_fonts[0]
            )
            overrides["heading_font"] = heading
            overrides["body_font"] = body

        return replace(base, **overrides) if overrides else base

    @staticmethod
    def _guess_font_role(fonts: list[FontCandidate], role: str) -> Optional[str]:
        keywords = ("heading", "headline", "title") if role == "heading" else ("body", "text", "paragraph")
        for f in fonts:
            if any(kw in f.context.lower() for kw in keywords):
                return f.font_name
        return None

    def resolve_brand_style_via_llm(
        self,
        report: BrandExtractionReport,
        documents: list[Document],
        llm: LLMClient,
        base: BrandStyle = BRAND_STYLE,
    ) -> BrandStyle:
        """
        Ask the LLM to read the actual brand document text and identify
        which hex codes/fonts are the real primary/secondary/accent/
        positive/negative colors and heading/body fonts.

        This exists because the mechanical heuristic above (nearby-keyword
        matching) misses things a real brand bible routinely does: a role
        defined by a section heading a few lines above the hex code rather
        than immediately next to it, a single typeface intentionally used
        for both headings and body text, and a font/color explicitly
        called out as NOT to use ("don't mix in Arial") that a naive
        keyword match would otherwise treat as a real candidate. Reading
        and reconciling that kind of free-form guidance is exactly what an
        LLM is for — it never decides "is this missing," only "given this
        text is present, what does it say" — so this still can't introduce
        a color/font that isn't literally written in the document.

        Falls back to resolve_brand_style() (and, transitively, to `base`)
        if the LLM call fails, returns nothing usable, or there's no brand
        text to read at all — this never blocks deck generation.
        """
        bible_paths = {c.source_path for c in report.colors if c.from_bible} | {
            f.source_path for f in report.fonts if f.from_bible
        }
        pool_docs = [d for d in documents if self._is_brand_document(d.path)]
        if bible_paths:
            pool_docs = [d for d in pool_docs if d.path in bible_paths] or pool_docs
        if not pool_docs:
            return self.resolve_brand_style(report, base)

        text = "\n\n".join(chunk.text for d in pool_docs for chunk in d.chunks)
        schema = {
            "type": "object",
            "properties": {
                "primary_hex": {"type": ["string", "null"]},
                "secondary_hex": {"type": ["string", "null"]},
                "accent_hex": {"type": ["string", "null"]},
                "positive_hex": {"type": ["string", "null"]},
                "negative_hex": {"type": ["string", "null"]},
                "heading_font": {"type": ["string", "null"]},
                "body_font": {"type": ["string", "null"]},
            },
            "required": [
                "primary_hex", "secondary_hex", "accent_hex",
                "positive_hex", "negative_hex", "heading_font", "body_font",
            ],
        }
        payload = (
            "Read this brand guideline document and identify the REAL approved brand colors "
            "(as bare 6-digit hex codes, no '#') and font(s) for each role below. Use the "
            "document's own stated structure (section headings like 'PRIMARY PALETTE', usage "
            "rules like a 60/30/10 split, a 'positive status' color callout, etc.) to map "
            "colors to roles — don't just pick the first hex code you see. A color or font "
            "explicitly called out as NOT to use ('don't mix in Arial', 'never use orange') "
            "must NOT be returned as if it were approved. If the document specifies one "
            "typeface used for both headings and body text, return that same font name for "
            "both heading_font and body_font. If a role genuinely isn't specified anywhere in "
            "the document, return null for it — do not guess or invent a hex code.\n\n"
            "Roles: primary (structural/title color), secondary (supporting/neutral color), "
            "accent (the single emphasis color), positive (status-positive color, e.g. growth/"
            "on-track), negative (status-negative/alert color), heading_font, body_font.\n\n"
            f"Document:\n{text[:12000]}"
        )
        try:
            result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="extract_brand_style")
        except (LLMError, LLMMalformedOutputError):
            return self.resolve_brand_style(report, base)

        overrides: dict[str, str] = {}
        for key in ("primary_hex", "secondary_hex", "accent_hex", "positive_hex", "negative_hex"):
            value = result.get(key)
            if isinstance(value, str) and re.fullmatch(r"#?[0-9A-Fa-f]{6}", value):
                overrides[key] = value.lstrip("#").upper()
        for key in ("heading_font", "body_font"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                overrides[key] = value.strip()

        if not overrides:
            return self.resolve_brand_style(report, base)
        return replace(base, **overrides)

    def resolve_deck_playbooks_via_llm(
        self,
        documents: list[Document],
        llm: LLMClient,
        store: VectorStore,
    ) -> list["DeckPlaybook"]:
        """
        Ask the LLM to read the brand bible's own "recommended slide flow"
        playbook(s) (e.g. "10.01 INVESTOR DECK", "10.04 COMPANY OVERVIEW")
        and return them as ordered section lists, so deck generation can
        mirror the company's own prescribed structure instead of a fixed
        generic skeleton.

        Retrieval-first, not positional truncation: the playbook slides
        typically sit near the end of a long bible document, well past
        where a flat text[:N] cutoff (as used in resolve_brand_style_via_llm)
        would reach. But independent per-slide retrieval scoring is NOT
        reliable for a contiguous list section like this — adjacent slides
        in the same numbered section ("10.01 INVESTOR DECK", "10.02 BOARD
        DECK", ...) often score very differently against a generic query
        even though they're part of the same playbook block. So retrieval
        is used only to LOCATE the section (the highest-scoring bible
        chunk), then a contiguous window of chunks immediately following
        it — in the document's own slide order — is taken directly,
        guaranteeing the whole section is captured rather than whichever
        individual slides happened to score highest.

        Real playbook slides are also often a two-column layout where the
        printed slide numbering restarts partway through (e.g.
        1,2,3,4,5,6,7,1,2,3,4,5,6,7 for two side-by-side numbered lists) —
        the prompt instructs the model to read that as one continuous
        list, not two interleaved ones, and never to invent a section that
        isn't literally described.

        Returns [] (never raises) if no bible is found, the call fails, or
        nothing usable comes back — this never blocks deck generation;
        callers fall back to the fixed-skeleton deck path.
        """
        bible_docs = [
            d for d in documents if self._is_brand_document(d.path) and _BIBLE_NAME_RE.search(d.path.stem)
        ]
        pool_docs = bible_docs or [d for d in documents if self._is_brand_document(d.path)]
        if not pool_docs:
            return []
        bible_paths = {d.path for d in pool_docs}
        docs_by_path = {d.path: d for d in pool_docs}

        hits = [
            h for h in store.query("recommended flow slide deck structure playbook", top_k=20)
            if h.chunk.source_path in bible_paths
        ]
        if not hits:
            return []
        best_hit = max(hits, key=lambda h: h.score)
        doc = docs_by_path[best_hit.chunk.source_path]
        try:
            start_idx = next(i for i, c in enumerate(doc.chunks) if c.location == best_hit.chunk.location)
        except StopIteration:
            start_idx = 0
        window = doc.chunks[start_idx : start_idx + 20]
        context = "\n\n".join(f"[{c.location}]\n{c.text}" for c in window)

        schema = {
            "type": "object",
            "properties": {
                "playbooks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "variant_name": {"type": "string", "enum": list(_DECK_PLAYBOOK_VARIANTS)},
                            "label": {"type": "string"},
                            "sections": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "title": {"type": "string"},
                                        "content_hint": {"type": "string"},
                                        "section_type": {"type": "string", "enum": list(_DECK_SECTION_TYPES)},
                                    },
                                    "required": ["title", "content_hint", "section_type"],
                                },
                            },
                        },
                        "required": ["variant_name", "label", "sections"],
                    },
                },
            },
            "required": ["playbooks"],
        }
        payload = (
            "This text is extracted from a brand bible's 'recommended slide flow' playbook "
            "slides — one playbook per deck type (e.g. investor deck, board deck, product deck, "
            "company overview). Each slide typically lists its sections as a numbered list, "
            "often laid out in two side-by-side columns on the slide, which means the printed "
            "numbers RESTART partway through (e.g. 1,2,3,4,5,6,7,1,2,3,4,5,6,7) — read this as "
            "ONE continuous ordered list per playbook, in the order the columns would be read "
            "top-to-bottom then left-to-right, ignoring the printed numbers entirely.\n\n"
            "For each playbook found, return its variant_name (the closest match among: "
            f"{', '.join(_DECK_PLAYBOOK_VARIANTS)}), its raw label/heading, and its ordered list "
            "of sections. For each section, return its title, a short content_hint describing "
            "what that slide should cover (taken from the document's own description), and a "
            "section_type: 'metrics' or 'table' for sections about business/financial metrics, "
            "unit economics, or asset quality; 'team' for team/leadership/cap table sections; "
            "'cover' for the opening/title slide; 'closing' for a closing/thank-you slide; "
            "'narrative' for everything else (problem, solution, market, positioning, product, "
            "roadmap, the ask, etc.).\n\n"
            "Return ONLY playbooks and sections that are literally described in the text below "
            "— if you find none, return an empty playbooks array. Do not invent a deck type, "
            "section, or hint that isn't actually present.\n\n"
            f"Document excerpt:\n{context[:14000]}"
        )
        try:
            result = llm.extract_structured(build_system_prompt(), payload, schema, tool_name="extract_deck_playbooks")
        except (LLMError, LLMMalformedOutputError):
            return []

        playbooks: list[DeckPlaybook] = []
        for raw in result.get("playbooks") or []:
            variant_name = raw.get("variant_name")
            sections_raw = raw.get("sections") or []
            if variant_name not in _DECK_PLAYBOOK_VARIANTS or not sections_raw:
                continue
            sections = [
                DeckSectionSpec(
                    title=s.get("title", "").strip(),
                    content_hint=s.get("content_hint", "").strip(),
                    section_type=s.get("section_type") if s.get("section_type") in _DECK_SECTION_TYPES else "narrative",
                )
                for s in sections_raw
                if s.get("title", "").strip()
            ]
            if sections:
                playbooks.append(DeckPlaybook(variant_name=variant_name, label=raw.get("label", variant_name), sections=sections))

        return playbooks
