"""
OUTCOME 2: Investor deck / business update generator.

Builds actual slide objects via `python-pptx` — titles, body text, callout
boxes, tables — laid out according to the brand colors and fonts defined in
config/settings.py (BRAND_STYLE). This module draws real shapes; it is not
a text-to-markdown-to-slide converter.

Design intent: every slide-building method takes already-grounded `data`
(numbers/claims that the orchestrator's GroundingGate has confirmed are
sourced from the corpus or supplied by the user). This module performs NO
fact invention — if a method is called with an empty/missing data field, it
renders an explicit "DATA MISSING" placeholder callout in the brand's
negative/alert color rather than fabricating filler content, so a gap is
visually obvious to whoever reviews the draft deck.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config.settings import BRAND_STYLE, OUTPUT_DIR, BrandStyle


@dataclass
class SlideContent:
    """Generic content bag for a single slide; not every field is used by
    every layout method."""

    title: str
    subtitle: str = ""
    bullets: list[str] = field(default_factory=list)
    table_headers: list[str] = field(default_factory=list)
    table_rows: list[list[str]] = field(default_factory=list)
    callout_label: str = ""
    callout_value: str = ""
    notes: str = ""


@dataclass
class DeckStructure:
    """Ordered list of sections to render. `generate_pitch_deck` uses this
    to drive a standard problem/solution/market/financials narrative, but
    any ordered list of SlideContent works with `build_custom_deck`."""

    sections: list[SlideContent] = field(default_factory=list)


MISSING_DATA_LABEL = "DATA MISSING — confirm with client before finalizing"


class DeckBuilder:
    """
    Programmatic slide generator on top of python-pptx.

    Usage:
        builder = DeckBuilder()
        structure = DeckStructure(sections=[...])
        path = builder.generate_pitch_deck(structure, data={...})
    """

    def __init__(self, brand: BrandStyle = BRAND_STYLE, output_dir: Path = OUTPUT_DIR):
        self.brand = brand
        self.output_dir = output_dir
        try:
            from pptx import Presentation
            from pptx.util import Inches
        except ImportError as exc:
            raise ImportError(
                "python-pptx is required for DeckBuilder. Run `pip install python-pptx`."
            ) from exc
        self._Presentation = Presentation
        self._Inches = Inches
        self.prs = Presentation()
        self.prs.slide_width = Inches(self.brand.slide_width_in)
        self.prs.slide_height = Inches(self.brand.slide_height_in)

    # ------------------------------------------------------------------
    # Low-level shape helpers (brand-aware)
    # ------------------------------------------------------------------

    def _hex_to_rgb(self, hex_str: str):
        from pptx.dml.color import RGBColor
        return RGBColor.from_string(hex_str)

    def _blank_slide(self):
        blank_layout = self.prs.slide_layouts[6]  # fully blank layout
        slide = self.prs.slides.add_slide(blank_layout)
        self._apply_background(slide, self.brand.background_hex)
        return slide

    def _apply_background(self, slide, hex_color: str) -> None:
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = self._hex_to_rgb(hex_color)

    def add_title(self, slide, text: str, top_in: float = 0.4) -> None:
        Inches = self._Inches
        box = slide.shapes.add_textbox(
            Inches(self.brand.slide_margin_in), Inches(top_in),
            Inches(self.brand.slide_width_in - 2 * self.brand.slide_margin_in), Inches(1.0),
        )
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = text
        font = run.font
        font.size = self._pt(self.brand.heading_size_title)
        font.bold = True
        font.name = self.brand.heading_font
        font.color.rgb = self._hex_to_rgb(self.brand.primary_hex)

    def add_subtitle(self, slide, text: str, top_in: float = 1.2) -> None:
        if not text:
            return
        Inches = self._Inches
        box = slide.shapes.add_textbox(
            Inches(self.brand.slide_margin_in), Inches(top_in),
            Inches(self.brand.slide_width_in - 2 * self.brand.slide_margin_in), Inches(0.6),
        )
        tf = box.text_frame
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = text
        run.font.size = self._pt(self.brand.heading_size_section)
        run.font.name = self.brand.body_font
        run.font.color.rgb = self._hex_to_rgb(self.brand.secondary_hex)

    def add_body_bullets(
        self, slide, bullets: list[str], top_in: float = 1.9, left_in: Optional[float] = None,
        width_in: Optional[float] = None,
    ) -> None:
        Inches = self._Inches
        left = left_in if left_in is not None else self.brand.slide_margin_in
        width = width_in if width_in is not None else (
            self.brand.slide_width_in - 2 * self.brand.slide_margin_in
        )
        box = slide.shapes.add_textbox(
            Inches(left), Inches(top_in), Inches(width),
            Inches(self.brand.slide_height_in - top_in - self.brand.slide_margin_in),
        )
        tf = box.text_frame
        tf.word_wrap = True
        bullets = bullets or [MISSING_DATA_LABEL]
        for i, bullet in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            run = p.add_run()
            run.text = f"•  {bullet}"
            run.font.size = self._pt(self.brand.body_size_default)
            run.font.name = self.brand.body_font
            is_missing = bullet == MISSING_DATA_LABEL
            run.font.color.rgb = self._hex_to_rgb(
                self.brand.negative_hex if is_missing else self.brand.text_dark_hex
            )

    def add_callout_box(
        self, slide, label: str, value: str, left_in: float, top_in: float,
        width_in: float = 3.0, height_in: float = 1.5,
    ) -> None:
        """A highlighted KPI callout: big number + small label, in the
        accent color, used for headline stats (e.g. ARR, raise size)."""
        from pptx.enum.text import PP_ALIGN

        Inches = self._Inches
        shape = slide.shapes.add_shape(1, Inches(left_in), Inches(top_in), Inches(width_in), Inches(height_in))
        shape.fill.solid()
        shape.fill.fore_color.rgb = self._hex_to_rgb(self.brand.primary_hex)
        shape.line.color.rgb = self._hex_to_rgb(self.brand.accent_hex)
        shape.line.width = self._Inches(0.02)

        tf = shape.text_frame
        tf.word_wrap = True
        is_missing = not value
        p_value = tf.paragraphs[0]
        p_value.alignment = PP_ALIGN.CENTER
        run_value = p_value.add_run()
        run_value.text = value if value else "N/A"
        run_value.font.size = self._pt(28)
        run_value.font.bold = True
        run_value.font.name = self.brand.heading_font
        run_value.font.color.rgb = self._hex_to_rgb(
            self.brand.negative_hex if is_missing else self.brand.accent_hex
        )

        p_label = tf.add_paragraph()
        p_label.alignment = PP_ALIGN.CENTER
        run_label = p_label.add_run()
        run_label.text = label if not is_missing else f"{label} — {MISSING_DATA_LABEL}"
        run_label.font.size = self._pt(self.brand.body_size_footnote + 2)
        run_label.font.name = self.brand.body_font
        run_label.font.color.rgb = self._hex_to_rgb(self.brand.text_light_hex)

    def add_table(
        self, slide, headers: list[str], rows: list[list[str]], top_in: float = 1.9,
    ) -> None:
        Inches = self._Inches
        if not rows:
            rows = [[MISSING_DATA_LABEL] + [""] * max(len(headers) - 1, 0)]
        n_rows, n_cols = len(rows) + 1, max(len(headers), 1)
        left = self.brand.slide_margin_in
        width = self.brand.slide_width_in - 2 * self.brand.slide_margin_in
        height = min(0.4 * n_rows, self.brand.slide_height_in - top_in - self.brand.slide_margin_in)

        graphic_frame = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top_in), Inches(width), Inches(height))
        table = graphic_frame.table

        for col_idx, header in enumerate(headers):
            cell = table.cell(0, col_idx)
            cell.text = header
            cell.fill.solid()
            cell.fill.fore_color.rgb = self._hex_to_rgb(self.brand.primary_hex)
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.color.rgb = self._hex_to_rgb(self.brand.text_light_hex)
                    run.font.bold = True
                    run.font.size = self._pt(self.brand.body_size_default)

        for row_idx, row in enumerate(rows, start=1):
            for col_idx in range(n_cols):
                value = row[col_idx] if col_idx < len(row) else ""
                cell = table.cell(row_idx, col_idx)
                cell.text = str(value)
                for p in cell.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.size = self._pt(self.brand.body_size_default)
                        run.font.name = self.brand.body_font

    def _pt(self, size: int):
        from pptx.util import Pt
        return Pt(size)

    # ------------------------------------------------------------------
    # Mid-level: one SlideContent -> one rendered slide
    # ------------------------------------------------------------------

    def render_section_slide(self, content: SlideContent) -> None:
        slide = self._blank_slide()
        self.add_title(slide, content.title)
        self.add_subtitle(slide, content.subtitle)

        top = 1.9 if content.subtitle else 1.6

        if content.callout_label or content.callout_value:
            self.add_callout_box(
                slide, content.callout_label, content.callout_value,
                left_in=self.brand.slide_width_in - 3.5, top_in=0.5,
            )

        if content.table_headers:
            self.add_table(slide, content.table_headers, content.table_rows, top_in=top)
        elif content.bullets:
            self.add_body_bullets(slide, content.bullets, top_in=top)
        else:
            self.add_body_bullets(slide, [], top_in=top)  # renders MISSING_DATA placeholder

        if content.notes:
            slide.notes_slide.notes_text_frame.text = content.notes

    # ------------------------------------------------------------------
    # High-level entry points
    # ------------------------------------------------------------------

    def build_custom_deck(self, structure: DeckStructure, filename: str) -> Path:
        for section in structure.sections:
            self.render_section_slide(section)
        return self._save(filename)

    @staticmethod
    def scaffold_pitch_structure(data: dict, base: Optional[DeckStructure] = None) -> DeckStructure:
        """
        Build (without rendering or saving) the canonical problem / solution /
        market / financials / the-ask DeckStructure from `data`, a dict
        expected to (optionally) contain keys:
            "company_name", "problem_statement", "solution_summary",
            "market_size", "tam_sam_som" (table rows), "financial_headline"
            (callout), "financial_table_headers", "financial_table_rows",
            "raise_amount", "use_of_proceeds".

        `base` may pre-populate `.sections`; any canonical section whose title
        is already present is not duplicated. Any key missing from `data`
        leaves that field empty, which downstream renders as an explicit
        MISSING_DATA placeholder — per the zero-hallucination mandate, nothing
        here invents a market size, financial figure, or raise amount.

        Separated from generate_pitch_deck so the two-stage HTML→PPTX pipeline
        can obtain the structure and route it through the HTML stage rather
        than rendering a .pptx directly.
        """
        structure = base if base is not None else DeckStructure()
        company = data.get("company_name", "")
        title_prefix = f"{company} — " if company else ""
        existing_titles = {s.title.lower() for s in structure.sections}

        def _maybe_add(content: SlideContent) -> None:
            if content.title.lower() not in existing_titles:
                structure.sections.append(content)

        _maybe_add(SlideContent(
            title=f"{title_prefix}The Problem",
            bullets=[data["problem_statement"]] if data.get("problem_statement") else [],
        ))
        _maybe_add(SlideContent(
            title=f"{title_prefix}Our Solution",
            bullets=[data["solution_summary"]] if data.get("solution_summary") else [],
        ))
        _maybe_add(SlideContent(
            title=f"{title_prefix}Market Opportunity",
            callout_label="Market Size (TAM)",
            callout_value=data.get("market_size", ""),
            table_headers=["Segment", "Size", "Notes"] if data.get("tam_sam_som") else [],
            table_rows=data.get("tam_sam_som", []),
        ))
        _maybe_add(SlideContent(
            title=f"{title_prefix}Financial Overview",
            callout_label="Headline Metric",
            callout_value=data.get("financial_headline", ""),
            table_headers=data.get("financial_table_headers", []),
            table_rows=data.get("financial_table_rows", []),
        ))
        _maybe_add(SlideContent(
            title=f"{title_prefix}The Ask",
            callout_label="Raise Amount",
            callout_value=data.get("raise_amount", ""),
            bullets=[data["use_of_proceeds"]] if data.get("use_of_proceeds") else [],
        ))
        return structure

    def generate_pitch_deck(self, structure: DeckStructure, data: dict) -> Path:
        """Build a core problem / solution / market / financials investor pitch
        deck and save it as a .pptx. Thin wrapper over scaffold_pitch_structure
        + build_custom_deck, retained for direct/standalone use."""
        company = data.get("company_name", "")
        structure = self.scaffold_pitch_structure(data, base=structure)
        return self.build_custom_deck(structure, filename=f"{company or 'pitch'}_deck.pptx")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self, filename: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not filename.lower().endswith(".pptx"):
            filename += ".pptx"
        out_path = self.output_dir / filename
        self.prs.save(str(out_path))
        return out_path
