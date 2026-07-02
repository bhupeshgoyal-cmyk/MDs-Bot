"""
Stage 2 of the two-stage deck pipeline: convert an HTML deck (produced by
html_deck_builder.py, and optionally hand-edited afterward) into a native,
editable .pptx.

The conversion parses the HTML back into deck_builder.SlideContent objects
and feeds them to the existing DeckBuilder.build_custom_deck — so the
PowerPoint is genuinely DERIVED FROM the HTML (its text, bullets, tables,
and callouts are whatever the HTML currently says), while the slides remain
real, editable PowerPoint shapes/tables rather than flat screenshots.

Parsing uses only the stdlib html.parser (no third-party dependency). It
relies on the stable, semantic markup html_deck_builder emits — the `.missing`
placeholder class is deliberately dropped so an empty slide round-trips to an
empty SlideContent (the .pptx builder re-emits its own DATA MISSING marker)
rather than to a spurious bullet.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

from config.settings import BRAND_STYLE, OUTPUT_DIR, BrandStyle
from src.generators.deck_builder import DeckBuilder, DeckStructure, SlideContent


class _DeckHTMLParser(HTMLParser):
    """State machine that reconstructs an ordered list of SlideContent from
    the markup emitted by html_deck_builder.HtmlDeckBuilder."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[SlideContent] = []
        self._cur: Optional[SlideContent] = None
        self._mode: Optional[str] = None
        self._text: list[str] = []
        self._in_tbody = False
        self._cur_row: list[str] = []

    @staticmethod
    def _classes(attrs: list[tuple[str, Optional[str]]]) -> list[str]:
        return (dict(attrs).get("class") or "").split()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        classes = self._classes(attrs)
        if tag == "section" and "slide" in classes:
            self._cur = SlideContent(title="")
        elif self._cur is None:
            return
        elif tag == "h1" and "slide-title" in classes:
            self._begin("title")
        elif tag == "p" and "slide-subtitle" in classes:
            self._begin("subtitle")
        elif tag == "p" and "missing" in classes:
            self._begin("missing")  # captured then discarded
        elif "callout-value" in classes:
            self._begin("callout_value")
        elif "callout-label" in classes:
            self._begin("callout_label")
        elif tag == "tbody":
            self._in_tbody = True
        elif tag == "tr":
            self._cur_row = []
        elif tag == "th":
            self._begin("th")
        elif tag == "td":
            self._begin("td")
        elif tag == "li":
            self._begin("li")

    def handle_data(self, data: str) -> None:
        if self._mode is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._cur is None:
            return
        text = "".join(self._text).strip()
        if tag == "h1" and self._mode == "title":
            self._cur.title = text
            self._end()
        elif tag == "p" and self._mode == "subtitle":
            self._cur.subtitle = text
            self._end()
        elif tag == "p" and self._mode == "missing":
            self._end()  # placeholder text intentionally dropped
        elif tag == "div" and self._mode == "callout_value":
            self._cur.callout_value = "" if text == "N/A" else text
            self._end()
        elif tag == "div" and self._mode == "callout_label":
            self._cur.callout_label = text
            self._end()
        elif tag == "th":
            self._cur.table_headers.append(text)
            self._end()
        elif tag == "td":
            self._cur_row.append(text)
            self._end()
        elif tag == "tr" and self._in_tbody:
            if self._cur_row:
                self._cur.table_rows.append(self._cur_row)
            self._cur_row = []
        elif tag == "tbody":
            self._in_tbody = False
        elif tag == "li" and self._mode == "li":
            if text:
                self._cur.bullets.append(text)
            self._end()
        elif tag == "section":
            self.sections.append(self._cur)
            self._cur = None
            self._end()

    def _begin(self, mode: str) -> None:
        self._mode = mode
        self._text = []

    def _end(self) -> None:
        self._mode = None
        self._text = []


def parse_html_deck(html_text: str) -> list[SlideContent]:
    parser = _DeckHTMLParser()
    parser.feed(html_text)
    parser.close()
    return parser.sections


def html_deck_to_pptx(
    html_path: Path,
    brand: BrandStyle = BRAND_STYLE,
    output_dir: Path = OUTPUT_DIR,
    filename: Optional[str] = None,
) -> Path:
    """Read an HTML deck file and build the corresponding .pptx from it."""
    html_path = Path(html_path)
    if not html_path.exists():
        raise FileNotFoundError(f"HTML deck not found: {html_path}")

    sections = parse_html_deck(html_path.read_text(encoding="utf-8"))
    if not sections:
        raise ValueError(
            f"No slides found in {html_path.name} — expected one or more "
            '<section class="slide"> blocks.'
        )

    out_name = filename or (html_path.stem + ".pptx")
    builder = DeckBuilder(brand=brand, output_dir=output_dir)
    return builder.build_custom_deck(DeckStructure(sections=sections), filename=out_name)
