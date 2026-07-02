"""
Stage 1 of the two-stage deck pipeline: render a grounded DeckStructure
(an ordered list of deck_builder.SlideContent) into a self-contained,
brand-styled HTML deck that can be opened/reviewed in a browser.

This is a DETERMINISTIC template render — it makes no LLM calls and invents
no content. It only lays out whatever already-grounded SlideContent the
extraction layer produced, so it adds no new fabrication surface: the
zero-hallucination discipline lives entirely upstream (extraction.py), and
this stage is pure presentation.

The emitted markup is intentionally simple and semantic (stable class names,
one `<section class="slide">` per slide, `<h1 class="slide-title">`,
`<ul class="bullets">`, `<table>`, `<div class="callout">`) so that stage 2
(html_deck_converter.py) can parse it straight back into SlideContent and
build the .pptx from it. A human may edit the HTML between the two stages —
the conversion reads whatever the edited HTML says.
"""

from __future__ import annotations

import html
from pathlib import Path

from config.settings import BRAND_STYLE, OUTPUT_DIR, BrandStyle
from src.generators.deck_builder import MISSING_DATA_LABEL, DeckStructure, SlideContent


class HtmlDeckBuilder:
    """Renders a DeckStructure into a single standalone .html file."""

    def __init__(self, brand: BrandStyle = BRAND_STYLE, output_dir: Path = OUTPUT_DIR):
        self.brand = brand
        self.output_dir = output_dir

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_html_deck(self, structure: DeckStructure, filename: str) -> Path:
        slides_html = "\n".join(self._render_slide(s) for s in structure.sections)
        document = _HTML_TEMPLATE.format(style=self._stylesheet(), slides=slides_html)
        return self._save(document, filename)

    # ------------------------------------------------------------------
    # Per-slide rendering
    # ------------------------------------------------------------------

    def _render_slide(self, content: SlideContent) -> str:
        parts: list[str] = []
        parts.append(f'  <h1 class="slide-title">{html.escape(content.title)}</h1>')
        if content.subtitle:
            parts.append(f'  <p class="slide-subtitle">{html.escape(content.subtitle)}</p>')

        if content.callout_label or content.callout_value:
            parts.append(self._render_callout(content.callout_label, content.callout_value))

        has_body = False
        if content.table_headers:
            parts.append(self._render_table(content.table_headers, content.table_rows))
            has_body = True
        elif content.bullets:
            parts.append(self._render_bullets(content.bullets))
            has_body = True

        # Mirror the .pptx behavior: a slide with no callout AND no body shows
        # an explicit, visually-obvious DATA MISSING marker rather than a blank
        # slide. The marker uses a distinct class the converter deliberately
        # ignores, so it round-trips to an empty SlideContent (the .pptx
        # builder then re-emits its own placeholder) — never to a fake bullet.
        if not has_body and not (content.callout_label or content.callout_value):
            parts.append(f'  <p class="missing">{html.escape(MISSING_DATA_LABEL)}</p>')

        return f'<section class="slide">\n' + "\n".join(parts) + "\n</section>"

    def _render_bullets(self, bullets: list[str]) -> str:
        items = "\n".join(f"    <li>{html.escape(b)}</li>" for b in bullets)
        return f'  <ul class="bullets">\n{items}\n  </ul>'

    def _render_table(self, headers: list[str], rows: list[list[str]]) -> str:
        head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
        body_rows = []
        for row in rows or []:
            cells = "".join(
                f"<td>{html.escape(str(row[i] if i < len(row) else ''))}</td>"
                for i in range(len(headers))
            )
            body_rows.append(f"      <tr>{cells}</tr>")
        body = "\n".join(body_rows)
        return (
            "  <table>\n"
            f"    <thead><tr>{head}</tr></thead>\n"
            f"    <tbody>\n{body}\n    </tbody>\n"
            "  </table>"
        )

    def _render_callout(self, label: str, value: str) -> str:
        shown_value = html.escape(value) if value else "N/A"
        value_class = "callout-value" + ("" if value else " missing")
        return (
            '  <div class="callout">\n'
            f'    <div class="{value_class}">{shown_value}</div>\n'
            f'    <div class="callout-label">{html.escape(label)}</div>\n'
            "  </div>"
        )

    # ------------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------------

    def _stylesheet(self) -> str:
        b = self.brand
        return _CSS_TEMPLATE.format(
            background=f"#{b.background_hex}",
            primary=f"#{b.primary_hex}",
            secondary=f"#{b.secondary_hex}",
            accent=f"#{b.accent_hex}",
            text_dark=f"#{b.text_dark_hex}",
            text_light=f"#{b.text_light_hex}",
            negative=f"#{b.negative_hex}",
            grid=f"#{b.neutral_grid_hex}",
            heading_font=b.heading_font,
            body_font=b.body_font,
            ratio=f"{b.slide_width_in} / {b.slide_height_in}",
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self, document: str, filename: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not filename.lower().endswith(".html"):
            filename += ".html"
        out_path = self.output_dir / filename
        out_path.write_text(document, encoding="utf-8")
        return out_path


_CSS_TEMPLATE = """
    :root {{
      --bg: {background};
      --primary: {primary};
      --secondary: {secondary};
      --accent: {accent};
      --text-dark: {text_dark};
      --text-light: {text_light};
      --negative: {negative};
      --grid: {grid};
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 32px;
      background: #eceff3;
      font-family: "{body_font}", Arial, sans-serif;
      color: var(--text-dark);
    }}
    .slide {{
      position: relative;
      width: 100%; max-width: 1100px; margin: 0 auto 28px;
      aspect-ratio: {ratio};
      background: var(--bg);
      border: 1px solid var(--grid);
      border-radius: 6px;
      box-shadow: 0 2px 10px rgba(0,0,0,0.08);
      padding: 44px 52px;
      overflow: hidden;
    }}
    .slide-title {{
      font-family: "{heading_font}", Georgia, serif;
      color: var(--primary);
      font-size: 30px; font-weight: 700; margin: 0 0 6px;
    }}
    .slide-subtitle {{
      color: var(--secondary);
      font-size: 18px; margin: 0 0 18px;
    }}
    .bullets {{ font-size: 17px; line-height: 1.5; padding-left: 22px; }}
    .bullets li {{ margin-bottom: 10px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 14px; }}
    th {{ background: var(--primary); color: var(--text-light); text-align: left; padding: 8px 10px; }}
    td {{ border: 1px solid var(--grid); padding: 7px 10px; }}
    tbody tr:nth-child(even) {{ background: #f5f7fa; }}
    .callout {{
      position: absolute; top: 40px; right: 52px;
      background: var(--primary); border: 2px solid var(--accent);
      border-radius: 4px; padding: 14px 18px; text-align: center; max-width: 320px;
    }}
    .callout-value {{ color: var(--accent); font-size: 26px; font-weight: 700; font-family: "{heading_font}", Georgia, serif; }}
    .callout-value.missing {{ color: var(--negative); }}
    .callout-label {{ color: var(--text-light); font-size: 12px; margin-top: 4px; }}
    .missing {{ color: var(--negative); font-weight: 600; font-size: 16px; }}
"""

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deck preview</title>
<style>{style}</style>
</head>
<body>
{slides}
</body>
</html>
"""
