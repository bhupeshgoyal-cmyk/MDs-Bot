"""
The actual measurements, all deterministic (no LLM):

  * fabrication scan — pull every "significant" number out of the artifact and
    check whether it appears verbatim anywhere in the retrieved corpus. A
    number that doesn't is a fabrication FLAG. This is intentionally
    conservative (substring match against a comma/space/currency-normalized
    corpus, so a real figure is very unlikely to be missed) — in the baseline
    we have no provenance tags, so a Python-COMPUTED number (a variance, a sum)
    that isn't literally in the corpus will also flag. That over-counts the
    baseline, which is the safe direction: Phase 2's provenance tags can only
    reduce flags, never inflate them, so the "must not increase flags" gate
    stays honest.

  * fill rate — fraction of an artifact's content units that carry real
    content vs a DATA MISSING / empty placeholder. Deck = slides; MIS = its
    three sections; announcement = headline+body present.

  * citation coverage — where the artifact cites sources (MIS KPI rows, deck
    metric tables), what fraction of content units carry one. Baseline decks
    mostly don't, which is the gap Phase 2's per-fact citations close.
"""

from __future__ import annotations

import re
from pathlib import Path

MISSING = "DATA MISSING"

# A "significant" number: has a financial marker ($ ₹ % suffix) OR a decimal
# point OR >=4 digits. Bare 1-3 digit integers (bullet counts, "4 pillars") are
# skipped as noise. Years and large counts are kept — they're real claims.
_TOKEN_RE = re.compile(
    r"[\$₹]?\s?\d[\d,]*(?:\.\d+)?\s?(?:%|bps|x|K|MM|M|Bn|B|Cr|crore|million|billion|trillion)?\+?",
    re.IGNORECASE,
)
_SUFFIX_RE = re.compile(r"(%|bps|x|k|mm|m|bn|b|cr|crore|million|billion|trillion)\+?$", re.IGNORECASE)


def _normalize_num(tok: str) -> str:
    """Lowercase; drop spaces, commas, leading currency, trailing '+'."""
    t = tok.strip().lower().replace(",", "").replace(" ", "")
    t = t.lstrip("$₹").rstrip("+")
    return t


def _is_significant(tok: str) -> bool:
    raw = tok.strip()
    digits = re.sub(r"[^\d]", "", raw)
    if not digits:
        return False
    if any(m in raw for m in ("$", "₹", "%")) or _SUFFIX_RE.search(raw):
        return True
    if "." in raw:
        return True
    return len(digits) >= 4


def extract_numbers(text: str) -> list[str]:
    seen: list[str] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group().strip()
        if tok and _is_significant(tok):
            seen.append(tok)
    return seen


def normalize_corpus(corpus_text: str) -> str:
    return corpus_text.lower().replace(",", "").replace(" ", "")


def fabrication_scan(artifact_text: str, normalized_corpus: str) -> dict:
    """Return {n_numbers, n_flags, flags:[{value, context}]}."""
    numbers = extract_numbers(artifact_text)
    flags = []
    for tok in numbers:
        norm = _normalize_num(tok)
        # Require a couple of digits to be worth checking (avoid matching "%").
        if len(re.sub(r"[^\d]", "", norm)) < 2:
            continue
        if norm and norm not in normalized_corpus:
            ctx = _context_of(artifact_text, tok)
            flags.append({"value": tok, "context": ctx})
    return {"n_numbers": len(numbers), "n_flags": len(flags), "flags": flags}


def _context_of(text: str, tok: str, width: int = 60) -> str:
    i = text.find(tok)
    if i < 0:
        return tok
    s = max(0, i - width)
    return " ".join(text[s : i + len(tok) + width].split())


# ---------------------------------------------------------------------------
# Artifact -> text / structured inspection
# ---------------------------------------------------------------------------

def artifact_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pptx":
        return _pptx_text(path)
    if suffix in (".xlsx", ".xls"):
        return _xlsx_text(path)
    if suffix in (".html", ".htm"):
        return re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8"))
    return path.read_text(encoding="utf-8", errors="ignore")


def _pptx_text(path: Path) -> str:
    from pptx import Presentation

    out: list[str] = []
    for s in Presentation(str(path)).slides:
        for sh in s.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip():
                out.append(sh.text_frame.text)
            if sh.has_table:
                for row in sh.table.rows:
                    out.append(" | ".join(c.text for c in row.cells))
    return "\n".join(out)


def _xlsx_text(path: Path) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), data_only=True, read_only=True)
    out: list[str] = []
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            cells = [str(v) for v in row if v is not None]
            if cells:
                out.append(" | ".join(cells))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Fill rate + citation coverage, per artifact type
# ---------------------------------------------------------------------------

def deck_fill(path: Path) -> dict:
    """Slides with real content / total slides; plus citation coverage
    (slides carrying a source table)."""
    from pptx import Presentation

    slides = list(Presentation(str(path)).slides)
    filled = 0
    cited = 0
    per_slide = []
    for s in slides:
        texts = [sh.text_frame.text.strip() for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        has_table = any(sh.has_table for sh in s.shapes)
        title = texts[0].splitlines()[0] if texts else "?"
        body = " ".join(texts[1:])
        is_filled = has_table or (bool(body) and MISSING not in body) or (bool(body) and len(body) >= 60)
        # A slide that only says DATA MISSING is not filled.
        if body and MISSING in body and not has_table and len(body) < 60:
            is_filled = False
        has_cite = _table_has_source(s)
        filled += int(is_filled)
        cited += int(has_cite)
        per_slide.append({"title": title[:40], "filled": is_filled, "cited": has_cite})
    n = len(slides) or 1
    return {
        "unit": "slides",
        "total": len(slides),
        "filled": filled,
        "fill_rate": round(filled / n, 3),
        "citation_coverage": round(cited / n, 3),
        "per_slide": per_slide,
    }


def _table_has_source(slide) -> bool:
    for sh in slide.shapes:
        if sh.has_table:
            headers = [c.text.strip().lower() for c in sh.table.rows[0].cells]
            if "source" in headers:
                return True
    return False


def mis_fill(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    sections = ["EXECUTIVE SUMMARY", "KPI TABLE", "PERFORMANCE COMMENTARY"]
    populated = 0
    for sec in sections:
        # section considered populated if it has at least one "- " bullet under it
        m = re.search(re.escape(sec) + r"\n((?:- .*\n?)+)", text)
        if m and m.group(1).strip():
            populated += 1
    kpi_rows = len(re.findall(r"^- .*::", text, re.MULTILINE))  # cited KPI lines
    total_bullets = len(re.findall(r"^- ", text, re.MULTILINE))
    return {
        "unit": "sections",
        "total": len(sections),
        "filled": populated,
        "fill_rate": round(populated / len(sections), 3),
        "citation_coverage": round((kpi_rows / total_bullets), 3) if total_bullets else 0.0,
        "kpi_rows_cited": kpi_rows,
    }


def announcement_fill(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    paras = [p for p in text.split("\n") if p.strip()]
    has_headline = bool(paras)
    n_missing = text.count(MISSING)
    body_len = len(text.split())
    filled = has_headline and body_len > 40 and n_missing == 0
    return {
        "unit": "document",
        "total": 1,
        "filled": int(filled),
        "fill_rate": 1.0 if filled else 0.0,
        "citation_coverage": 0.0,
        "word_count": body_len,
        "data_missing_count": n_missing,
    }


def generic_fill(path: Path) -> dict:
    """Fallback for models (.xlsx) — record that it built + rough size; balance
    audit result is captured from the pipeline message, not here."""
    from openpyxl import load_workbook

    try:
        wb = load_workbook(str(path), data_only=True, read_only=True)
        sheets = wb.sheetnames
    except Exception:
        sheets = []
    return {
        "unit": "workbook",
        "total": len(sheets),
        "filled": len(sheets),
        "fill_rate": None,  # not a fill-rate concept for a model; balance audit is the signal
        "citation_coverage": 0.0,
        "sheets": sheets,
    }


def fill_for(workstream: str, path: Path) -> dict:
    if path.suffix.lower() == ".pptx":
        return deck_fill(path)
    if workstream == "mis":
        return mis_fill(path)
    if workstream == "announcement":
        return announcement_fill(path)
    if "model" in workstream:
        return generic_fill(path)
    # default: try deck if pptx else generic text
    return announcement_fill(path)
