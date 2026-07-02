"""
Document ingestion engine.

Walks the configured data_source/ directory, extracts text content from
PDFs, PPTX, XLSX, and Markdown/plain-text files, and normalizes everything
into a common `Document` representation that downstream components
(vector_store.py, agent/orchestrator.py) can consume.

Design intent: this module ONLY extracts and structures raw content. It
performs no summarization, no inference, and no generation — that
separation is what lets the agent layer guarantee groundedness later.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

from config.settings import DATA_SOURCE_DIR

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".xlsx", ".xls", ".docx", ".md", ".markdown", ".txt"}


@dataclass
class DocumentChunk:
    """A single retrievable unit of text extracted from a source file."""

    chunk_id: str
    source_path: Path
    source_type: str          # "pdf" | "pptx" | "xlsx" | "markdown" | "text"
    location: str             # e.g. "page 4", "slide 7", "sheet 'MIS Q1'!A1:F1"
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Document:
    """A fully parsed source file: metadata plus its constituent chunks."""

    path: Path
    source_type: str
    modified_at: datetime
    chunks: list[DocumentChunk] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join(chunk.text for chunk in self.chunks)


class ParsingError(RuntimeError):
    """Raised when a source file cannot be parsed at all."""


class DocumentParser:
    """
    Discovers and parses every supported file under data_source/.

    Usage:
        parser = DocumentParser()
        documents = parser.ingest_all()
    """

    def __init__(self, root_dir: Path = DATA_SOURCE_DIR):
        self.root_dir = root_dir

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def discover_files(self) -> list[Path]:
        """Find every supported file under root_dir, skipping hidden/index
        dirs and Office's transient lock files (e.g. "~$Board Deck.pptx",
        created while the real file is open elsewhere) — those aren't
        content, and attempting to parse them just produces noise."""
        files: list[Path] = []
        for path in self.root_dir.rglob("*"):
            if path.is_dir():
                continue
            if any(part.startswith(".") for part in path.parts):
                continue
            if path.name.startswith("~$"):
                continue
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(path)
        return sorted(files)

    # ------------------------------------------------------------------
    # Top-level entry point
    # ------------------------------------------------------------------

    def ingest_all(self) -> list[Document]:
        """Parse every discoverable file. Failures are logged, not raised,
        so one corrupt deck doesn't take down the whole ingestion run."""
        documents: list[Document] = []
        for path in self.discover_files():
            try:
                documents.append(self.parse_file(path))
            except ParsingError as exc:
                logger.warning("Skipping %s: %s", path, exc)
        return documents

    def parse_file(self, path: Path) -> Document:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(path)
        if suffix == ".pptx":
            return self._parse_pptx(path)
        if suffix in (".xlsx", ".xls"):
            return self._parse_xlsx(path)
        if suffix == ".docx":
            return self._parse_docx(path)
        if suffix in (".md", ".markdown", ".txt"):
            return self._parse_text(path)
        raise ParsingError(f"Unsupported extension: {suffix}")

    # ------------------------------------------------------------------
    # Per-format parsers
    # ------------------------------------------------------------------

    def _parse_pdf(self, path: Path) -> Document:
        """Extract text page-by-page from a PDF.

        Requires `pypdf` (or `PyPDF2` as a fallback). Import is deferred so
        the rest of the framework works even if a PDF library isn't
        installed yet.
        """
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise ParsingError(
                "pypdf is not installed. Run `pip install pypdf` to parse PDFs."
            ) from exc

        try:
            reader = PdfReader(str(path))
        except Exception as exc:  # noqa: BLE001 - surface any pdf-lib failure uniformly
            raise ParsingError(f"Could not open PDF: {exc}") from exc

        doc = Document(path=path, source_type="pdf", modified_at=_mtime(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            doc.chunks.append(
                DocumentChunk(
                    chunk_id=_chunk_id(path, f"page-{page_num}"),
                    source_path=path,
                    source_type="pdf",
                    location=f"page {page_num}",
                    text=text,
                )
            )
        return doc

    def _parse_pptx(self, path: Path) -> Document:
        """Extract text frame-by-frame and table-by-table from a PPTX deck.

        Requires `python-pptx`.
        """
        try:
            from pptx import Presentation  # type: ignore
        except ImportError as exc:
            raise ParsingError(
                "python-pptx is not installed. Run `pip install python-pptx`."
            ) from exc

        try:
            prs = Presentation(str(path))
        except Exception as exc:  # noqa: BLE001
            raise ParsingError(f"Could not open PPTX: {exc}") from exc

        doc = Document(path=path, source_type="pptx", modified_at=_mtime(path))
        for slide_num, slide in enumerate(prs.slides, start=1):
            texts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    frame_text = "\n".join(
                        p.text for p in shape.text_frame.paragraphs if p.text
                    )
                    if frame_text:
                        texts.append(frame_text)
                if shape.has_table:
                    table = shape.table
                    for row in table.rows:
                        row_text = " | ".join(cell.text for cell in row.cells)
                        if row_text.strip(" |"):
                            texts.append(row_text)
            if not texts:
                continue
            doc.chunks.append(
                DocumentChunk(
                    chunk_id=_chunk_id(path, f"slide-{slide_num}"),
                    source_path=path,
                    source_type="pptx",
                    location=f"slide {slide_num}",
                    text="\n".join(texts),
                )
            )
        return doc

    def _parse_xlsx(self, path: Path) -> Document:
        """Extract cell values sheet-by-sheet from a workbook.

        Requires `openpyxl`. We read computed values (data_only=True) so
        formula-driven historical MIS/model outputs are captured as the
        numbers an analyst actually saw, not raw formula strings.
        """
        try:
            from openpyxl import load_workbook  # type: ignore
        except ImportError as exc:
            raise ParsingError(
                "openpyxl is not installed. Run `pip install openpyxl`."
            ) from exc

        try:
            wb = load_workbook(str(path), data_only=True, read_only=True)
        except Exception as exc:  # noqa: BLE001
            raise ParsingError(f"Could not open workbook: {exc}") from exc

        doc = Document(path=path, source_type="xlsx", modified_at=_mtime(path))
        for sheet in wb.worksheets:
            rows_text: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                cells = [str(v) for v in row if v is not None]
                if cells:
                    rows_text.append(" | ".join(cells))
            if not rows_text:
                continue
            doc.chunks.append(
                DocumentChunk(
                    chunk_id=_chunk_id(path, f"sheet-{sheet.title}"),
                    source_path=path,
                    source_type="xlsx",
                    location=f"sheet '{sheet.title}'",
                    text="\n".join(rows_text),
                    metadata={"sheet_name": sheet.title},
                )
            )
        return doc

    def _parse_docx(self, path: Path) -> Document:
        """Extract paragraph and table text from a Word document.

        Requires `python-docx`. Used for meeting notes, board minutes, and
        FAQ documents — the framework's main source of qualitative
        commentary/drivers, as opposed to the numeric data in MIS/model
        workbooks.
        """
        try:
            import docx  # type: ignore  # python-docx
        except ImportError as exc:
            raise ParsingError(
                "python-docx is not installed. Run `pip install python-docx` to parse .docx files."
            ) from exc

        try:
            word_doc = docx.Document(str(path))
        except Exception as exc:  # noqa: BLE001
            raise ParsingError(f"Could not open DOCX: {exc}") from exc

        doc = Document(path=path, source_type="docx", modified_at=_mtime(path))

        para_num = 0
        for para in word_doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            para_num += 1
            doc.chunks.append(
                DocumentChunk(
                    chunk_id=_chunk_id(path, f"para-{para_num}"),
                    source_path=path,
                    source_type="docx",
                    location=f"paragraph {para_num}",
                    text=text,
                )
            )

        for table_num, table in enumerate(word_doc.tables, start=1):
            rows_text = []
            for row in table.rows:
                row_text = " | ".join(cell.text for cell in row.cells)
                if row_text.strip(" |"):
                    rows_text.append(row_text)
            if not rows_text:
                continue
            doc.chunks.append(
                DocumentChunk(
                    chunk_id=_chunk_id(path, f"table-{table_num}"),
                    source_path=path,
                    source_type="docx",
                    location=f"table {table_num}",
                    text="\n".join(rows_text),
                )
            )

        return doc

    def _parse_text(self, path: Path) -> Document:
        """Read a markdown/plaintext file whole, chunked by paragraph."""
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise ParsingError(f"Could not read text file: {exc}") from exc

        doc = Document(
            path=path,
            source_type="markdown" if path.suffix.lower() in (".md", ".markdown") else "text",
            modified_at=_mtime(path),
        )
        paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
        for idx, para in enumerate(paragraphs, start=1):
            doc.chunks.append(
                DocumentChunk(
                    chunk_id=_chunk_id(path, f"para-{idx}"),
                    source_path=path,
                    source_type=doc.source_type,
                    location=f"paragraph {idx}",
                    text=para,
                )
            )
        return doc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime)


def _chunk_id(path: Path, suffix: str) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    return f"{digest}:{suffix}"


def iter_all_chunks(documents: Iterable[Document]) -> Iterator[DocumentChunk]:
    """Flatten a collection of Documents into a single chunk stream."""
    for doc in documents:
        yield from doc.chunks
