"""Registry mapping file extensions to plain-text extraction functions.

Each extractor turns one file format into the page-wise structure the RAG
pipeline already consumes, so the rest of ingestion (chunking, embedding,
upsert) is unchanged regardless of what was uploaded.

A "page" is whatever unit is natural for the format: real pages for PDF and
other paginated documents, one page per worksheet for spreadsheets, one per
slide for presentations, and a single page for flat text formats. Downstream
code only requires the unit to be stable and 1-indexed, which every extractor
here guarantees.

Adding a format means writing an ``_extract_*`` function and adding one entry to
``EXTRACTORS`` -- no changes to the loader, the upload service, or the endpoint.
"""

import csv
import io
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple

from app.utils.exceptions import (
    PDFCorruptedError,
    PDFLoaderError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

# Text decoding is attempted in this order before falling back to a lossy
# decode. UTF-8 covers the overwhelming majority; UTF-16 catches Windows
# exports (the project's own requirements.txt is UTF-16 LE); cp1252 catches
# legacy Western-European files that would otherwise raise on smart quotes.
_TEXT_ENCODINGS = ("utf-8", "utf-16", "cp1252")

# Spreadsheet cells are joined with tabs and rows with newlines. Tabs survive
# chunking as visible column separation without inviting the model to read the
# result as prose.
_CELL_SEPARATOR = "\t"


def decode_bytes(raw: bytes) -> str:
    """Decodes bytes to text, trying common encodings before a lossy fallback.

    Args:
        raw: The raw file bytes.

    Returns:
        str: The decoded text. Never raises: the final fallback replaces
             undecodable bytes rather than failing the upload, because a file
             that is *mostly* readable is still worth ingesting.
    """
    for encoding in _TEXT_ENCODINGS:
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue

    # Last resort: never fail a text-format upload over a few bad bytes.
    return raw.decode("utf-8", errors="replace")


def _single_page(text: str) -> List[dict]:
    """Wraps flat text as the one-page structure the pipeline expects.

    Returns an empty list for blank text so the caller reports "no readable
    text" rather than ingesting an empty chunk.
    """
    stripped = text.strip()
    if not stripped:
        return []
    return [{"page": 1, "text": text, "character_count": len(stripped)}]


def _pages_from_units(units: List[str]) -> List[dict]:
    """Builds the page list from per-unit text, dropping blank units.

    Page numbers reflect the unit's real position in the source document, so a
    citation pointing at "page 3" still means the third sheet or slide even when
    the second one was blank and omitted.
    """
    pages: List[dict] = []
    for index, text in enumerate(units, start=1):
        stripped = text.strip()
        if not stripped:
            continue
        pages.append({"page": index, "text": text, "character_count": len(stripped)})
    return pages


class ExtractionOutput(NamedTuple):
    """An extractor's result: the non-blank pages plus the true unit total.

    ``total_units`` counts every page/sheet/slide the source contained,
    including blank ones the page list omits, so ``page_count`` stays truthful
    for a document whose trailing pages are empty.
    """
    pages: List[dict]
    total_units: int


def _output(pages: List[dict], total_units: int) -> ExtractionOutput:
    """Convenience constructor for an ExtractionOutput."""
    return ExtractionOutput(pages=pages, total_units=total_units)


def _extract_pdf(path: Path) -> ExtractionOutput:
    """Extracts page-wise text from PDF and other MuPDF-native formats."""
    import pymupdf

    try:
        raw = path.read_bytes()
    except OSError as err:
        raise PDFLoaderError(f"Failed to read file from disk: {path}. Error: {err}")

    # filetype is inferred from the suffix so MuPDF applies the right parser for
    # EPUB/XPS/MOBI/CBZ as well as PDF.
    filetype = path.suffix.lower().lstrip(".") or "pdf"

    try:
        doc = pymupdf.open(stream=raw, filetype=filetype)
    except Exception as err:
        raise PDFCorruptedError(
            f"File is corrupted or not a valid {filetype.upper()} document: {path}. Error: {err}"
        )

    try:
        units = [doc[number].get_text() for number in range(len(doc))]
    except Exception as err:
        raise PDFLoaderError(f"Failed to extract text from: {path}. Error: {err}")
    finally:
        doc.close()

    return _output(_pages_from_units(units), len(units))


def _extract_text(path: Path) -> ExtractionOutput:
    """Extracts text from plain-text formats (txt, md, log, source code)."""
    try:
        return _output(_single_page(decode_bytes(path.read_bytes())), 1)
    except OSError as err:
        raise PDFLoaderError(f"Failed to read text file: {path}. Error: {err}")


def _extract_docx(path: Path) -> ExtractionOutput:
    """Extracts text from Word documents, including table cell contents.

    DOCX has no reliable page boundaries before rendering, so the document is
    returned as a single page.
    """
    import docx

    try:
        document = docx.Document(str(path))
    except Exception as err:
        raise PDFCorruptedError(f"File is not a valid Word document: {path}. Error: {err}")

    parts = [paragraph.text for paragraph in document.paragraphs]

    # Table text lives outside the paragraph list and is frequently where the
    # substantive content sits, so it is appended rather than dropped.
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(_CELL_SEPARATOR.join(cells))

    return _output(_single_page("\n".join(parts)), 1)


def _extract_xlsx(path: Path) -> ExtractionOutput:
    """Extracts spreadsheet text, emitting one page per worksheet."""
    import openpyxl

    try:
        # read_only streams rows instead of building the whole object graph;
        # data_only yields cached formula results rather than "=SUM(A1:A9)".
        workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    except Exception as err:
        raise PDFCorruptedError(f"File is not a valid Excel workbook: {path}. Error: {err}")

    units: List[str] = []
    try:
        for sheet in workbook.worksheets:
            lines = [f"# Sheet: {sheet.title}"]
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if value is None else str(value) for value in row]
                if any(cell.strip() for cell in cells):
                    lines.append(_CELL_SEPARATOR.join(cells))
            # A sheet with only its title line carries no data worth ingesting.
            units.append("\n".join(lines) if len(lines) > 1 else "")
    except Exception as err:
        raise PDFLoaderError(f"Failed to read worksheet data: {path}. Error: {err}")
    finally:
        workbook.close()

    return _output(_pages_from_units(units), len(units))


def _extract_pptx(path: Path) -> ExtractionOutput:
    """Extracts presentation text, emitting one page per slide."""
    from pptx import Presentation

    try:
        presentation = Presentation(str(path))
    except Exception as err:
        raise PDFCorruptedError(f"File is not a valid PowerPoint file: {path}. Error: {err}")

    units: List[str] = []
    try:
        for slide in presentation.slides:
            lines: List[str] = []
            for shape in slide.shapes:
                # Not every shape holds text (images, lines, group frames).
                if shape.has_text_frame:
                    lines.append(shape.text_frame.text)
                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        cells = [cell.text.strip() for cell in row.cells]
                        if any(cells):
                            lines.append(_CELL_SEPARATOR.join(cells))
            units.append("\n".join(lines))
    except Exception as err:
        raise PDFLoaderError(f"Failed to read slide content: {path}. Error: {err}")

    return _output(_pages_from_units(units), len(units))


def _extract_csv(path: Path) -> ExtractionOutput:
    """Extracts delimited text, normalising rows to tab-separated lines.

    The dialect is sniffed so semicolon- and tab-delimited exports are parsed as
    tables rather than as one wide column.
    """
    try:
        text = decode_bytes(path.read_bytes())
    except OSError as err:
        raise PDFLoaderError(f"Failed to read delimited file: {path}. Error: {err}")

    try:
        dialect = csv.Sniffer().sniff(text[:8192])
    except csv.Error:
        # Sniffing fails on single-column or irregular files; comma is the
        # sane default and still yields one field per line.
        dialect = csv.excel

    try:
        rows = list(csv.reader(io.StringIO(text), dialect))
    except csv.Error as err:
        raise PDFLoaderError(f"Failed to parse delimited file: {path}. Error: {err}")

    lines = [
        _CELL_SEPARATOR.join(cell.strip() for cell in row)
        for row in rows
        if any(cell.strip() for cell in row)
    ]
    return _output(_single_page("\n".join(lines)), 1)


def _extract_html(path: Path) -> ExtractionOutput:
    """Extracts visible text from HTML/XML, discarding script and style bodies."""
    from bs4 import BeautifulSoup

    try:
        markup = decode_bytes(path.read_bytes())
    except OSError as err:
        raise PDFLoaderError(f"Failed to read HTML file: {path}. Error: {err}")

    soup = BeautifulSoup(markup, "html.parser")

    # Script and style contents are never prose; ingesting them wastes tokens
    # and pollutes retrieval with code the user never sees on the page.
    for element in soup(["script", "style", "noscript"]):
        element.decompose()

    return _output(_single_page(soup.get_text(separator="\n")), 1)


def _extract_json(path: Path) -> ExtractionOutput:
    """Extracts JSON as pretty-printed text, preserving key names as context."""
    try:
        text = decode_bytes(path.read_bytes())
    except OSError as err:
        raise PDFLoaderError(f"Failed to read JSON file: {path}. Error: {err}")

    try:
        # Re-serialising normalises minified payloads into line-per-field text,
        # which chunks far better than a single 50k-character line.
        return _output(_single_page(json.dumps(json.loads(text), indent=2, ensure_ascii=False)), 1)
    except (json.JSONDecodeError, ValueError):
        # Invalid JSON is still text worth searching, so fall back rather than
        # rejecting the upload.
        return _output(_single_page(text), 1)


def _extract_rtf(path: Path) -> ExtractionOutput:
    """Extracts text from Rich Text Format documents."""
    from striprtf.striprtf import rtf_to_text

    try:
        raw = decode_bytes(path.read_bytes())
    except OSError as err:
        raise PDFLoaderError(f"Failed to read RTF file: {path}. Error: {err}")

    try:
        return _output(_single_page(rtf_to_text(raw, errors="ignore")), 1)
    except Exception as err:
        raise PDFCorruptedError(f"File is not a valid RTF document: {path}. Error: {err}")


# Extension -> extractor. Keys are lowercase and include the leading dot.
EXTRACTORS: Dict[str, Callable[[Path], ExtractionOutput]] = {
    # Paginated documents handled natively by MuPDF.
    ".pdf": _extract_pdf,
    ".epub": _extract_pdf,
    ".xps": _extract_pdf,
    ".mobi": _extract_pdf,
    ".fb2": _extract_pdf,
    ".cbz": _extract_pdf,
    # Office formats.
    ".docx": _extract_docx,
    ".xlsx": _extract_xlsx,
    ".xlsm": _extract_xlsx,
    ".pptx": _extract_pptx,
    ".rtf": _extract_rtf,
    # Structured text.
    ".csv": _extract_csv,
    ".tsv": _extract_csv,
    ".json": _extract_json,
    ".html": _extract_html,
    ".htm": _extract_html,
    ".xml": _extract_html,
    # Plain text and common source/config formats.
    ".txt": _extract_text,
    ".md": _extract_text,
    ".markdown": _extract_text,
    ".rst": _extract_text,
    ".log": _extract_text,
    ".yaml": _extract_text,
    ".yml": _extract_text,
    ".ini": _extract_text,
    ".cfg": _extract_text,
    ".toml": _extract_text,
    ".env": _extract_text,
    ".sql": _extract_text,
    ".py": _extract_text,
    ".js": _extract_text,
    ".jsx": _extract_text,
    ".ts": _extract_text,
    ".tsx": _extract_text,
    ".java": _extract_text,
    ".c": _extract_text,
    ".h": _extract_text,
    ".cpp": _extract_text,
    ".cs": _extract_text,
    ".go": _extract_text,
    ".rb": _extract_text,
    ".php": _extract_text,
    ".sh": _extract_text,
    ".css": _extract_text,
}

# Sorted for stable, readable error messages and API documentation.
SUPPORTED_EXTENSIONS = sorted(EXTRACTORS)


def is_supported(filename: str) -> bool:
    """Reports whether a filename's extension has a registered extractor."""
    return Path(filename).suffix.lower() in EXTRACTORS


def get_extractor(filename: str) -> Callable[[Path], ExtractionOutput]:
    """Returns the extractor registered for a filename's extension.

    Args:
        filename: The filename (or path) whose extension selects the extractor.

    Returns:
        The extraction callable for that extension.

    Raises:
        UnsupportedFileTypeError: If no extractor is registered for the
            extension. Raised as a distinct type so the API layer can answer
            with a 415 naming the formats that would work.
    """
    suffix = Path(filename).suffix.lower()
    extractor = EXTRACTORS.get(suffix)

    if extractor is None:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or 'none'}'. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    return extractor
