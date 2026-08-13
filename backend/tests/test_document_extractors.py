"""Tests for the per-format text extraction registry.

Every extractor is exercised against a real file of its format built in a
temporary directory, so these tests verify actual parsing behaviour rather than
mocked library calls.
"""

import json
from pathlib import Path

import pytest

from app.services.document_extractors import (
    EXTRACTORS,
    SUPPORTED_EXTENSIONS,
    decode_bytes,
    get_extractor,
    is_supported,
)
from app.services.pdf_loader import PDFLoader
from app.utils.exceptions import (
    NoReadableTextError,
    PDFCorruptedError,
    UnsupportedFileTypeError,
)


# =====================================================================
# FIXTURES: real files, one per format
# =====================================================================

@pytest.fixture
def pdf_file(tmp_path) -> Path:
    """A two-page PDF whose second page is deliberately blank."""
    import pymupdf

    path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Quarterly revenue grew 12 percent.")
    doc.new_page()  # blank trailing page
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def docx_file(tmp_path) -> Path:
    """A Word document containing both a paragraph and a table."""
    import docx

    path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("Employee handbook intro.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Role"
    table.cell(1, 0).text = "Ada"
    table.cell(1, 1).text = "Engineer"
    document.save(str(path))
    return path


@pytest.fixture
def xlsx_file(tmp_path) -> Path:
    """A workbook with one populated sheet and one empty sheet."""
    import openpyxl

    path = tmp_path / "sample.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["Region", "Total"])
    sheet.append(["North", 100])
    workbook.create_sheet("Empty")
    workbook.save(str(path))
    return path


@pytest.fixture
def pptx_file(tmp_path) -> Path:
    """A single-slide presentation with a title."""
    from pptx import Presentation

    path = tmp_path / "sample.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "Roadmap 2026"
    presentation.save(str(path))
    return path


def extract(path: Path):
    """Runs the registered extractor for a path and returns its output."""
    return get_extractor(path.name)(path)


# =====================================================================
# REGISTRY LOOKUP
# =====================================================================

def test_registry_lookup_is_case_insensitive():
    """Verify an uppercase extension resolves to the same extractor."""
    assert is_supported("REPORT.PDF")
    assert get_extractor("REPORT.PDF") is get_extractor("report.pdf")


def test_unsupported_extension_raises_with_guidance():
    """Verify the error names the offending type and lists valid ones."""
    with pytest.raises(UnsupportedFileTypeError) as exc_info:
        get_extractor("archive.zip")

    message = str(exc_info.value)
    assert "'.zip'" in message
    assert ".pdf" in message


def test_file_without_extension_is_unsupported():
    """Verify a bare filename has no extractor and says so clearly."""
    assert not is_supported("README")
    with pytest.raises(UnsupportedFileTypeError) as exc_info:
        get_extractor("README")
    assert "'none'" in str(exc_info.value)


def test_supported_extensions_matches_the_registry():
    """Verify the advertised list is exactly the registry's keys, sorted."""
    assert SUPPORTED_EXTENSIONS == sorted(EXTRACTORS)


def test_every_registered_extension_is_lowercase_and_dotted():
    """Verify key hygiene, since lookup lowercases the suffix before matching."""
    for extension in EXTRACTORS:
        assert extension.startswith(".")
        assert extension == extension.lower()


# =====================================================================
# PER-FORMAT EXTRACTION
# =====================================================================

def test_pdf_extraction_reports_blank_pages_but_omits_them(pdf_file):
    """Verify blank pages count toward the total yet yield no ingested page."""
    result = extract(pdf_file)

    assert result.total_units == 2       # both pages exist
    assert len(result.pages) == 1        # only the non-blank one is kept
    assert result.pages[0]["page"] == 1
    assert "Quarterly revenue" in result.pages[0]["text"]


def test_docx_extraction_includes_table_cells(docx_file):
    """Verify table text is captured, not just paragraph text."""
    text = extract(docx_file).pages[0]["text"]

    assert "Employee handbook intro." in text
    assert "Ada" in text and "Engineer" in text


def test_xlsx_extraction_emits_one_page_per_populated_sheet(xlsx_file):
    """Verify sheets become pages and empty sheets are skipped."""
    result = extract(xlsx_file)

    assert result.total_units == 2       # Sales + Empty
    assert len(result.pages) == 1        # Empty contributes nothing
    text = result.pages[0]["text"]
    assert "Sheet: Sales" in text
    assert "North" in text and "100" in text


def test_pptx_extraction_reads_slide_titles(pptx_file):
    """Verify slide shape text is extracted."""
    assert "Roadmap 2026" in extract(pptx_file).pages[0]["text"]


def test_plain_text_extraction(tmp_path):
    """Verify plain text is returned as a single page."""
    path = tmp_path / "notes.txt"
    path.write_text("Plain notes about the project.")

    result = extract(path)

    assert result.total_units == 1
    assert result.pages[0]["text"] == "Plain notes about the project."


def test_csv_extraction_normalises_rows(tmp_path):
    """Verify delimited rows survive as readable lines."""
    path = tmp_path / "data.csv"
    path.write_text("name,score\nada,99\nbob,80\n")

    text = extract(path).pages[0]["text"]

    assert "ada" in text and "99" in text
    assert "bob" in text and "80" in text


def test_csv_extraction_handles_semicolon_delimiters(tmp_path):
    """Verify the dialect is sniffed rather than assuming commas."""
    path = tmp_path / "euro.csv"
    path.write_text("name;score\nada;99\nbob;80\n")

    text = extract(path).pages[0]["text"]

    # Sniffed correctly, the delimiter is consumed and never appears in output.
    assert ";" not in text
    assert "ada" in text and "99" in text


def test_html_extraction_drops_script_and_style(tmp_path):
    """Verify non-visible markup is excluded from the extracted text."""
    path = tmp_path / "page.html"
    path.write_text(
        "<html><style>body{color:red}</style><body>"
        "<h1>Title</h1><script>alert('x')</script><p>Body text.</p>"
        "</body></html>"
    )

    text = extract(path).pages[0]["text"]

    assert "Title" in text and "Body text." in text
    assert "alert" not in text
    assert "color:red" not in text


def test_json_extraction_pretty_prints(tmp_path):
    """Verify minified JSON is expanded so it chunks sensibly."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"product": "widget", "price": 42}))

    text = extract(path).pages[0]["text"]

    assert "product" in text and "widget" in text
    assert "\n" in text  # re-serialised across lines, not one long line


def test_malformed_json_falls_back_to_raw_text(tmp_path):
    """Verify invalid JSON is still ingested rather than rejected."""
    path = tmp_path / "broken.json"
    path.write_text("{not valid json at all")

    assert "not valid json" in extract(path).pages[0]["text"]


# =====================================================================
# FAILURE BEHAVIOUR
# =====================================================================

def test_wrong_bytes_for_extension_raise_corrupted(tmp_path):
    """Verify a text file named .pdf fails as corrupt, not as a crash."""
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"this is definitely not a pdf")

    with pytest.raises(PDFCorruptedError):
        extract(path)


def test_blank_text_file_yields_no_pages(tmp_path):
    """Verify whitespace-only content produces zero pages."""
    path = tmp_path / "blank.txt"
    path.write_text("   \n\n   ")

    assert extract(path).pages == []


# =====================================================================
# DECODING
# =====================================================================

@pytest.mark.parametrize(
    "encoding, text",
    [
        ("utf-8", "café résumé"),
        ("utf-16", "utf-16 encoded text"),
        ("cp1252", "smart “quotes” here"),
    ],
)
def test_decode_bytes_handles_common_encodings(encoding, text):
    """Verify each attempted encoding round-trips its own content."""
    assert text in decode_bytes(text.encode(encoding))


def test_decode_bytes_never_raises_on_binary():
    """Verify undecodable bytes degrade to replacement rather than failing."""
    assert isinstance(decode_bytes(b"\xff\xfe\x00\x01binary\x80"), str)


# =====================================================================
# LOADER INTEGRATION
# =====================================================================

def test_loader_dispatches_by_extension(docx_file):
    """Verify PDFLoader routes a non-PDF through the right extractor."""
    result = PDFLoader().extract(document_id="doc-1", file_path=docx_file)

    assert result["document_id"] == "doc-1"
    assert result["page_count"] == 1
    assert "Employee handbook" in result["text"]


def test_loader_reports_true_page_count_with_trailing_blank(pdf_file):
    """Verify page_count counts blank pages while chunking skips them."""
    result = PDFLoader().extract(document_id="doc-2", file_path=pdf_file)

    assert result["page_count"] == 2
    assert result["non_empty_page_count"] == 1


def test_loader_rejects_unsupported_type(tmp_path):
    """Verify the unsupported-type error survives the loader boundary.

    The loader wraps unexpected errors as PDFLoaderError; this must pass through
    unchanged so the API can answer 415 instead of 500.
    """
    path = tmp_path / "archive.zip"
    path.write_bytes(b"PK\x03\x04")

    with pytest.raises(UnsupportedFileTypeError):
        PDFLoader().extract(document_id="doc-3", file_path=path)


def test_loader_raises_when_document_has_no_text(tmp_path):
    """Verify an all-blank document is reported as having no readable text."""
    path = tmp_path / "blank.txt"
    path.write_text("     ")

    with pytest.raises(NoReadableTextError):
        PDFLoader().extract(document_id="doc-4", file_path=path)
