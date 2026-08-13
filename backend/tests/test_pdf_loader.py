"""Unit tests for the PDFLoader service.

Verifies correct plain text extraction, page order preservation, empty page skipping,
and appropriate raising of custom exceptions for corrupted, empty, or unreadable PDFs.
"""

import os
import tempfile
from pathlib import Path
import fitz
import pytest

from app.services.pdf_loader import PDFLoader
from app.utils.exceptions import (
    PDFLoaderError,
    PDFCorruptedError,
    PDFOpenError,
    NoReadableTextError,
)


@pytest.fixture
def pdf_loader() -> PDFLoader:
    """Fixture to provide a PDFLoader instance."""
    return PDFLoader()


def test_extract_valid_pdf(pdf_loader: PDFLoader):
    """Verify that a valid PDF's text is correctly extracted page-by-page with document_id preservation.

    Ensures that empty pages are skipped, page order is preserved, and full text is generated.
    """
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    test_doc_id = "test-document-uuid-123"

    try:
        # Create a valid PDF with three pages (Page 1 has text, Page 2 is empty, Page 3 has text)
        doc = fitz.open()
        
        page1 = doc.new_page()
        page1.insert_text((50, 50), "Hello from Page 1!")
        
        # Adding empty page 2
        doc.new_page()
        
        page3 = doc.new_page()
        page3.insert_text((50, 50), "Welcome to Page 3.")
        
        doc.save(tmp_path)
        doc.close()

        # Execute extraction
        result = pdf_loader.extract(document_id=test_doc_id, file_path=tmp_path)

        # Assert correct structure and values
        assert result["document_id"] == test_doc_id
        assert result["page_count"] == 3
        
        # Verify page 2 was skipped
        assert len(result["pages"]) == 2
        
        # Verify page details (1-based index)
        assert result["pages"][0]["page"] == 1
        assert "Hello from Page 1!" in result["pages"][0]["text"]
        
        assert result["pages"][1]["page"] == 3
        assert "Welcome to Page 3." in result["pages"][1]["text"]
        
        # Verify complete document text
        assert "Hello from Page 1!" in result["text"]
        assert "Welcome to Page 3." in result["text"]
        assert "\n\n" in result["text"]  # Separation between pages

        # Verify metadata additions
        assert result["non_empty_page_count"] == 2
        assert result["pages"][0]["character_count"] == len("Hello from Page 1!")
        assert result["pages"][1]["character_count"] == len("Welcome to Page 3.")
        
        expected_char_count = len("Hello from Page 1!") + len("Welcome to Page 3.")
        assert result["character_count"] == expected_char_count

    finally:
        import gc
        gc.collect()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_extract_legacy_compatibility(pdf_loader: PDFLoader):
    """Verify that extract_text works as a legacy wrapper and returns a document_id."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Legacy compatibility test.")
        doc.save(tmp_path)
        doc.close()

        # Call legacy method
        result = pdf_loader.extract_text(tmp_path)

        assert result["document_id"] == "legacy-id"
        assert "Legacy compatibility test." in result["text"]
    finally:
        import gc
        gc.collect()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_extract_corrupted_pdf(pdf_loader: PDFLoader):
    """Verify that a corrupted PDF raises a PDFCorruptedError."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        # Write random non-pdf bytes
        tmp.write(b"Totally corrupted pdf stream data.")
        tmp_path = tmp.name

    try:
        with pytest.raises(PDFCorruptedError) as exc_info:
            pdf_loader.extract(document_id="some-id", file_path=tmp_path)
        assert "corrupted or not a valid" in str(exc_info.value)
    finally:
        import gc
        gc.collect()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_extract_empty_pdf(pdf_loader: PDFLoader):
    """Verify that an empty (0 bytes) PDF file raises a PDFOpenError."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        # 0 bytes file
        tmp_path = tmp.name

    try:
        with pytest.raises(PDFOpenError) as exc_info:
            pdf_loader.extract(document_id="some-id", file_path=tmp_path)
        assert "Cannot open empty file" in str(exc_info.value)
    finally:
        import gc
        gc.collect()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_extract_no_readable_text(pdf_loader: PDFLoader):
    """Verify that a PDF containing pages but no extractable text raises NoReadableTextError."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        # Create a valid PDF but with empty pages only (e.g. no text content)
        doc = fitz.open()
        doc.new_page()
        doc.new_page()
        doc.save(tmp_path)
        doc.close()

        with pytest.raises(NoReadableTextError) as exc_info:
            pdf_loader.extract(document_id="some-id", file_path=tmp_path)
        assert "No readable text exists" in str(exc_info.value)
    finally:
        import gc
        gc.collect()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_extract_nonexistent_file(pdf_loader: PDFLoader):
    """Verify that a non-existent file path raises a PDFOpenError."""
    non_existent = Path("non_existent_document_file_path.pdf")
    with pytest.raises(PDFOpenError) as exc_info:
        pdf_loader.extract(document_id="some-id", file_path=non_existent)
    assert "File not found" in str(exc_info.value)
