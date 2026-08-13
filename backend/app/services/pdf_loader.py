"""Service responsible for loading documents and extracting plain text page-by-page.

Extraction itself is delegated to the per-format registry in
``document_extractors``; this module owns the concerns that are the same for
every format: validating the file exists and is non-empty, assembling the
page-wise result, computing the summary metadata downstream steps rely on, and
translating failures into the PDFLoaderError hierarchy.

The class remains named PDFLoader so existing wiring and tests keep working; it
is no longer PDF-specific.
"""

import logging
from pathlib import Path
from typing import TypedDict, List, Union

from app.services.document_extractors import get_extractor
from app.utils.exceptions import (
    PDFLoaderError,
    PDFCorruptedError,
    PDFOpenError,
    NoReadableTextError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)


class PageTextDict(TypedDict):
    """Structure representing extracted text from a single PDF page.

    Includes page-level metadata valuable for chunking, tracking text density,
    and granular token estimation.
    """
    page: int
    text: str
    character_count: int  # Added to assess chunk sizing and token layout per page


class PDFExtractionResult(TypedDict):
    """Structure representing the final extraction result of a document.

    Enriched with document-level metadata (total pages, non-empty pages, characters)
    crucial for configuring text splitters, estimating tokens, and calculating
    API ingestion costs.
    """
    document_id: str
    page_count: int
    non_empty_page_count: int  # Added to track pages with actual content vs. empty pages
    character_count: int       # Added for pricing estimation and token count forecasting
    pages: List[PageTextDict]
    text: str


class PDFLoader:
    """Service responsible for loading documents and extracting plain text page-by-page.

    Designed to be independent of later steps (like chunking and embedding) to maintain
    Clean Architecture boundaries.
    """

    def extract(self, document_id: str, file_path: Union[str, Path]) -> PDFExtractionResult:
        """Extracts plain text page-by-page from the given document.

        The extractor is selected from the registry by file extension, so PDFs,
        Office documents, and plain-text formats all return the same structure.

        Enriches the results with document and page-level character and page counts.

        Args:
            document_id: The unique identifier (UUID) generated for the document.
            file_path: Path to the document on disk.

        Returns:
            PDFExtractionResult: A dictionary containing the document_id, total page count,
                                 non-empty page count, total character count,
                                 page-wise extracted text (with character counts),
                                 and the full concatenated document text.

        Raises:
            PDFOpenError: If the file does not exist, cannot be read, or is empty.
            PDFCorruptedError: If the file is not a valid document of its format.
            NoReadableTextError: If no readable text is found anywhere in the document.
            UnsupportedFileTypeError: If no extractor is registered for the extension.
            PDFLoaderError: If any other unexpected error occurs during extraction.
        """
        path = Path(file_path)
        logger.info("Starting document extraction\nDocument ID: %s", document_id)

        # 1. Validate file existence
        if not path.exists():
            error_msg = f"File not found: {path}"
            logger.error("Extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFOpenError(error_msg)

        # 2. Validate file size (check if empty 0 bytes)
        try:
            if path.stat().st_size == 0:
                error_msg = f"Cannot open empty file: {path}."
                logger.error("Extraction failed for Document ID %s: %s", document_id, error_msg)
                raise PDFOpenError(error_msg)
        except OSError as e:
            error_msg = f"Failed to get file stats for: {path}. Error: {str(e)}"
            logger.error("Extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFOpenError(error_msg)

        # 3. Select the extractor registered for this file's extension.
        # Raises UnsupportedFileTypeError, which callers map to HTTP 415.
        extractor = get_extractor(path.name)

        # 4. Run the format-specific extraction. Extractors raise within the
        # PDFLoaderError hierarchy, so those propagate unchanged; anything else
        # is wrapped so no raw library exception escapes this boundary.
        try:
            extraction = extractor(path)
        except (PDFLoaderError, UnsupportedFileTypeError):
            raise
        except Exception as e:
            error_msg = f"Failed to extract text from: {path}. Error: {str(e)}"
            logger.error("Extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFLoaderError(error_msg)

        pages_extracted: List[PageTextDict] = extraction.pages
        full_text_parts = [page["text"] for page in pages_extracted]

        # The extractor reports the true unit count, including blank pages it
        # omitted from the page list, so page_count matches the real document.
        total_pages = extraction.total_units

        # Check if any readable text exists
        if not pages_extracted:
            error_msg = f"No readable text exists in the document: {path}"
            logger.error("Extraction failed for Document ID %s: %s", document_id, error_msg)
            raise NoReadableTextError(error_msg)

        # Join the full document text
        # Using double newlines to clearly demarcate pages in the joined text
        full_text = "\n\n".join(full_text_parts)
        
        non_empty_pages = len(pages_extracted)
        total_characters = sum(page["character_count"] for page in pages_extracted)

        # Log extraction details including summary statistics
        logger.info(
            "Document extraction completed successfully\nDocument ID: %s\nPages: %d\nNon-empty pages: %d\nCharacters: %s",
            document_id,
            total_pages,
            non_empty_pages,
            f"{total_characters:,}"
        )

        return {
            "document_id": document_id,
            "page_count": total_pages,
            "non_empty_page_count": non_empty_pages,
            "character_count": total_characters,
            "pages": pages_extracted,
            "text": full_text
        }

    def extract_text(self, file_path: Union[str, Path]) -> PDFExtractionResult:
        """Legacy extract_text method for backward compatibility."""
        return self.extract(document_id="legacy-id", file_path=file_path)

