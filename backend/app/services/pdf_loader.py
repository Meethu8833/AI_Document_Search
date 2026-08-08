"""Service responsible for loading PDF files and extracting plain text page-by-page.

Provides structured results containing both page-wise text and full concatenated text,
enriched with metadata such as page counts and character counts to facilitate downstream
RAG pipeline steps (chunking, token estimation, and database storage).
"""

import logging
from pathlib import Path
from typing import TypedDict, List, Union
import fitz  # PyMuPDF

from app.utils.exceptions import (
    PDFLoaderError,
    PDFCorruptedError,
    PDFOpenError,
    NoReadableTextError,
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
    """Structure representing the final extraction result of a PDF document.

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
    """Service responsible for loading PDF files and extracting plain text page-by-page.

    Designed to be independent of later steps (like chunking and embedding) to maintain
    Clean Architecture boundaries.
    """

    def extract(self, document_id: str, file_path: Union[str, Path]) -> PDFExtractionResult:
        """Extracts plain text page-by-page from the given PDF file.

        Enriches the results with document and page-level character and page counts.

        Args:
            document_id: The unique identifier (UUID) generated for the document.
            file_path: Path to the PDF file on disk.

        Returns:
            PDFExtractionResult: A dictionary containing the document_id, total page count,
                                 non-empty page count, total character count,
                                 page-wise extracted text (with character counts),
                                 and the full concatenated document text.

        Raises:
            PDFOpenError: If the file does not exist, cannot be read, or is empty.
            PDFCorruptedError: If PyMuPDF fails to parse/open the PDF.
            NoReadableTextError: If no readable text is found on any page.
            PDFLoaderError: If any other unexpected error occurs during extraction.
        """
        path = Path(file_path)
        logger.info("Starting PDF extraction\nDocument ID: %s", document_id)

        # 1. Validate file existence
        if not path.exists():
            error_msg = f"PDF file not found: {path}"
            logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFOpenError(error_msg)

        # 2. Validate file size (check if empty 0 bytes)
        try:
            if path.stat().st_size == 0:
                error_msg = f"Cannot open empty PDF file: {path}."
                logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
                raise PDFOpenError(error_msg)
        except OSError as e:
            error_msg = f"Failed to get file stats for: {path}. Error: {str(e)}"
            logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFOpenError(error_msg)

        # 3. Read file bytes using standard library (ensures release of file handle immediately)
        try:
            with open(path, "rb") as f:
                file_bytes = f.read()
        except Exception as e:
            error_msg = f"Failed to read PDF file from disk: {path}. Error: {str(e)}"
            logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFOpenError(error_msg)

        # 4. Open in-memory byte stream with PyMuPDF
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except fitz.FileDataError as e:
            error_msg = f"PDF file is corrupted or invalid format: {path}. Error: {str(e)}"
            logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFCorruptedError(error_msg)
        except Exception as e:
            error_msg = f"Failed to open PDF stream: {path}. Error: {str(e)}"
            logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFLoaderError(error_msg)

        pages_extracted: List[PageTextDict] = []
        full_text_parts: List[str] = []
        total_pages = len(doc)

        try:
            # Iterate through the pages preserving order
            for page_num in range(total_pages):
                page = doc[page_num]
                # Extract plain text
                page_text = page.get_text()
                
                # Skip empty pages (defined as empty string or containing only whitespace)
                stripped_text = page_text.strip()
                if not stripped_text:
                    continue

                page_char_count = len(stripped_text)

                # Record page-wise text (1-based index) and metadata
                page_data: PageTextDict = {
                    "page": page_num + 1,
                    "text": page_text,
                    "character_count": page_char_count
                }
                pages_extracted.append(page_data)
                full_text_parts.append(page_text)
                
            doc.close()
        except Exception as e:
            # Ensure document is closed even if iteration/extraction fails
            doc.close()
            error_msg = f"Failed to read and extract text from PDF: {path}. Error: {str(e)}"
            logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
            raise PDFLoaderError(error_msg)

        # Check if any readable text exists
        if not pages_extracted:
            error_msg = f"No readable text exists in the PDF: {path}"
            logger.error("PDF extraction failed for Document ID %s: %s", document_id, error_msg)
            raise NoReadableTextError(error_msg)

        # Join the full document text
        # Using double newlines to clearly demarcate pages in the joined text
        full_text = "\n\n".join(full_text_parts)
        
        non_empty_pages = len(pages_extracted)
        total_characters = sum(page["character_count"] for page in pages_extracted)

        # Log extraction details including summary statistics
        logger.info(
            "PDF extraction completed successfully\nDocument ID: %s\nPages: %d\nNon-empty pages: %d\nCharacters: %s",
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

