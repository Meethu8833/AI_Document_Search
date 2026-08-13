"""Service responsible for validating and saving uploaded documents.

Validates that the file has a supported extension (one with a registered text
extractor) and respects the size limit, then streams it to disk, cleaning up
partial files on failure.

Format validation is deliberately extension-based rather than magic-byte based:
the registry spans binary formats (PDF, DOCX, XLSX) and plain-text ones (TXT,
CSV, source code) that have no signature at all. Whether the bytes really match
the extension is settled by the extractor at ingestion time, which fails with a
precise "not a valid X document" error.
"""

import logging
import uuid
from pathlib import Path
from fastapi import UploadFile

from app.services.document_extractors import SUPPORTED_EXTENSIONS, is_supported
from app.utils.exceptions import (
    DocumentUploadError,
    InvalidFileException,
    FileSizeLimitExceededException,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

# Constants
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB in bytes
CHUNK_SIZE = 1024 * 1024  # 1 MB chunk size
PDF_MAGIC_BYTES = b"%PDF"  # Retained for callers/tests that assert PDF signatures


class UploadService:
    """Service to handle document upload validations and file operations."""

    def __init__(self, upload_dir: Path | None = None):
        """Initialize UploadService with the directory to store uploaded files.
        
        Args:
            upload_dir: Optional custom path to store files. Defaults to app/uploads/.
        """
        if upload_dir is None:
            # Resolve directory to backend/app/uploads/ relative to this file
            self.upload_dir = Path(__file__).resolve().parent.parent / "uploads"
        else:
            self.upload_dir = upload_dir

        # Ensure upload directory exists
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    async def save_document(self, upload_file: UploadFile) -> dict:
        """Validate and save an uploaded document to disk.

        Args:
            upload_file: The FastAPI UploadFile object from the request.

        Returns:
            dict: Dict conforming to the schema of document upload metadata.

        Raises:
            InvalidFileException: If no file was provided or the filename is empty.
            UnsupportedFileTypeError: If the extension has no registered extractor.
            FileSizeLimitExceededException: If the file exceeds the 20 MB size limit.
        """
        original_filename = upload_file.filename
        
        logger.info("Upload started: original_filename=%s", original_filename)

        # 1. Validate: File existence & Filename validity
        if not upload_file:
            logger.error("Upload failed: No file payload provided")
            raise InvalidFileException("No file was uploaded.")

        if not original_filename:
            logger.error("Upload failed: Filename is empty or missing")
            raise InvalidFileException("Filename must be provided.")

        # 2. Validate: Extension must have a registered text extractor.
        #
        # Content-type is intentionally not validated. Browsers and OSes report
        # wildly inconsistent types for the same file (text/plain vs
        # application/octet-stream vs an empty string for .md alone), so
        # enforcing it would reject valid uploads while adding no real safety:
        # the extractor is what ultimately proves the bytes are readable.
        file_path_obj = Path(original_filename)
        extension = file_path_obj.suffix.lower()

        if not is_supported(original_filename):
            logger.error(
                "Upload failed: Unsupported file type for filename=%s, extension=%s",
                original_filename,
                extension or "(none)"
            )
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{extension or 'none'}'. "
                f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}."
            )

        # 3. Generate unique filename, preserving the original extension so the
        # ingestion step can select the right extractor from the stored path.
        document_id = str(uuid.uuid4())
        unique_filename = f"{document_id}{extension}"
        target_path = self.upload_dir / unique_filename

        # 4. Stream and write the file to disk in chunks to validate size
        total_size = 0
        try:
            with open(target_path, "wb") as buffer:
                while True:
                    chunk = await upload_file.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    
                    total_size += len(chunk)
                    if total_size > MAX_FILE_SIZE:
                        logger.error(
                            "Upload failed: File size exceeded 20MB limit for filename=%s, size=%d bytes",
                            original_filename,
                            total_size
                        )
                        raise FileSizeLimitExceededException(
                            f"File size exceeds the maximum allowed limit of 20 MB (size: {total_size} bytes)."
                        )
                    
                    buffer.write(chunk)
        except FileSizeLimitExceededException as err:
            # Explicitly catch and clean up before raising
            if target_path.exists():
                target_path.unlink()
            raise err
        except Exception as err:
            # Clean up the file on any generic error during stream processing
            if target_path.exists():
                target_path.unlink()
            logger.error("Upload failed: Unexpected write error for filename=%s, error=%s", original_filename, err)
            raise DocumentUploadError(f"Failed to write file to storage: {str(err)}")

        # 5. Complete the upload successfully
        logger.info(
            "Upload completed: original_filename=%s, saved_filename=%s, size=%d bytes",
            original_filename,
            unique_filename,
            total_size
        )

        return {
            "success": True,
            "document_id": document_id,
            "filename": unique_filename,
            "original_filename": original_filename,
            "size": total_size,
            "message": "Document uploaded successfully"
        }

    async def save_pdf(self, upload_file: UploadFile) -> dict:
        """Deprecated alias for :meth:`save_document`.

        Kept so existing callers and tests written against the PDF-only API keep
        working; uploads are no longer restricted to PDF.
        """
        return await self.save_document(upload_file)
