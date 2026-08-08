"""Service responsible for validating and saving uploaded PDF documents.

Handles PDF validations (format, extension, size, and magic bytes) and 
ensures clean-up of temporary files on failure. Provides hooks for future RAG pipeline steps.
"""

import logging
import uuid
from pathlib import Path
from fastapi import UploadFile

from app.utils.exceptions import (
    DocumentUploadError,
    InvalidFileException,
    FileSizeLimitExceededException,
)

logger = logging.getLogger(__name__)

# Constants
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB in bytes
CHUNK_SIZE = 1024 * 1024  # 1 MB chunk size
PDF_MAGIC_BYTES = b"%PDF"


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

    async def save_pdf(self, upload_file: UploadFile) -> dict:
        """Validate and save an uploaded PDF file to disk.

        Args:
            upload_file: The FastAPI UploadFile object from the request.

        Returns:
            dict: Dict conforming to the schema of document upload metadata.

        Raises:
            InvalidFileException: If filename is missing, extension is not pdf,
                                  mime type is invalid, or magic bytes are incorrect.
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

        # 2. Validate: File extension (must be .pdf)
        file_path_obj = Path(original_filename)
        if file_path_obj.suffix.lower() != ".pdf":
            logger.error(
                "Upload failed: Invalid extension for filename=%s, extension=%s",
                original_filename,
                file_path_obj.suffix
            )
            raise InvalidFileException("Invalid file extension. Only PDF files (.pdf) are allowed.")

        # 3. Validate: Content Type (must be application/pdf)
        if upload_file.content_type != "application/pdf":
            logger.error(
                "Upload failed: Invalid content-type for filename=%s, content_type=%s",
                original_filename,
                upload_file.content_type
            )
            raise InvalidFileException("Invalid content type. Only 'application/pdf' is allowed.")

        # 4. Validate: Magic bytes (must start with %PDF)
        # Read the first 4 bytes of the file stream to verify PDF signature
        try:
            header_bytes = await upload_file.read(len(PDF_MAGIC_BYTES))
            # Reset stream position after reading signature
            await upload_file.seek(0)
        except Exception as err:
            logger.error("Upload failed: Unable to read file header for filename=%s, error=%s", original_filename, err)
            raise InvalidFileException("Unable to read file headers.")

        if header_bytes != PDF_MAGIC_BYTES:
            logger.error(
                "Upload failed: Magic bytes mismatch for filename=%s, got=%s",
                original_filename,
                header_bytes
            )
            raise InvalidFileException("Invalid file format. The file is not a valid PDF document.")

        # 5. Generate unique filename (UUID.pdf)
        document_id = str(uuid.uuid4())
        unique_filename = f"{document_id}.pdf"
        target_path = self.upload_dir / unique_filename

        # 6. Stream and write the file to disk in chunks to validate size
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

        # 7. Complete the upload successfully
        logger.info(
            "Upload completed: original_filename=%s, saved_filename=%s, size=%d bytes",
            original_filename,
            unique_filename,
            total_size
        )

        # =====================================================================
        # FUTURE RAG PIPELINE INTEGRATION HOOKS:
        #
        # 1. TEXT EXTRACTION:
        #    - Trigger a worker (e.g., Celery task) or call a service using `PyMuPDF` (fitz)
        #      to extract text content page-by-page from the saved file:
        #      `text = extract_text_from_pdf(target_path)`
        #
        # 2. CHUNKING:
        #    - Feed the extracted text to a LangChain text splitter:
        #      `text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`
        #      `chunks = text_splitter.split_text(text)`
        #
        # 3. EMBEDDING GENERATION:
        #    - Load the local Sentence Transformers embedding model:
        #      `embeddings_model = SentenceTransformer("BAAI/bge-small-en-v1.5")`
        #      `vectors = embeddings_model.embed_documents(chunks)`
        #
        # 4. VECTOR DATABASE INGESTION:
        #    - Initialize or fetch a Pinecone index and upsert the generated vectors:
        #      `vector_store = Pinecone.from_documents(chunks, embeddings_model, index_name="rag-chatbot")`
        #
        # =====================================================================

        return {
            "success": True,
            "document_id": document_id,
            "filename": unique_filename,
            "original_filename": original_filename,
            "size": total_size,
            "message": "PDF uploaded successfully"
        }
