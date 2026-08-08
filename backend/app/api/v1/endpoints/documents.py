"""API Endpoints for Document management and uploads.

Following Clean Architecture, this router handles the HTTP entry point, request parameter definition,
and routes to the UploadService. It contains no core business logic.
"""

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.schemas.document import IngestionResult
from app.services.upload_service import UploadService
from app.rag.ingestion_service import IngestionService
from app.api.dependencies import get_ingestion_service

# Configure router under documents namespace
router = APIRouter(
    prefix="/documents",
    tags=["documents"]
)


@router.post(
    "/upload",
    response_model=IngestionResult,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF Document",
    description="Accepts and validates a single PDF document, stores it, and ingests it into the vector database."
)
async def upload_document(
    file: UploadFile = File(..., description="The PDF file to upload (maximum 20MB)"),
    upload_service: UploadService = Depends(),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
) -> IngestionResult:
    """Endpoint to receive, validate, store, and ingest a PDF document."""
    # 1. Save uploaded PDF file to disk
    upload_result = await upload_service.save_pdf(file)
    
    # 2. Get physical stored file path
    saved_file_path = str(upload_service.upload_dir / upload_result["filename"])
    
    # 3. Trigger complete ingestion pipeline
    ingestion_result = await ingestion_service.ingest(
        file_path=saved_file_path,
        document_id=upload_result["document_id"],
        source=upload_result["original_filename"]
    )
    
    return ingestion_result
