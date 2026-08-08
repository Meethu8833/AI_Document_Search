"""API Endpoints for Document management and uploads.

Following Clean Architecture, this router handles the HTTP entry point, request parameter definition,
and routes to the UploadService. It contains no core business logic.
"""

import logging

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.schemas.document import DocumentCatalogEntry, IngestionResult
from app.services.document_catalog_service import DocumentCatalogService
from app.services.upload_service import UploadService
from app.rag.ingestion_service import IngestionService
from app.api.dependencies import (
    get_document_catalog_service,
    get_ingestion_service,
    get_upload_service,
)
from app.utils.exceptions import DocumentCatalogError

logger = logging.getLogger(__name__)

# Configure router under documents namespace
router = APIRouter(
    prefix="/documents",
    tags=["documents"]
)


@router.get(
    "",
    response_model=list[DocumentCatalogEntry],
    status_code=status.HTTP_200_OK,
    summary="List Ingested Documents",
    description=(
        "Returns the metadata of every successfully ingested document, newest first. "
        "Entries are read from the on-disk catalog written at ingestion time; unreadable "
        "entries are skipped rather than failing the listing. An empty catalog yields an "
        "empty array."
    )
)
async def list_documents(
    catalog_service: DocumentCatalogService = Depends(get_document_catalog_service)
) -> list[DocumentCatalogEntry]:
    """Endpoint returning all catalogued documents, ordered newest first."""
    # list_all() already sorts by created_at descending and skips corrupt entries,
    # so no failure can escape here and no handler is needed.
    documents = catalog_service.list_all()

    logger.info("API Documents list requested | count=%d", len(documents))
    return documents


@router.post(
    "/upload",
    response_model=IngestionResult,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF Document",
    description="Accepts and validates a single PDF document, stores it, and ingests it into the vector database."
)
async def upload_document(
    file: UploadFile = File(..., description="The PDF file to upload (maximum 20MB)"),
    upload_service: UploadService = Depends(get_upload_service),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    catalog_service: DocumentCatalogService = Depends(get_document_catalog_service)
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

    # 4. Record the result so the document survives a restart.
    #
    # Best-effort by design: the vectors are already committed and the document
    # is searchable, so a metadata write failure must not be reported as a failed
    # upload. Doing so would misstate what happened and invite a duplicate
    # upload. It is logged and the successful result is returned unchanged.
    try:
        catalog_service.save(ingestion_result)
    except DocumentCatalogError as exc:
        logger.error(
            "catalog_persistence_skipped | document_id=%s | reason=%s | "
            "note=ingestion succeeded and the document remains searchable",
            ingestion_result.document_id,
            exc.message
        )

    return ingestion_result
