"""API Endpoints for Document management and uploads.

Following Clean Architecture, this router handles the HTTP entry point, request parameter definition,
and routes to the UploadService. It contains no core business logic.
"""

import logging

from fastapi import APIRouter, Depends, File, Response, UploadFile, status

from app.schemas.document import DocumentCatalogEntry, IngestionResult
from app.services.document_extractors import SUPPORTED_EXTENSIONS
from app.services.document_catalog_service import DocumentCatalogService
from app.services.upload_service import UploadService
from app.rag.ingestion_service import IngestionService
from app.rag.suggestion_service import DocumentSuggestions, SuggestionService
from app.api.dependencies import (
    Caller,
    get_caller,
    get_document_catalog_service,
    get_guest_service,
    get_ingestion_service,
    get_suggestion_service,
    get_upload_service,
)
from app.services.document_authorization import assert_can_access, visible_documents
from app.services.guest_service import (
    GUEST_ALLOWED_EXTENSIONS,
    GUEST_UPLOAD_LIMIT,
    GuestService,
)
from app.utils.exceptions import DocumentCatalogError

# Mirrors the chat route: the guest's remaining allowance rides in headers so
# the response body stays the same shape for both tiers.
GUEST_UPLOADS_REMAINING_HEADER = "X-Guest-Uploads-Remaining"
GUEST_UPLOADS_LIMIT_HEADER = "X-Guest-Uploads-Limit"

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
        "empty array.\n\n"
        "Callers see only the documents they uploaded themselves — a signed-in user "
        "their own, a guest their own session's — never the whole catalog."
    ),
    responses={
        401: {"description": "An access token was supplied but is not valid"},
        403: {"description": "No valid guest session and no access token"},
    }
)
async def list_documents(
    caller: Caller = Depends(get_caller),
    catalog_service: DocumentCatalogService = Depends(get_document_catalog_service)
) -> list[DocumentCatalogEntry]:
    """Endpoint returning catalogued documents, ordered newest first."""
    # Every caller sees only what they uploaded. The catalog is a single shared
    # directory, so without this filter any caller would be handed the filenames
    # of every document anyone has ever ingested. The rule is the same for both
    # tiers — a signed-in account is no more entitled to another account's
    # documents than an anonymous visitor is.
    #
    # visible_documents() preserves list_all()'s newest-first order and its
    # skipping of corrupt entries, so no failure can escape here.
    documents = visible_documents(caller, catalog_service)

    logger.info(
        "API Documents list requested | tier=%s | count=%d",
        "guest" if caller.is_guest else "user",
        len(documents)
    )
    return documents


@router.get(
    "/{document_id}/suggestions",
    response_model=DocumentSuggestions,
    status_code=status.HTTP_200_OK,
    summary="Suggest Opening Questions for a Document",
    description=(
        "Returns a small set of questions the document can actually answer, derived "
        "from its own indexed content. Intended for the chat welcome screen, so the "
        "prompts offered to the user match the document in front of them. Results are "
        "cached per document. A document whose text could not be sampled yields an "
        "empty list with `generated: false` rather than invented questions.\n\n"
        "A document uploaded by someone else is reported as `404`, exactly like one "
        "that does not exist."
    ),
    responses={
        401: {"description": "An access token was supplied but is not valid"},
        403: {"description": "No valid guest session and no access token"},
        404: {"description": "No such document, or it belongs to another caller"},
    }
)
async def suggest_document_questions(
    document_id: str,
    caller: Caller = Depends(get_caller),
    catalog_service: DocumentCatalogService = Depends(get_document_catalog_service),
    suggestion_service: SuggestionService = Depends(get_suggestion_service)
) -> DocumentSuggestions:
    """Endpoint returning content-derived opening questions for one document."""
    # Confirms in one step that the document exists and that this caller owns
    # it, before spending an embedding query and an LLM call on it. A document
    # belonging to someone else is reported as "not found", exactly like one
    # that was never uploaded: saying otherwise would confirm which ids are
    # real. The existing DocumentCatalogError handlers map that to 404.
    assert_can_access(caller, document_id, catalog_service)

    result = await suggestion_service.suggest(document_id)

    logger.info(
        "API Document suggestions requested | document_id=%s | count=%d | generated=%s",
        document_id,
        len(result.suggestions),
        result.generated
    )
    return result


@router.post(
    "/upload",
    response_model=IngestionResult,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a Document",
    description=(
        "Accepts a single document of any supported type, stores it, and ingests it "
        "into the vector database. The file type is determined by its extension; types "
        "without a text extractor are rejected with 415. Supported extensions: "
        + ", ".join(SUPPORTED_EXTENSIONS)
        + ".\n\n"
        "Signed-in users may upload any of those. Guests must supply the `X-Guest-Id` "
        f"header, may upload {GUEST_UPLOAD_LIMIT} document, and are limited to plain "
        "text (" + ", ".join(sorted(GUEST_ALLOWED_EXTENSIONS)) + "); anything else is "
        "refused with 403 and a prompt to create an account."
    ),
    responses={
        401: {"description": "An access token was supplied but is not valid"},
        403: {"description": "The guest tier does not allow this file type, or its upload allowance is spent"},
    }
)
async def upload_document(
    response: Response,
    file: UploadFile = File(..., description="The document to upload (maximum 20MB)"),
    caller: Caller = Depends(get_caller),
    upload_service: UploadService = Depends(get_upload_service),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    catalog_service: DocumentCatalogService = Depends(get_document_catalog_service),
    guest_service: GuestService = Depends(get_guest_service)
) -> IngestionResult:
    """Endpoint to receive, validate, store, and ingest a document."""
    # Checked before the file is read, so a guest uploading a 20MB PDF is
    # refused on the filename alone rather than after streaming it to disk.
    if caller.is_guest:
        guest_service.check_can_upload(caller.guest, file.filename or "")

    # 1. Save the uploaded file to disk
    upload_result = await upload_service.save_document(file)

    # 2. Get physical stored file path
    saved_file_path = str(upload_service.upload_dir / upload_result["filename"])

    # 3. Trigger complete ingestion pipeline
    ingestion_result = await ingestion_service.ingest(
        file_path=saved_file_path,
        document_id=upload_result["document_id"],
        source=upload_result["original_filename"],
        owner_id=caller.owner_key,
    )

    # 4. Record the result so the document survives a restart.
    #
    # Best-effort by design: the vectors are already committed and the document
    # is searchable, so a metadata write failure must not be reported as a failed
    # upload. Doing so would misstate what happened and invite a duplicate
    # upload. It is logged and the successful result is returned unchanged.
    try:
        catalog_service.save(ingestion_result, owner_id=caller.owner_key)
    except DocumentCatalogError as exc:
        logger.error(
            "catalog_persistence_skipped | document_id=%s | reason=%s | "
            "note=ingestion succeeded and the document remains searchable",
            ingestion_result.document_id,
            exc.message
        )

    # 5. Spend the guest's upload allowance, now that the document is genuinely
    # searchable. Recording the id here is also what lets the listing and the
    # suggestion routes show this document to its uploader and to nobody else.
    if caller.is_guest:
        session = guest_service.consume_upload(caller.guest, ingestion_result.document_id)
        response.headers[GUEST_UPLOADS_REMAINING_HEADER] = str(session.uploads_remaining)
        response.headers[GUEST_UPLOADS_LIMIT_HEADER] = str(GUEST_UPLOAD_LIMIT)

    return ingestion_result
