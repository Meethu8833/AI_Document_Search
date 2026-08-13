"""Tests for document catalog persistence.

Covers the DocumentCatalogService in isolation (write/read/corruption handling)
and its integration into the upload endpoint, including the requirement that a
catalog failure never turns a successful ingestion into a failed upload and
never triggers the vector-store rollback path.

Every test writes to a pytest ``tmp_path``; none touches backend/app/uploads/.
"""

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from tests.conftest import SUITE_OWNER_KEY
from app.main import app
from app.api.dependencies import (
    get_document_catalog_service,
    get_ingestion_service,
    get_upload_service,
)
from app.rag.embedding_service import (
    EmbeddingChunkMetadata,
    EmbeddingResult,
    SingleEmbedding,
)
from app.rag.ingestion_service import IngestionService
from app.schemas.document import DocumentCatalogEntry, IngestionResult
from app.services.document_catalog_service import (
    CATALOG_SUFFIX,
    DocumentCatalogService,
)
from app.services.upload_service import UploadService
from app.utils.exceptions import (
    DocumentCatalogCorruptError,
    DocumentCatalogError,
    DocumentCatalogNotFoundError,
    DocumentCatalogWriteError,
    VectorStoreIngestionError,
    VectorStoreUpsertError,
)

client = TestClient(app)

# A minimal but structurally valid PDF the UploadService will accept.
VALID_PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


def make_ingestion_result(document_id: str = "doc-1", filename: str = "handbook.pdf") -> IngestionResult:
    """Build a representative successful ingestion result."""
    return IngestionResult(
        success=True,
        document_id=document_id,
        filename=filename,
        status="completed",
        page_count=25,
        non_empty_page_count=24,
        character_count=48231,
        chunk_count=61,
        embedding_count=61,
        vector_count=61,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        duration_ms=4280.5,
    )


@pytest.fixture
def catalog(tmp_path) -> DocumentCatalogService:
    """A catalog service bound to a temporary directory."""
    return DocumentCatalogService(catalog_dir=tmp_path / "catalog")


# =====================================================================
# 1. WRITING CATALOG ENTRIES
# =====================================================================

def test_save_creates_exactly_one_sidecar_named_after_the_document(catalog):
    """A successful save writes one {document_id}.json and nothing else."""
    result = make_ingestion_result(document_id="abc-123")

    path = catalog.save(result)

    written = list(catalog.catalog_dir.iterdir())
    assert len(written) == 1
    assert written[0].name == "abc-123.json"
    assert path == written[0]


def test_saved_catalog_preserves_every_ingestion_value(catalog):
    """The persisted record reproduces the ingestion result exactly."""
    result = make_ingestion_result(document_id="preserve-me", filename="policy.pdf")

    catalog.save(result)

    stored = json.loads((catalog.catalog_dir / "preserve-me.json").read_text(encoding="utf-8"))
    for field, expected in result.model_dump().items():
        assert stored[field] == expected, f"{field} was not preserved"


def test_saved_catalog_created_at_is_valid_utc_iso8601(catalog):
    """created_at is present, parseable, timezone-aware and in UTC."""
    before = datetime.now(timezone.utc)
    catalog.save(make_ingestion_result(document_id="stamped"))
    after = datetime.now(timezone.utc)

    stored = json.loads((catalog.catalog_dir / "stamped.json").read_text(encoding="utf-8"))
    assert "created_at" in stored

    # Pydantic serialises UTC as a trailing "Z", which is valid ISO 8601 and is
    # what JSON consumers expect; Python 3.10's parser only accepts the offset
    # spelling, so normalise before comparing.
    created_at = datetime.fromisoformat(stored["created_at"].replace("Z", "+00:00"))
    assert created_at.tzinfo is not None
    assert created_at.utcoffset() == timezone.utc.utcoffset(None)
    assert before <= created_at <= after


def test_multiple_documents_produce_independent_sidecars(catalog):
    """Each document gets its own file; saving one never disturbs another."""
    first = make_ingestion_result(document_id="doc-a", filename="a.pdf")
    second = make_ingestion_result(document_id="doc-b", filename="b.pdf")

    catalog.save(first)
    catalog.save(second)

    names = sorted(p.name for p in catalog.catalog_dir.iterdir())
    assert names == ["doc-a.json", "doc-b.json"]
    assert catalog.read("doc-a").filename == "a.pdf"
    assert catalog.read("doc-b").filename == "b.pdf"


def test_save_is_atomic_and_leaves_no_temporary_files(catalog):
    """Only the final entry remains once the write completes."""
    catalog.save(make_ingestion_result(document_id="atomic"))

    leftovers = [p.name for p in catalog.catalog_dir.iterdir() if p.suffix != CATALOG_SUFFIX]
    assert leftovers == []


def test_resaving_the_same_document_id_replaces_the_entry(catalog):
    """Re-ingesting a document updates its entry rather than duplicating it."""
    catalog.save(make_ingestion_result(document_id="same-id", filename="v1.pdf"))
    catalog.save(make_ingestion_result(document_id="same-id", filename="v2.pdf"))

    assert len(list(catalog.catalog_dir.iterdir())) == 1
    assert catalog.read("same-id").filename == "v2.pdf"


def test_save_raises_write_error_when_the_directory_is_unusable(catalog, monkeypatch):
    """A filesystem failure surfaces as a controlled domain error."""
    def explode(*args, **kwargs):
        raise OSError("disk is full")

    monkeypatch.setattr("app.services.document_catalog_service.tempfile.mkstemp", explode)

    with pytest.raises(DocumentCatalogWriteError) as exc_info:
        catalog.save(make_ingestion_result(document_id="doomed"))

    assert "doomed" in exc_info.value.message
    assert list(catalog.catalog_dir.iterdir()) == []


def test_document_ids_cannot_escape_the_catalog_directory(catalog):
    """Path separators and traversal segments are rejected, not resolved."""
    for unsafe in ["../escape", "nested/id", "..", ""]:
        with pytest.raises(DocumentCatalogError):
            catalog.path_for(unsafe)


# =====================================================================
# 2. READING CATALOG ENTRIES
# =====================================================================

def test_saved_entry_can_be_read_back(catalog):
    """A written entry round-trips into a typed catalog record."""
    result = make_ingestion_result(document_id="round-trip", filename="guide.pdf")
    catalog.save(result)

    entry = catalog.read("round-trip")

    assert isinstance(entry, DocumentCatalogEntry)
    assert entry.document_id == "round-trip"
    assert entry.filename == "guide.pdf"
    assert entry.chunk_count == result.chunk_count
    assert entry.embedding_model == result.embedding_model
    assert entry.created_at.tzinfo is not None


def test_reading_an_unknown_document_raises_not_found(catalog):
    """A missing entry is distinguishable from a corrupt one."""
    with pytest.raises(DocumentCatalogNotFoundError):
        catalog.read("never-ingested")


def test_reading_malformed_json_raises_corrupt_error(catalog):
    """Corrupt metadata is surfaced, never treated as a valid document."""
    catalog.catalog_dir.joinpath("broken.json").write_text("{not valid json", encoding="utf-8")

    with pytest.raises(DocumentCatalogCorruptError):
        catalog.read("broken")


def test_reading_schema_violating_json_raises_corrupt_error(catalog):
    """Valid JSON that is not a document record is also rejected."""
    catalog.catalog_dir.joinpath("partial.json").write_text(
        json.dumps({"document_id": "partial"}), encoding="utf-8"
    )

    with pytest.raises(DocumentCatalogCorruptError):
        catalog.read("partial")


def test_list_all_returns_every_valid_entry(catalog):
    """Listing surfaces all readable documents."""
    catalog.save(make_ingestion_result(document_id="doc-a", filename="a.pdf"))
    catalog.save(make_ingestion_result(document_id="doc-b", filename="b.pdf"))
    catalog.save(make_ingestion_result(document_id="doc-c", filename="c.pdf"))

    entries = catalog.list_all()

    assert sorted(entry.document_id for entry in entries) == ["doc-a", "doc-b", "doc-c"]


def test_list_all_skips_corrupt_entries_without_failing(catalog, caplog):
    """One damaged file must not hide the documents that are still readable."""
    catalog.save(make_ingestion_result(document_id="healthy", filename="ok.pdf"))
    catalog.catalog_dir.joinpath("damaged.json").write_text("<<<not json>>>", encoding="utf-8")

    with caplog.at_level("WARNING"):
        entries = catalog.list_all()

    assert [entry.document_id for entry in entries] == ["healthy"]
    assert any("catalog_entry_skipped" in record.message for record in caplog.records)


def test_list_all_is_empty_when_nothing_is_catalogued(catalog):
    """An empty catalog lists nothing rather than erroring."""
    assert catalog.list_all() == []


# =====================================================================
# 3. UPLOAD ENDPOINT INTEGRATION
# =====================================================================

@pytest.fixture
def shared_document_dir(tmp_path):
    """Points both the PDF store and the catalog at one temporary directory.

    Mirrors production, where the sidecar sits beside the PDF it describes.
    """
    document_dir = tmp_path / "documents"
    app.dependency_overrides[get_upload_service] = lambda: UploadService(upload_dir=document_dir)
    app.dependency_overrides[get_document_catalog_service] = (
        lambda: DocumentCatalogService(catalog_dir=document_dir)
    )
    yield document_dir
    app.dependency_overrides.pop(get_upload_service, None)
    app.dependency_overrides.pop(get_document_catalog_service, None)


@pytest.fixture
def stub_ingestion_service():
    """Overrides the ingestion pipeline with a stub returning a fixed result."""
    service = AsyncMock()
    app.dependency_overrides[get_ingestion_service] = lambda: service
    yield service
    app.dependency_overrides.pop(get_ingestion_service, None)


def upload_pdf(filename: str = "handbook.pdf"):
    """POST a valid PDF to the upload endpoint."""
    return client.post(
        "/api/v1/documents/upload",
        files={"file": (filename, io.BytesIO(VALID_PDF_BYTES), "application/pdf")},
    )


def test_successful_upload_writes_a_sidecar_beside_the_pdf(shared_document_dir, stub_ingestion_service):
    """The stored PDF and its catalog entry share one document_id."""
    async def ingest(file_path, document_id, source, owner_id=None):
        return make_ingestion_result(document_id=document_id, filename=source)

    stub_ingestion_service.ingest.side_effect = ingest

    response = upload_pdf("handbook.pdf")
    assert response.status_code == 201

    document_id = response.json()["document_id"]
    pdf_path = shared_document_dir / f"{document_id}.pdf"
    catalog_path = shared_document_dir / f"{document_id}.json"

    assert pdf_path.is_file()
    assert catalog_path.is_file()
    assert pdf_path.stem == catalog_path.stem

    entry = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert entry["document_id"] == document_id
    assert entry["filename"] == "handbook.pdf"


def test_upload_response_body_is_unchanged_by_catalog_persistence(shared_document_dir, stub_ingestion_service):
    """Persistence adds nothing to the HTTP contract — created_at stays internal."""
    async def ingest(file_path, document_id, source, owner_id=None):
        return make_ingestion_result(document_id=document_id, filename=source)

    stub_ingestion_service.ingest.side_effect = ingest

    response = upload_pdf()
    body = response.json()

    assert response.status_code == 201
    assert set(body.keys()) == set(IngestionResult.model_fields.keys())
    assert "created_at" not in body


def test_two_uploads_produce_two_independent_sidecars(shared_document_dir, stub_ingestion_service):
    """Each upload is catalogued separately."""
    async def ingest(file_path, document_id, source, owner_id=None):
        return make_ingestion_result(document_id=document_id, filename=source)

    stub_ingestion_service.ingest.side_effect = ingest

    first = upload_pdf("first.pdf").json()["document_id"]
    second = upload_pdf("second.pdf").json()["document_id"]

    assert first != second
    catalogued = sorted(p.name for p in shared_document_dir.glob(f"*{CATALOG_SUFFIX}"))
    assert catalogued == sorted([f"{first}.json", f"{second}.json"])


def test_catalog_write_failure_still_returns_the_successful_upload(shared_document_dir, stub_ingestion_service, caplog):
    """Metadata persistence is best-effort: ingestion already succeeded."""
    async def ingest(file_path, document_id, source, owner_id=None):
        return make_ingestion_result(document_id=document_id, filename=source)

    stub_ingestion_service.ingest.side_effect = ingest

    failing_catalog = MagicMock(spec=DocumentCatalogService)
    failing_catalog.save.side_effect = DocumentCatalogWriteError("disk is full")
    app.dependency_overrides[get_document_catalog_service] = lambda: failing_catalog

    try:
        with caplog.at_level("ERROR"):
            response = upload_pdf()
    finally:
        app.dependency_overrides.pop(get_document_catalog_service, None)

    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["status"] == "completed"
    assert set(body.keys()) == set(IngestionResult.model_fields.keys())

    failing_catalog.save.assert_called_once()
    assert any("catalog_persistence_skipped" in record.message for record in caplog.records)


def test_failed_ingestion_writes_no_catalog_entry(shared_document_dir, stub_ingestion_service):
    """No successful IngestionResult means no catalog file."""
    stub_ingestion_service.ingest.side_effect = VectorStoreIngestionError("pinecone unavailable")

    response = upload_pdf()

    assert response.status_code == 500
    assert list(shared_document_dir.glob(f"*{CATALOG_SUFFIX}")) == []


def test_catalog_directory_is_not_a_client_supplied_parameter():
    """catalog_dir must never surface as a query parameter on the upload route."""
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/api/v1/documents/upload"]["post"]

    parameter_names = {p["name"] for p in operation.get("parameters", [])}
    assert "catalog_dir" not in parameter_names
    assert "upload_dir" not in parameter_names


# =====================================================================
# 4. GET /api/v1/documents
# =====================================================================

def seed_catalog(
    catalog_dir: Path,
    *results: IngestionResult,
    owner_id: str | None = SUITE_OWNER_KEY,
) -> DocumentCatalogService:
    """Write catalog entries into the directory the endpoint reads from.

    Entries are owned by the suite's signed-in user by default, since the
    listing endpoint returns only what the caller owns. Tests about ownership
    itself pass ``owner_id`` explicitly.
    """
    service = DocumentCatalogService(catalog_dir=catalog_dir)
    for result in results:
        service.save(result, owner_id=owner_id)
    return service


def test_listing_an_empty_catalog_returns_an_empty_array(isolated_document_catalog):
    """No documents is a valid state, not an error."""
    response = client.get("/api/v1/documents")

    assert response.status_code == 200
    assert response.json() == []


def test_listing_returns_the_persisted_metadata(isolated_document_catalog):
    """Every catalogued field is surfaced with its persisted value."""
    result = make_ingestion_result(document_id="listed-doc", filename="handbook.pdf")
    seed_catalog(isolated_document_catalog, result)

    response = client.get("/api/v1/documents")
    assert response.status_code == 200

    body = response.json()
    assert len(body) == 1

    entry = body[0]
    for field, expected in result.model_dump().items():
        assert entry[field] == expected, f"{field} was not returned"
    assert "created_at" in entry


def test_listing_orders_documents_newest_first(isolated_document_catalog):
    """Ordering is by created_at descending, matching the service contract."""
    service = seed_catalog(
        isolated_document_catalog,
        make_ingestion_result(document_id="oldest", filename="a.pdf"),
        make_ingestion_result(document_id="middle", filename="b.pdf"),
        make_ingestion_result(document_id="newest", filename="c.pdf"),
    )

    # save() stamps created_at at write time; rewrite the timestamps explicitly so
    # ordering is asserted against known values rather than clock resolution.
    stamps = {
        "oldest": "2026-01-01T00:00:00Z",
        "middle": "2026-02-01T00:00:00Z",
        "newest": "2026-03-01T00:00:00Z",
    }
    for document_id, created_at in stamps.items():
        path = service.path_for(document_id)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["created_at"] = created_at
        path.write_text(json.dumps(payload), encoding="utf-8")

    body = client.get("/api/v1/documents").json()

    assert [entry["document_id"] for entry in body] == ["newest", "middle", "oldest"]


def test_listing_skips_corrupt_catalog_entries(isolated_document_catalog):
    """A damaged entry must not hide the documents that are still readable."""
    seed_catalog(
        isolated_document_catalog,
        make_ingestion_result(document_id="healthy", filename="ok.pdf"),
    )
    isolated_document_catalog.joinpath("damaged.json").write_text("<<<broken>>>", encoding="utf-8")

    response = client.get("/api/v1/documents")

    assert response.status_code == 200
    assert [entry["document_id"] for entry in response.json()] == ["healthy"]


def test_listing_never_exposes_filesystem_paths(isolated_document_catalog):
    """No directory, absolute path or catalog filename leaks into the response."""
    seed_catalog(
        isolated_document_catalog,
        make_ingestion_result(document_id="private-doc", filename="handbook.pdf"),
    )

    response = client.get("/api/v1/documents")
    raw = response.text

    assert str(isolated_document_catalog) not in raw
    assert "uploads" not in raw
    assert ".json" not in raw
    assert "catalog_dir" not in raw

    entry = response.json()[0]
    assert set(entry.keys()) == set(DocumentCatalogEntry.model_fields.keys())


def test_listing_route_takes_no_client_supplied_parameters():
    """catalog_dir must never surface as a query parameter on the listing route."""
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/api/v1/documents"]["get"]

    # X-Guest-Id is a deliberate part of the published contract — it identifies
    # the guest session whose allowance and documents the request is scoped to.
    # Anything *else* appearing here would be internal wiring escaping into the
    # request, which is what this test exists to catch.
    unexpected = [
        parameter
        for parameter in operation.get("parameters", [])
        if parameter.get("name") != "X-Guest-Id"
    ]
    assert unexpected == []


def test_upload_contract_is_unchanged_by_the_listing_endpoint():
    """Adding GET must not alter the upload operation's published contract."""
    schema = client.get("/openapi.json").json()
    upload = schema["paths"]["/api/v1/documents/upload"]["post"]

    # 401/403 were added when the guest tier landed: the route now serves both
    # a signed-in user and a metered anonymous guest. The contract this test
    # guards is the *success and validation* shape, which is unchanged — so the
    # assertion pins those and tolerates the access-control codes alongside them.
    assert {"201", "422"} <= set(upload["responses"].keys())
    assert set(upload["responses"].keys()) <= {"201", "401", "403", "422"}
    assert upload["responses"]["201"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/IngestionResult"
    }
    upload_parameters = [
        parameter
        for parameter in upload.get("parameters", [])
        if parameter.get("name") != "X-Guest-Id"
    ]
    assert upload_parameters == []
    assert sorted(schema["components"]["schemas"]["IngestionResult"]["properties"].keys()) == [
        "character_count",
        "chunk_count",
        "document_id",
        "duration_ms",
        "embedding_count",
        "embedding_dimension",
        "embedding_model",
        "filename",
        "non_empty_page_count",
        "page_count",
        "status",
        "success",
        "vector_count",
    ]


def test_chat_contract_is_unchanged_by_the_listing_endpoint():
    """The chat request/response contract is untouched by this task."""
    schema = client.get("/openapi.json").json()
    chat = schema["paths"]["/api/v1/chat"]["post"]

    # 401/403 were added when the guest tier landed: the route now serves both
    # a signed-in user and a metered anonymous guest. The contract this test
    # guards is the *success and validation* shape, which is unchanged — so the
    # assertion pins those and tolerates the access-control codes alongside them.
    assert {"200", "422"} <= set(chat["responses"].keys())
    assert set(chat["responses"].keys()) <= {"200", "401", "403", "422"}
    assert chat["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ChatRequest"
    }
    # `history` was added so a follow-up ("re check", "that's not right") can
    # refer back to earlier turns. It is optional and defaults to empty, so the
    # single-turn contract this test guards still holds.
    assert sorted(schema["components"]["schemas"]["ChatRequest"]["properties"].keys()) == [
        "document_id",
        "filters",
        "history",
        "max_context_characters",
        "min_score",
        "question",
        "top_k",
    ]


# =====================================================================
# 5. VECTOR-STORE ROLLBACK BEHAVIOUR IS UNCHANGED
# =====================================================================

def build_real_ingestion_service(document_id: str, vector_store):
    """Wire a real IngestionService onto mocked collaborators."""
    pdf_loader = MagicMock()
    pdf_loader.extract.return_value = {
        "document_id": document_id,
        "page_count": 2,
        "non_empty_page_count": 2,
        "character_count": 200,
        "pages": [{"page": 1, "text": "text", "character_count": 200}],
        "text": "text",
    }

    text_chunker = MagicMock()
    text_chunker.chunk_document.return_value = {
        "chunk_count": 1,
        "chunks": [
            {
                "document_id": document_id,
                "chunk_id": "chunk-0",
                "chunk_index": 0,
                "page": 1,
                "text": "text",
                "character_count": 200,
                "metadata": {
                    "document_id": document_id,
                    "page": 1,
                    "chunk_index": 0,
                    "source": "handbook.pdf",
                },
            }
        ],
    }

    embedding_service = AsyncMock()
    embedding_service.generate_embeddings.return_value = EmbeddingResult(
        document_id=document_id,
        embedding_count=1,
        model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        embeddings=[
            SingleEmbedding(
                document_id=document_id,
                chunk_id="chunk-0",
                chunk_index=0,
                page=1,
                text="text",
                character_count=200,
                embedding=[0.1] * 384,
                metadata=EmbeddingChunkMetadata(
                    document_id=document_id,
                    page=1,
                    chunk_index=0,
                    source="handbook.pdf",
                ),
            )
        ],
    )

    return IngestionService(
        pdf_loader=pdf_loader,
        text_chunker=text_chunker,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def test_catalog_failure_does_not_trigger_vector_store_rollback(shared_document_dir):
    """A metadata failure must not delete vectors that were committed successfully."""
    vector_store = AsyncMock()
    document_id = str(uuid.uuid4())

    app.dependency_overrides[get_ingestion_service] = (
        lambda: build_real_ingestion_service(document_id, vector_store)
    )
    failing_catalog = MagicMock(spec=DocumentCatalogService)
    failing_catalog.save.side_effect = DocumentCatalogWriteError("disk is full")
    app.dependency_overrides[get_document_catalog_service] = lambda: failing_catalog

    try:
        response = upload_pdf()
    finally:
        app.dependency_overrides.pop(get_ingestion_service, None)
        app.dependency_overrides.pop(get_document_catalog_service, None)

    assert response.status_code == 201
    vector_store.upsert.assert_awaited_once()
    # Exactly one delete: the pre-upsert idempotency cleanup. A rollback would
    # have produced a second one.
    assert vector_store.delete.await_count == 1


def test_upsert_failure_still_rolls_back_vectors_and_skips_the_catalog(shared_document_dir):
    """The existing rollback path is untouched by catalog persistence."""
    vector_store = AsyncMock()
    vector_store.upsert.side_effect = VectorStoreUpsertError("pinecone rejected the batch")
    document_id = str(uuid.uuid4())

    app.dependency_overrides[get_ingestion_service] = (
        lambda: build_real_ingestion_service(document_id, vector_store)
    )

    try:
        response = upload_pdf()
    finally:
        app.dependency_overrides.pop(get_ingestion_service, None)

    assert response.status_code == 500
    # Two deletes: pre-upsert cleanup plus the rollback after upsert failed.
    assert vector_store.delete.await_count == 2
    assert list(shared_document_dir.glob(f"*{CATALOG_SUFFIX}")) == []
