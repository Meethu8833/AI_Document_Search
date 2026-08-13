"""Integration and unit tests for the PDF document upload and ingestion endpoint.

Verifies validation checks (extension, content-type, magic bytes, size limits)
and integrated upload -> ingestion behavior, including successful responses
and HTTP mapping for ingestion failures using mocked dependencies.
"""

import io
import uuid
import os
from pathlib import Path

import pytest
from unittest.mock import AsyncMock
from fastapi.testclient import TestClient

# Set up PYTHONPATH automatically when running pytest
from app.main import app
from app.services.upload_service import MAX_FILE_SIZE, UploadService
from app.api.dependencies import get_ingestion_service, get_upload_service
from app.schemas.document import IngestionResult
from app.utils.exceptions import (
    PDFIngestionError,
    ChunkingIngestionError,
    EmbeddingIngestionError,
    VectorStoreIngestionError,
    IngestionError,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_upload_dir(tmp_path):
    """Points the upload endpoint at a per-test temporary directory.

    Overrides the ``get_upload_service`` provider the endpoint depends on,
    supplying an UploadService built with the constructor's existing
    ``upload_dir`` argument. No production code or default is changed, and each
    test gets its own ``tmp_path``, so no test ever writes into
    backend/app/uploads/.
    """
    upload_dir = tmp_path / "uploads"
    app.dependency_overrides[get_upload_service] = lambda: UploadService(upload_dir=upload_dir)
    yield upload_dir
    # Pop only this key: the sibling fixture manages its own override.
    app.dependency_overrides.pop(get_upload_service, None)


@pytest.fixture(autouse=True)
def mock_ingestion_service():
    """Fixture to mock IngestionService and override FastAPI dependency."""
    service = AsyncMock()
    app.dependency_overrides[get_ingestion_service] = lambda: service
    yield service
    app.dependency_overrides.clear()



def test_root_endpoint():
    """Verify that root endpoint is alive."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Backend is running"}


def test_swagger_documentation_exposed():
    """Verify that Swagger UI is accessible and exposes the upload endpoint."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    
    openapi_schema = response.json()
    paths = openapi_schema.get("paths", {})
    
    # Assert upload path is present in OpenAPI spec
    assert "/api/v1/documents/upload" in paths
    
    # Assert POST method is defined
    assert "post" in paths["/api/v1/documents/upload"]


def make_ingestion_result(filename: str = "test_guide.pdf") -> IngestionResult:
    """Builds a successful IngestionResult for tests that mock the pipeline.

    The endpoint returns this verbatim, so the values only need to be valid;
    tests asserting on specific numbers build their own instance.
    """
    return IngestionResult(
        success=True,
        document_id=str(uuid.uuid4()),
        filename=filename,
        status="completed",
        page_count=1,
        non_empty_page_count=1,
        character_count=100,
        chunk_count=1,
        embedding_count=1,
        vector_count=1,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        duration_ms=10.0,
    )


def test_upload_valid_pdf(mock_ingestion_service):
    """Verify a valid PDF upload is processed correctly and returns IngestionResult."""
    # Define valid PDF content with %PDF magic bytes
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"
    file_payload = {"file": ("test_guide.pdf", pdf_content, "application/pdf")}

    # Mock the ingestion service's return value
    mock_id = str(uuid.uuid4())
    mock_result = IngestionResult(
        success=True,
        document_id=mock_id,
        filename="test_guide.pdf",
        status="completed",
        page_count=3,
        non_empty_page_count=3,
        character_count=1000,
        chunk_count=5,
        embedding_count=5,
        vector_count=5,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=1536,
        duration_ms=250.0
    )
    mock_ingestion_service.ingest.return_value = mock_result

    response = client.post("/api/v1/documents/upload", files=file_payload)
    
    assert response.status_code == 201
    
    data = response.json()
    assert data["success"] is True
    assert data["document_id"] == mock_id
    assert data["filename"] == "test_guide.pdf"
    assert data["status"] == "completed"
    assert data["page_count"] == 3
    assert data["non_empty_page_count"] == 3
    assert data["character_count"] == 1000
    assert data["chunk_count"] == 5
    assert data["embedding_count"] == 5
    assert data["vector_count"] == 5
    assert data["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert data["embedding_dimension"] == 1536
    assert data["duration_ms"] == 250.0

    mock_ingestion_service.ingest.assert_called_once()
    call_args = mock_ingestion_service.ingest.call_args[1]
    passed_doc_id = call_args["document_id"]
    try:
        uuid.UUID(passed_doc_id)
    except ValueError:
        pytest.fail("Passed document_id is not a valid UUID")
    
    assert call_args["source"] == "test_guide.pdf"
    assert call_args["file_path"].endswith(f"{passed_doc_id}.pdf")



def test_upload_unsupported_extension():
    """Verify upload is rejected with 415 when no extractor handles the extension."""
    file_payload = {"file": ("archive.zip", b"PK\x03\x04binary", "application/zip")}

    response = client.post("/api/v1/documents/upload", files=file_payload)

    assert response.status_code == 415
    data = response.json()
    assert data["success"] is False
    assert "Unsupported file type '.zip'" in data["message"]
    # The error names what would work, so the caller can retry correctly.
    assert ".pdf" in data["message"]


def test_upload_extensionless_file_is_rejected():
    """Verify a file with no extension is rejected: no extension, no extractor."""
    file_payload = {"file": ("README", b"some text", "text/plain")}

    response = client.post("/api/v1/documents/upload", files=file_payload)

    assert response.status_code == 415
    assert "Unsupported file type 'none'" in response.json()["message"]


def test_upload_accepts_content_type_mismatch(mock_ingestion_service):
    """Verify the declared content-type no longer gates the upload.

    Browsers report inconsistent types for the same file, so the extension
    decides. A .txt sent as image/png is still ingested.
    """
    mock_ingestion_service.ingest.return_value = make_ingestion_result()
    file_payload = {"file": ("notes.txt", b"plain text body", "image/png")}

    response = client.post("/api/v1/documents/upload", files=file_payload)

    assert response.status_code == 201


@pytest.mark.parametrize(
    "filename, content",
    [
        ("notes.txt", b"plain text body"),
        ("readme.md", b"# Heading"),
        ("data.csv", b"name,score\nada,99"),
        ("page.html", b"<html><body><p>Body</p></body></html>"),
        ("config.json", b'{"key": "value"}'),
        ("script.py", b"def hello():\n    return 1"),
    ],
)
def test_upload_accepts_supported_non_pdf_types(mock_ingestion_service, filename, content):
    """Verify representative non-PDF types are accepted and ingested."""
    mock_ingestion_service.ingest.return_value = make_ingestion_result()
    file_payload = {"file": (filename, content, "application/octet-stream")}

    response = client.post("/api/v1/documents/upload", files=file_payload)

    assert response.status_code == 201


def test_uploaded_file_keeps_its_original_extension(isolated_upload_dir, mock_ingestion_service):
    """Verify the stored file keeps its extension so the extractor can be chosen.

    A .docx saved as UUID.pdf would be handed to the PDF extractor at ingestion
    and fail, so the suffix must survive the rename.
    """
    mock_ingestion_service.ingest.return_value = make_ingestion_result()
    file_payload = {"file": ("handbook.docx", b"PK\x03\x04docx-bytes", "application/octet-stream")}

    response = client.post("/api/v1/documents/upload", files=file_payload)

    assert response.status_code == 201
    written = list(isolated_upload_dir.iterdir())
    assert len(written) == 1
    assert written[0].suffix == ".docx"


def test_upload_oversized_file():
    """Verify upload is rejected when file size exceeds the 20 MB limit."""
    # Create an in-memory stream representing > 20 MB of data
    oversized_size = MAX_FILE_SIZE + 10
    header = b"%PDF-1.4\n"
    padding = b"x" * (oversized_size - len(header))
    mock_file = io.BytesIO(header + padding)
    file_payload = {"file": ("large_guide.pdf", mock_file, "application/pdf")}

    response = client.post("/api/v1/documents/upload", files=file_payload)
    
    assert response.status_code == 413
    data = response.json()
    assert data["success"] is False
    assert "exceeds the maximum allowed limit of 20 MB" in data["message"]


def test_upload_empty_filename(tmp_path):
    """Verify upload is rejected when filename is empty."""
    import asyncio
    from fastapi import UploadFile
    from app.utils.exceptions import InvalidFileException

    # Constructed with a temporary directory so the test never creates or
    # touches backend/app/uploads/. Assertions below are unchanged.
    service = UploadService(upload_dir=tmp_path / "uploads")
    # Create an UploadFile manually with empty filename
    mock_file = UploadFile(
        file=io.BytesIO(b"%PDF-1.4\n..."),
        filename="",
        headers={"content-type": "application/pdf"}
    )
    with pytest.raises(InvalidFileException) as exc_info:
        asyncio.run(service.save_pdf(mock_file))
    assert "Filename must be provided" in str(exc_info.value)


# =====================================================================
# INGESTION PIPELINE FAILURE ENDPOINT MAPPINGS
# =====================================================================

def test_endpoint_pdf_ingestion_failure(mock_ingestion_service):
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"
    file_payload = {"file": ("test_guide.pdf", pdf_content, "application/pdf")}
    
    mock_ingestion_service.ingest.side_effect = PDFIngestionError("Corrupted PDF text blocks.")
    
    response = client.post("/api/v1/documents/upload", files=file_payload)
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "Corrupted PDF text blocks" in data["message"]


def test_endpoint_chunking_ingestion_failure(mock_ingestion_service):
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"
    file_payload = {"file": ("test_guide.pdf", pdf_content, "application/pdf")}
    
    mock_ingestion_service.ingest.side_effect = ChunkingIngestionError("No readable text chunks generated.")
    
    response = client.post("/api/v1/documents/upload", files=file_payload)
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "No readable text chunks generated" in data["message"]


def test_endpoint_embedding_ingestion_failure(mock_ingestion_service):
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"
    file_payload = {"file": ("test_guide.pdf", pdf_content, "application/pdf")}
    
    mock_ingestion_service.ingest.side_effect = EmbeddingIngestionError("OpenAI API call failed.")
    
    response = client.post("/api/v1/documents/upload", files=file_payload)
    assert response.status_code == 502
    data = response.json()
    assert data["success"] is False
    assert "Failed to generate embeddings for the document." in data["message"]


def test_endpoint_vector_store_ingestion_failure(mock_ingestion_service):
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"
    file_payload = {"file": ("test_guide.pdf", pdf_content, "application/pdf")}
    
    mock_ingestion_service.ingest.side_effect = VectorStoreIngestionError("Pinecone storage is full.")
    
    response = client.post("/api/v1/documents/upload", files=file_payload)
    assert response.status_code == 500
    data = response.json()
    assert data["success"] is False
    assert "Failed to store document vectors." in data["message"]


def test_endpoint_generic_ingestion_failure(mock_ingestion_service):
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"
    file_payload = {"file": ("test_guide.pdf", pdf_content, "application/pdf")}
    
    mock_ingestion_service.ingest.side_effect = IngestionError("Ingestion crashed.")
    
    response = client.post("/api/v1/documents/upload", files=file_payload)
    assert response.status_code == 500
    data = response.json()
    assert data["success"] is False
    assert "An unexpected error occurred during document ingestion." in data["message"]


def test_endpoint_architectural_imports():
    """Verify documents.py does not import openai or pinecone."""
    import app.api.v1.endpoints.documents as docs_mod
    docs_file = os.path.abspath(docs_mod.__file__)
    with open(docs_file, 'r', encoding='utf-8') as f:
        docs_code = f.read()
    assert "import openai" not in docs_code
    assert "from openai" not in docs_code
    assert "import pinecone" not in docs_code
    assert "from pinecone" not in docs_code


# =====================================================================
# UPLOAD DIRECTORY ISOLATION
# =====================================================================

def test_upload_service_accepts_injected_directory(tmp_path):
    """Verify UploadService honors an injected upload directory and creates it."""
    target = tmp_path / "nested" / "uploads"
    service = UploadService(upload_dir=target)

    assert service.upload_dir == target
    assert target.is_dir()


def test_upload_service_default_directory_is_unchanged(tmp_path):
    """Verify the production default still resolves to backend/app/uploads/.

    Derived from the module location rather than a hard-coded absolute path,
    so the assertion holds on any machine.
    """
    import app.services.upload_service as upload_module

    expected = Path(upload_module.__file__).resolve().parent.parent / "uploads"

    service = UploadService()
    assert service.upload_dir == expected
    assert service.upload_dir.name == "uploads"
    # Explicitly confirm the default is NOT the test's temporary directory.
    assert tmp_path not in service.upload_dir.parents


def test_uploaded_file_is_written_to_the_isolated_directory(
    mock_ingestion_service, isolated_upload_dir
):
    """Verify a successful upload lands in the per-test directory, not app/uploads/."""
    mock_ingestion_service.ingest.return_value = IngestionResult(
        success=True,
        document_id=str(uuid.uuid4()),
        filename="isolated.pdf",
        status="completed",
        page_count=1,
        non_empty_page_count=1,
        character_count=10,
        chunk_count=1,
        embedding_count=1,
        vector_count=1,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        duration_ms=1.0
    )

    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("isolated.pdf", pdf_content, "application/pdf")}
    )

    assert response.status_code == 201

    # Exactly one file was written, and it landed in the temporary directory.
    written = list(isolated_upload_dir.glob("*.pdf"))
    assert len(written) == 1
    assert written[0].read_bytes() == pdf_content

    # The path handed to the ingestion pipeline points at the temporary directory.
    passed_path = Path(mock_ingestion_service.ingest.call_args[1]["file_path"])
    assert passed_path.parent == isolated_upload_dir
    assert passed_path.name == written[0].name


def test_real_upload_directory_is_untouched_by_uploads(mock_ingestion_service):
    """Verify an upload through the test client adds nothing to backend/app/uploads/."""
    import app.services.upload_service as upload_module

    real_dir = Path(upload_module.__file__).resolve().parent.parent / "uploads"
    before = {p.name for p in real_dir.glob("*.pdf")} if real_dir.exists() else set()

    mock_ingestion_service.ingest.return_value = IngestionResult(
        success=True,
        document_id=str(uuid.uuid4()),
        filename="untouched.pdf",
        status="completed",
        page_count=1,
        non_empty_page_count=1,
        character_count=10,
        chunk_count=1,
        embedding_count=1,
        vector_count=1,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        duration_ms=1.0
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("untouched.pdf", b"%PDF-1.4\ncontent", "application/pdf")}
    )
    assert response.status_code == 201

    after = {p.name for p in real_dir.glob("*.pdf")} if real_dir.exists() else set()
    assert after == before, f"test run polluted the real upload directory: {after - before}"


# =====================================================================
# DEPENDENCY INJECTION SURFACE (NO INTERNAL ARGS AS REQUEST PARAMETERS)
# =====================================================================

def get_upload_operation_schema():
    """Returns the OpenAPI operation object for the upload endpoint."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    return response.json()["paths"]["/api/v1/documents/upload"]["post"]


def test_upload_endpoint_does_not_expose_upload_dir_parameter():
    """Verify upload_dir is not a client-supplied parameter.

    A bare ``Depends()`` made FastAPI read UploadService.__init__ for the
    endpoint signature, publishing its ``upload_dir`` argument as a query
    parameter — which let a caller choose where uploads were written. The
    endpoint now depends on the get_upload_service provider instead.
    """
    operation = get_upload_operation_schema()
    parameters = operation.get("parameters", [])

    names = [p.get("name") for p in parameters]
    assert "upload_dir" not in names

    # No internal wiring should be reachable from the request at all.
    # X-Guest-Id is a deliberate part of the published contract — it identifies
    # the guest session whose allowance and documents the request is scoped to.
    # Anything *else* appearing here would be internal wiring escaping into the
    # request, which is what this test exists to catch.
    unexpected = [p for p in parameters if p.get("name") != "X-Guest-Id"]
    assert unexpected == [], f"unexpected request parameters exposed: {unexpected}"


def test_upload_endpoint_rejects_a_caller_supplied_upload_dir(tmp_path, mock_ingestion_service):
    """Verify a caller cannot redirect writes by passing upload_dir in the query string."""
    attacker_dir = tmp_path / "attacker_controlled"
    attacker_dir.mkdir()

    mock_ingestion_service.ingest.return_value = IngestionResult(
        success=True,
        document_id=str(uuid.uuid4()),
        filename="probe.pdf",
        status="completed",
        page_count=1,
        non_empty_page_count=1,
        character_count=10,
        chunk_count=1,
        embedding_count=1,
        vector_count=1,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        duration_ms=1.0
    )

    response = client.post(
        "/api/v1/documents/upload",
        params={"upload_dir": str(attacker_dir)},
        files={"file": ("probe.pdf", b"%PDF-1.4\nprobe", "application/pdf")}
    )

    # The query parameter is ignored, not honored: upload still succeeds normally...
    assert response.status_code == 201
    # ...and nothing was written to the caller-nominated directory.
    assert list(attacker_dir.iterdir()) == []


def test_upload_endpoint_body_contract_is_unchanged():
    """Verify the request body is still a single multipart 'file' field."""
    operation = get_upload_operation_schema()

    content = operation["requestBody"]["content"]
    assert "multipart/form-data" in content

    schema_ref = content["multipart/form-data"]["schema"]["$ref"]
    schema_name = schema_ref.rsplit("/", 1)[-1]
    body_schema = client.get("/openapi.json").json()["components"]["schemas"][schema_name]

    assert list(body_schema["properties"].keys()) == ["file"]
    assert body_schema["required"] == ["file"]
    # The success status code and response model are untouched.
    assert "201" in operation["responses"]


def test_upload_service_provider_uses_the_production_default():
    """Verify the provider constructs UploadService against the real upload directory."""
    import app.services.upload_service as upload_module

    expected = Path(upload_module.__file__).resolve().parent.parent / "uploads"

    service = get_upload_service()
    assert isinstance(service, UploadService)
    assert service.upload_dir == expected


def test_upload_service_provider_is_overridable(tmp_path):
    """Verify the provider remains the documented test-isolation seam."""
    custom = tmp_path / "override_target"
    app.dependency_overrides[get_upload_service] = lambda: UploadService(upload_dir=custom)
    try:
        assert app.dependency_overrides[get_upload_service]().upload_dir == custom
    finally:
        app.dependency_overrides.pop(get_upload_service, None)


# =====================================================================
# GENERIC WRITE-FAILURE ERROR PATH
# =====================================================================
#
# UploadService raised DocumentUploadError on generic filesystem failures but
# never imported it, so this branch died with NameError and the domain
# exception never reached the application's exception handlers. No test
# exercised the branch, so the suite stayed green.

def make_valid_upload_file():
    """Builds an UploadFile that passes every validation and reaches the write step."""
    from fastapi import UploadFile

    return UploadFile(
        file=io.BytesIO(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj"),
        filename="write_failure.pdf",
        headers={"content-type": "application/pdf"}
    )


def failing_write_open(created_paths, error):
    """Returns an `open` replacement that creates the file, then fails on write.

    Creating the file for real matters: it is what makes the service's cleanup
    branch (`if target_path.exists(): target_path.unlink()`) actually run.
    """
    from unittest.mock import MagicMock

    def _open(path, mode="r", *args, **kwargs):
        Path(path).touch()
        created_paths.append(Path(path))
        handle = MagicMock()
        handle.__enter__.return_value = handle
        handle.__exit__.return_value = False
        handle.write.side_effect = error
        return handle

    return _open


def test_generic_write_failure_raises_document_upload_error(tmp_path):
    """Verify a mid-stream write failure raises DocumentUploadError, not NameError."""
    import asyncio
    from unittest.mock import patch
    from app.utils.exceptions import DocumentUploadError

    upload_dir = tmp_path / "uploads"
    service = UploadService(upload_dir=upload_dir)

    disk_error = OSError("No space left on device")
    created = []

    with patch(
        "app.services.upload_service.open",
        failing_write_open(created, disk_error),
        create=True
    ):
        with pytest.raises(DocumentUploadError) as exc_info:
            asyncio.run(service.save_pdf(make_valid_upload_file()))

    # 1. The domain exception is raised — previously this was NameError.
    assert type(exc_info.value) is DocumentUploadError
    assert not isinstance(exc_info.value, NameError)

    # 2. The message wraps the underlying filesystem error.
    assert "Failed to write file to storage" in exc_info.value.message
    assert "No space left on device" in exc_info.value.message

    # 3. The original OSError is preserved. The implementation uses a bare
    #    `raise` inside `except`, so Python records it as __context__
    #    (implicit chaining); it does not use `raise ... from err`.
    assert exc_info.value.__context__ is disk_error

    # 4. The existing cleanup behavior still removes the partial file.
    assert created, "the write path was not exercised"
    assert list(upload_dir.glob("*.pdf")) == []


def test_generic_open_failure_raises_document_upload_error(tmp_path):
    """Verify a failure opening the target file also surfaces as DocumentUploadError."""
    import asyncio
    from unittest.mock import patch
    from app.utils.exceptions import DocumentUploadError

    service = UploadService(upload_dir=tmp_path / "uploads")
    permission_error = PermissionError("Permission denied")

    with patch(
        "app.services.upload_service.open",
        side_effect=permission_error,
        create=True
    ):
        with pytest.raises(DocumentUploadError) as exc_info:
            asyncio.run(service.save_pdf(make_valid_upload_file()))

    assert "Failed to write file to storage" in exc_info.value.message
    assert "Permission denied" in exc_info.value.message
    assert exc_info.value.__context__ is permission_error


def test_generic_write_failure_maps_to_http_500(isolated_upload_dir):
    """Verify the domain exception now reaches the app's DocumentUploadError handler.

    This is the point of the fix: with NameError the request never reached the
    registered handler and could not produce the intended masked 500 response.
    """
    from unittest.mock import patch

    created = []

    with patch(
        "app.services.upload_service.open",
        failing_write_open(created, OSError("No space left on device")),
        create=True
    ):
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("boom.pdf", b"%PDF-1.4\ncontent", "application/pdf")}
        )

    assert response.status_code == 500
    data = response.json()
    assert data["success"] is False
    # The existing masked message is unchanged — no internals are leaked.
    assert data["message"] == "An error occurred while processing the uploaded file."
    assert "No space left on device" not in data["message"]


def test_document_upload_error_is_importable_in_the_service_module():
    """Guards against the import regressing and reintroducing the NameError."""
    import app.services.upload_service as upload_module
    from app.utils.exceptions import DocumentUploadError

    assert hasattr(upload_module, "DocumentUploadError")
    # It must be the project's existing exception, not a redefined local one.
    assert upload_module.DocumentUploadError is DocumentUploadError
    assert issubclass(DocumentUploadError, Exception)
