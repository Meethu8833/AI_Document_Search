"""Integration and unit tests for the PDF document upload and ingestion endpoint.

Verifies validation checks (extension, content-type, magic bytes, size limits)
and integrated upload -> ingestion behavior, including successful responses
and HTTP mapping for ingestion failures using mocked dependencies.
"""

import io
import uuid
import os
import pytest
from unittest.mock import AsyncMock
from fastapi.testclient import TestClient

# Set up PYTHONPATH automatically when running pytest
from app.main import app
from app.services.upload_service import MAX_FILE_SIZE
from app.api.dependencies import get_ingestion_service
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
        embedding_model="text-embedding-3-small",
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
    assert data["embedding_model"] == "text-embedding-3-small"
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



def test_upload_invalid_extension():
    """Verify upload is rejected when file extension is not .pdf."""
    pdf_content = b"%PDF-1.4\n..."
    # File name ends with .png instead of .pdf
    file_payload = {"file": ("test_guide.png", pdf_content, "application/pdf")}

    response = client.post("/api/v1/documents/upload", files=file_payload)
    
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "Only PDF files (.pdf) are allowed" in data["message"]


def test_upload_invalid_content_type():
    """Verify upload is rejected when content-type header is not application/pdf."""
    pdf_content = b"%PDF-1.4\n..."
    # Mimetype set to image/png instead of application/pdf
    file_payload = {"file": ("test_guide.pdf", pdf_content, "image/png")}

    response = client.post("/api/v1/documents/upload", files=file_payload)
    
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "Only 'application/pdf' is allowed" in data["message"]


def test_upload_invalid_magic_bytes():
    """Verify upload is rejected when content does not start with PDF magic bytes."""
    # Plain text content starting with 'Hello', but with PDF extension and content-type
    invalid_content = b"Hello, this is a plain text file, not a PDF."
    file_payload = {"file": ("test_guide.pdf", invalid_content, "application/pdf")}

    response = client.post("/api/v1/documents/upload", files=file_payload)
    
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "The file is not a valid PDF document" in data["message"]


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


def test_upload_empty_filename():
    """Verify upload is rejected when filename is empty."""
    import asyncio
    from fastapi import UploadFile
    from app.services.upload_service import UploadService
    from app.utils.exceptions import InvalidFileException
    
    service = UploadService()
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
