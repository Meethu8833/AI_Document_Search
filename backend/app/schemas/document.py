"""Pydantic schemas for document operations.

Defines the data transfer objects (DTOs) and request/response structures.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentUploadResponse(BaseModel):
    """Schema representing the metadata returned after a successful document upload."""
    
    success: bool = Field(
        True, 
        description="Whether the document upload was successful"
    )
    document_id: str = Field(
        ..., 
        description="Unique identifier (UUID) generated for the document"
    )
    filename: str = Field(
        ..., 
        description="The unique stored filename on disk (UUID-based with extension)"
    )
    original_filename: str = Field(
        ..., 
        description="The original name of the uploaded PDF file"
    )
    size: int = Field(
        ..., 
        description="The size of the uploaded file in bytes"
    )
    message: str = Field(
        "PDF uploaded successfully", 
        description="Response or status message"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "document_id": "4ef0f56b-acde-4f11-b8de-acde48001122",
                "filename": "4ef0f56b-acde-4f11-b8de-acde48001122.pdf",
                "original_filename": "artificial_intelligence_guide.pdf",
                "size": 2048576,
                "message": "PDF uploaded successfully"
            }
        }
    )


class IngestionResult(BaseModel):
    """Schema representing the detailed output of the complete document ingestion pipeline."""
    
    success: bool = Field(
        True,
        description="Whether the ingestion was successful"
    )
    document_id: str = Field(
        ...,
        description="Unique identifier (UUID) generated for the document"
    )
    filename: str = Field(
        ...,
        description="The user-facing filename or source identifier of the document"
    )
    status: str = Field(
        "completed",
        description="The status of the ingestion process"
    )
    page_count: int = Field(
        ...,
        description="Total page count of the PDF"
    )
    non_empty_page_count: int = Field(
        ...,
        description="Number of non-empty pages extracted"
    )
    character_count: int = Field(
        ...,
        description="Total character count of the document text"
    )
    chunk_count: int = Field(
        ...,
        description="Total number of chunks generated"
    )
    embedding_count: int = Field(
        ...,
        description="Total number of embeddings generated"
    )
    vector_count: int = Field(
        ...,
        description="Total number of vectors upserted"
    )
    embedding_model: str = Field(
        ...,
        description="Name of the embedding model used"
    )
    embedding_dimension: int = Field(
        ...,
        description="Dimension of the embedding vectors"
    )
    duration_ms: float = Field(
        ...,
        description="Total duration of the ingestion pipeline in milliseconds"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "document_id": "4ef0f56b-acde-4f11-b8de-acde48001122",
                "filename": "artificial_intelligence_guide.pdf",
                "status": "completed",
                "page_count": 25,
                "non_empty_page_count": 24,
                "character_count": 48231,
                "chunk_count": 61,
                "embedding_count": 61,
                "vector_count": 61,
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "embedding_dimension": 384,
                "duration_ms": 4280.5
            }
        }
    )


class DocumentCatalogEntry(IngestionResult):
    """Schema representing one document as persisted in the on-disk catalog.

    Extends IngestionResult rather than restating its fields, so the persisted
    record is by construction the exact set of values ingestion produced, plus
    the moment the entry was written. IngestionResult itself is untouched, so
    the upload endpoint's response contract is unaffected.
    """

    created_at: datetime = Field(
        ...,
        description="UTC timestamp (ISO 8601 with offset) when the catalog entry was written"
    )
    owner_id: str | None = Field(
        default=None,
        description=(
            "Who uploaded the document: the account's UUID for a signed-in user, "
            "'guest:<session id>' for the anonymous tier. None marks an entry written "
            "before ownership was recorded; such documents are treated as belonging to "
            "nobody and are unreachable, rather than being readable by everyone."
        )
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "document_id": "4ef0f56b-acde-4f11-b8de-acde48001122",
                "filename": "artificial_intelligence_guide.pdf",
                "status": "completed",
                "page_count": 25,
                "non_empty_page_count": 24,
                "character_count": 48231,
                "chunk_count": 61,
                "embedding_count": 61,
                "vector_count": 61,
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "embedding_dimension": 384,
                "duration_ms": 4280.5,
                "created_at": "2026-01-15T09:31:22.481920+00:00",
                "owner_id": "9f1c4e7a-2b60-4d18-9a3e-5c81f0b2d4e6"
            }
        }
    )

