"""Service responsible for text chunking as part of the RAG ingestion pipeline.

Decoupled from embedding services, databases, or third-party API calls, providing
an isolated environment for text splitting.
"""

import logging
import uuid
from typing import List, TypedDict
from pydantic import BaseModel, Field
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.pdf_loader import PDFExtractionResult
from app.utils.exceptions import EmptyInputError, NoChunksGeneratedError

logger = logging.getLogger(__name__)


# Pydantic schemas for data transfer and API-level serialization/validation
class ChunkMetadata(BaseModel):
    """Metadata associated with a document chunk."""
    document_id: str = Field(..., description="The unique identifier (UUID) of the parent document")
    page: int = Field(..., description="The 1-based page number from which this chunk was extracted")
    chunk_index: int = Field(..., description="The 0-based global index of the chunk in the document")
    source: str = Field(..., description="The source document identifier (e.g., filename or file path)")


class DocumentChunk(BaseModel):
    """Schema representing a single text chunk of a document."""
    document_id: str = Field(..., description="The unique identifier (UUID) of the parent document")
    chunk_id: uuid.UUID = Field(default_factory=uuid.uuid4, description="Unique identifier for the chunk")
    chunk_index: int = Field(..., description="The 0-based global index of the chunk in the document")
    page: int = Field(..., description="The 1-based page number from which this chunk was extracted")
    text: str = Field(..., description="The text content of the chunk")
    character_count: int = Field(..., description="The number of characters in the chunk text")
    metadata: ChunkMetadata = Field(..., description="The metadata associated with the chunk")


class ChunkingResult(BaseModel):
    """Schema representing the overall text chunking output."""
    chunk_count: int = Field(..., description="Total number of chunks generated")
    chunks: List[DocumentChunk] = Field(..., description="List of generated document chunks")


# TypedDict definitions for lightweight, dictionary-based internal interfaces
class ChunkMetadataDict(TypedDict):
    document_id: str
    page: int
    chunk_index: int
    source: str


class ChunkDict(TypedDict):
    document_id: str
    chunk_id: uuid.UUID
    chunk_index: int
    page: int
    text: str
    character_count: int
    metadata: ChunkMetadataDict


class ChunkingResultDict(TypedDict):
    chunk_count: int
    chunks: List[ChunkDict]


class TextChunker:
    """Service responsible for chunking extracted PDF text page-by-page.

    Uses LangChain's RecursiveCharacterTextSplitter to split text while preserving
    page boundaries. Empty pages are ignored, and chunks are never merged across
    different pages.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initializes the TextChunker with specified parameters.

        Args:
            chunk_size: Maximum number of characters in each chunk.
            chunk_overlap: Overlap (in characters) between consecutive chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Define separator priority as required: ["\n\n", "\n", ".", " ", ""]
        self.separators = ["\n\n", "\n", ".", " ", ""]

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators
        )

    def chunk_document(
        self, doc_data: PDFExtractionResult, source: str = "unknown"
    ) -> ChunkingResultDict:
        """Chunks the text from each page of the document separately.

        Preserves page boundaries, ignores empty pages, and assigns global 0-based indices
        and UUIDs to each chunk.

        Args:
            doc_data: The output dictionary from PDFLoader.
            source: Source identifier for the document (e.g. filename).

        Returns:
            ChunkingResultDict: Structured dictionary containing the chunk count and list of chunks.

        Raises:
            EmptyInputError: If doc_data is invalid/missing, if doc_data['text'] is empty,
                             or if the pages list is empty.
            NoChunksGeneratedError: If the document resulted in 0 chunks.
        """
        document_id = doc_data.get("document_id", "unknown")
        logger.info("Starting text chunking\nDocument ID: %s", document_id)

        # 1. Validate doc_data structure and contents
        if not doc_data or not isinstance(doc_data, dict):
            error_msg = "Input document data is empty or invalid."
            logger.error("Text chunking failed: %s", error_msg)
            raise EmptyInputError(error_msg)

        text = doc_data.get("text", "")
        if not text or not text.strip():
            error_msg = "Input document contains empty text."
            logger.error("Text chunking failed: %s", error_msg)
            raise EmptyInputError(error_msg)

        pages = doc_data.get("pages")
        if pages is None:
            error_msg = "Input document data is missing 'pages' list."
            logger.error("Text chunking failed: %s", error_msg)
            raise EmptyInputError(error_msg)

        if not pages:
            error_msg = "Input document 'pages' list is empty."
            logger.error("Text chunking failed: %s", error_msg)
            raise EmptyInputError(error_msg)

        chunks: List[ChunkDict] = []
        global_index = 0

        # 2. Iterate through each page to split separately, avoiding cross-page merging
        for page_entry in pages:
            page_num = page_entry.get("page")
            page_text = page_entry.get("text", "")

            # Ignore empty or whitespace-only pages
            if not page_text or not page_text.strip():
                continue

            # Split text of the page using RecursiveCharacterTextSplitter
            page_chunks = self.splitter.split_text(page_text)

            for chunk_text in page_chunks:
                char_count = len(chunk_text)

                metadata: ChunkMetadataDict = {
                    "document_id": document_id,
                    "page": page_num,
                    "chunk_index": global_index,
                    "source": source
                }

                chunk: ChunkDict = {
                    "document_id": document_id,
                    "chunk_id": uuid.uuid4(),
                    "chunk_index": global_index,
                    "page": page_num,
                    "text": chunk_text,
                    "character_count": char_count,
                    "metadata": metadata
                }

                chunks.append(chunk)
                global_index += 1

        # 3. Validate that at least one chunk was generated
        chunk_count = len(chunks)
        if chunk_count == 0:
            error_msg = "No chunks were generated from the document content."
            logger.error("Text chunking failed: %s", error_msg)
            raise NoChunksGeneratedError(error_msg)

        # 4. Calculate stats and log details
        total_chars = sum(c["character_count"] for c in chunks)
        avg_chunk_size = total_chars / chunk_count if chunk_count > 0 else 0.0

        logger.info(
            "Chunking completed\nDocument ID: %s\nChunks: %d",
            document_id,
            chunk_count
        )


        # =====================================================================
        # FUTURE INTEGRATION POINT: EMBEDDING SERVICE
        #
        # In the next stage of the RAG pipeline, the list of chunks returned
        # here will be passed to an EmbeddingService (e.g., using OpenAIEmbeddings,
        # HuggingFaceEmbeddings, etc.).
        #
        # For example:
        #
        #    # embedding_service.py
        #    class EmbeddingService:
        #        def embed_chunks(self, chunks: List[ChunkDict]) -> List[dict]:
        #            texts = [chunk["text"] for chunk in chunks]
        #            embeddings = self.embedding_model.embed_documents(texts)
        #            
        #            embedded_chunks = []
        #            for chunk, emb in zip(chunks, embeddings):
        #                embedded_chunks.append({
        #                    **chunk,
        #                    "embedding": emb
        #                })
        #            return embedded_chunks
        #
        # The resulting embedded chunks will then be stored in a Vector Database
        # (e.g., Pinecone, Chroma) along with their metadata.
        # =====================================================================

        return {
            "chunk_count": chunk_count,
            "chunks": chunks
        }
