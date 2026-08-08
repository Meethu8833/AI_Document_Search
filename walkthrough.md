# Walkthrough: RAG Chatbot Architecture

This document provides a detailed overview of the design, architectural decisions, execution flows, dependency management, error-handling mechanisms, and verification steps implemented for both the **Document Ingestion Pipeline** and the **Chat API**.

---

## 1. Core Architecture Design

Following Clean Architecture principles, the chatbot codebase separates the ingestion (write) path and the query (read) path. This isolation prevents service coupling, simplifies testing with mocks, and allows independent scaling or component swaps.

### Ingestion Path (Document Ingestion Pipeline)
Responsible for processing uploaded files and loading them into vector memory.

```text
POST /api/v1/documents/upload (FastAPI Router)
       │
       ▼
UploadService (Validates file size/headers & saves PDF to local disk)
       │
       ▼
IngestionService (Pipeline Orchestrator)
       │
       ├─► PDFLoader (Extracts text page-by-page from saved PDF)
       │
       ├─► TextChunker (Segments text into chunks preserving page boundaries)
       │
       ├─► EmbeddingService (Generates OpenAI embeddings in batches)
       │
       └─► VectorStore / PineconeVectorStore (Upserts vectors to Pinecone Index)
```

### Query Path (RAG Chat Service)
Responsible for retrieving relevant context and generating grounded replies to user questions.

```text
POST /api/v1/chat (FastAPI Router)
       │
       ▼
ChatService (Orchestrator, Measures Latency)
       │
       ├─► RetrievalService (Retrieves grounded context for the query)
       │     ├─► EmbeddingService (Generates question embedding)
       │     └─► VectorStore.query() (Queries Pinecone for matching chunks)
       │
       ├─► PromptBuilder (Formats System Prompt, Context, and User Prompt)
       │
       └─► ChatProvider / OpenAIChatProvider (Calls OpenAI completions API)
```

---

## 2. Ingestion Pipeline Details

### Ingestion Stages
1. **Upload & Save**: `UploadService` validates PDF headers, size limit (20MB), content type, and magic bytes. It writes the stream to `backend/app/uploads/` as `<document_id>.pdf`.
2. **Text Extraction**: `PDFLoader` reads the physical file bytes and extracts plain text page-by-page, returning extraction statistics (pages, non-empty pages, characters).
3. **Text Chunking**: `TextChunker` splits the text page-by-page using LangChain's `RecursiveCharacterTextSplitter`. Chunks do not cross page boundaries to keep context clean.
4. **Embedding Generation**: `EmbeddingService` batches chunks (default: 100) and calls OpenAI's embedding API.
5. **Idempotency Deletion**: To prevent duplicate chunks upon re-ingestion, `VectorStore` deletes old vectors matching `document_id` before upserting new ones.
6. **Vector Upsert**: `VectorStore` batch-upserts (size: 100) the generated embeddings with metadata to Pinecone.

### Document ID and Source Propagation
- The `document_id` generated during upload is the **canonical identifier** that propagates through every stage of the pipeline to the final database index.
- The original filename (e.g., `employee_handbook.pdf`) is preserved as the `source` parameter, appearing in the vector metadata so that users receive clean citations.

### Error Handling and Rollback
- Chained exceptions translate low-level library/network failures into high-level domain exceptions (`PDFIngestionError`, `ChunkingIngestionError`, `EmbeddingIngestionError`, `VectorStoreIngestionError`).
- If an upsert failure occurs, `IngestionService` triggers a rollback by calling `VectorStore.delete(document_id)` to clean up partially index vectors, preventing database contamination.

---

## 3. Query Path (Chat Service) Details

### Chat Orchestration
- `ChatService` operates solely on clean abstractions, coordinating the retrieval, prompt formulation, and generation steps.
- Retrieval retrieves top $K$ relevant chunks matching a minimum similarity threshold.
- `PromptBuilder` formats the prompt while strictly adhering to maximum character length limits to prevent context window overflow.
- `OpenAIChatProvider` handles token completion, incorporating automatic retry backoffs for transient rate limits (429) or timeouts.

---

## 4. Dependency Injection Layer

All stateless service dependencies are configured in `backend/app/api/dependencies.py` using caching (`lru_cache()`) to preserve connection pooling across requests.

```python
# app/api/dependencies.py
@lru_cache()
def get_pdf_loader() -> PDFLoader:
    return PDFLoader()

@lru_cache()
def get_text_chunker() -> TextChunker:
    return TextChunker()

@lru_cache()
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()

@lru_cache()
def get_vector_store() -> VectorStore:
    return PineconeVectorStore()

def get_ingestion_service() -> IngestionService:
    return IngestionService(
        pdf_loader=get_pdf_loader(),
        text_chunker=get_text_chunker(),
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store()
    )
```

---

## 5. Exception Mapping & HTTP Statuses

Starlette global exception handlers catch domain exceptions, map them to HTTP responses, and mask sensitive internal exceptions (avoiding credential or filesystem leakages):

| Exception | HTTP Status | User Message |
|---|---|---|
| `InvalidFileException` | `400 Bad Request` | Underlying upload validation message |
| `PDFIngestionError` | `400 Bad Request` | Underlying text extraction error message |
| `ChunkingIngestionError` | `400 Bad Request` | Underlying chunking error message |
| `EmptyChatQuestionError` | `400 Bad Request` | `"Question must not be empty or contain only whitespace."` |
| `FileSizeLimitExceeded` | `413 Payload Too Large`| `"File size exceeds the maximum allowed limit..."` |
| `EmbeddingIngestionError`| `502 Bad Gateway` | `"Failed to generate embeddings for the document."` |
| `ChatAuthenticationError`| `502 Bad Gateway` | `"AI service authentication failed..."` |
| `ChatInvalidResponseError`| `502 Bad Gateway` | `"Failed to generate answer from the chat provider."` |
| `ChatRateLimitError` | `429 Too Many Requests`| `"Rate limit exceeded. Please try again later."` (Retry-After header) |
| `VectorStoreIngestionError`| `500 Internal Error` | `"Failed to store document vectors."` |
| `IngestionError` | `500 Internal Error` | `"An unexpected error occurred during document ingestion."` |

---

## 6. Verification and Testing

Our verification strategy relies on mocked and clean architectural unit/integration test suites:
1. **Ingestion Pipeline Unit Tests (`test_ingestion_service.py`)**: Tests successful flows, exception chaining, rollback/cleanup logic, dynamic dimensions, duration calculations, re-ingestion steps, logging security, and architectural checks.
2. **FastAPI Upload Endpoint Tests (`test_upload.py`)**: Verifies file uploads, validation errors, and maps HTTP statuses for simulated pipeline stage failures.
3. **Chat Endpoint Tests (`test_chat_endpoint.py`)**: Verifies parameter validation, success status codes, and HTTP exception handlers for query path failures.
4. **Architectural Checks**: Enforces that orchestrators/API routers (`ingestion_service.py` and `documents.py`) never import vendor SDKs (`openai`, `pinecone`) directly, securing portability.

### Command Execution
Run the entire 130-test suite with:
```bash
venv\Scripts\python -m pytest -v
```
All tests must remain passing (100% green) to ensure structural integrity and no regressions.
