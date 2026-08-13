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
       ├─► EmbeddingService (Generates local BGE embeddings in batches)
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
       │     ├─► EmbeddingService (Generates question embedding locally)
       │     └─► VectorStore.query() (Queries Pinecone for matching chunks)
       │
       ├─► PromptBuilder (Formats System Prompt, Context, and User Prompt)
       │
       └─► ChatProvider / OllamaChatProvider (Calls the local Ollama server)
```

---

## 2. Ingestion Pipeline Details

### Ingestion Stages
1. **Upload & Save**: `UploadService` validates PDF headers, size limit (20MB), content type, and magic bytes. It writes the stream to `backend/app/uploads/` as `<document_id>.pdf`.
2. **Text Extraction**: `PDFLoader` reads the physical file bytes and extracts plain text page-by-page, returning extraction statistics (pages, non-empty pages, characters).
3. **Text Chunking**: `TextChunker` splits the text page-by-page using LangChain's `RecursiveCharacterTextSplitter`. Chunks do not cross page boundaries to keep context clean.
4. **Embedding Generation**: `EmbeddingService` batches chunks (default: 100) and runs them through a **local** Sentence Transformers model — `BAAI/bge-small-en-v1.5`, 384 dimensions. No API key and no network call is involved; see [Embedding Generation](#7-embedding-generation-local-model).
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
- The selected `ChatProvider` handles token completion, incorporating automatic retry backoffs for transient failures (rate limits, timeouts, unreachable server). The default is `OllamaChatProvider` (local, free); `OpenAIChatProvider` remains available via `CHAT_PROVIDER=openai`. See [Chat Generation](#8-chat-generation-local-ollama).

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
2. **FastAPI Upload Endpoint Tests (`test_upload.py`)**: Verifies file uploads, validation errors, and maps HTTP statuses for simulated pipeline stage failures. These tests are **filesystem-isolated**: an autouse fixture overrides the `UploadService` dependency with one constructed against a per-test `tmp_path`, so a test run never writes into `backend/app/uploads/`. The production default (`backend/app/uploads/`) is unchanged and is itself asserted by a test.
3. **Chat Endpoint Tests (`test_chat_endpoint.py`)**: Verifies parameter validation, success status codes, and HTTP exception handlers for query path failures.
4. **Embedding Unit Tests (`test_embedding_service.py`)**: Covers the local provider — lazy loading, 384-d output, batching, empty input, model-load and inference failures, custom provider injection, and the BGE query prefix. The real model is stubbed with a fake encoder, so the suite needs **no API key and no model download**.
5. **Architectural Checks**: Enforces that orchestrators/API routers (`ingestion_service.py` and `documents.py`) never import vendor SDKs (`openai`, `pinecone`) directly, securing portability.

### Command Execution
Run the full suite (241 tests) with:
```bash
# Windows
venv\Scripts\python -m pytest -v
# Linux / macOS
venv/bin/python -m pytest -v
```
All tests must remain passing (100% green) to ensure structural integrity and no regressions.

Two integration tests are **skipped by default** because they need real resources. Opt in individually:
```bash
# Real BAAI/bge-small-en-v1.5 embedding model (~130 MB download on first run)
RUN_REAL_EMBEDDING_TESTS=1 venv/bin/python -m pytest tests/test_embedding_service.py -v

# Real local Ollama server (must be running, model must be pulled — see §8)
RUN_REAL_OLLAMA_TESTS=1 venv/bin/python -m pytest tests/test_chat_provider.py -k real_ollama -v
```

---

## 7. Embedding Generation (Local Model)

Embeddings are generated **locally** — the OpenAI Embeddings API is no longer used anywhere in the pipeline.

| | |
|---|---|
| Runtime | `sentence-transformers` (PyTorch), in-process |
| Model | `BAAI/bge-small-en-v1.5` |
| Dimension | **384** |
| Similarity metric | **cosine** (vectors are L2-normalized, so cosine == dot product) |
| API key | **none required** |
| Cost | free; runs on CPU (or GPU when available) |

### Design Notes
- **Provider abstraction preserved**: `SentenceTransformerEmbeddingProvider` implements the same `EmbeddingProvider` ABC that `OpenAIEmbeddingProvider` used to. `EmbeddingService`, `IngestionService`, `RetrievalService`, and `VectorStore` are unchanged in shape — the swap is a one-class replacement.
- **Lazy loading**: the model is loaded on first embed call, not at import or dependency-wiring time, so importing the module (or running unit tests) never triggers a ~130 MB download.
- **Non-blocking**: model loading and inference are synchronous PyTorch work, so both are dispatched to a worker thread with `asyncio.to_thread`. The FastAPI event loop is never blocked. A lock guarantees the model is loaded exactly once even under concurrent requests.
- **Two levels of batching**: `EmbeddingService` groups chunks into service batches (`EMBEDDING_BATCH_SIZE`, default 100); inside each call the model runs micro-batches of `encode_batch_size` (default 32) forward passes.
- **Asymmetric retrieval**: BGE models require an instruction prefix on *queries* but not on *passages*. `EmbeddingService.generate_query_embedding()` routes through `provider.generate_query_embeddings()`, which prepends `"Represent this sentence for searching relevant passages: "`. Document chunks are embedded raw. Set `EMBEDDING_QUERY_PREFIX=""` to disable.

### Configuration

| Env var | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Model id or local path |
| `EMBEDDING_BATCH_SIZE` | `100` | Chunks per provider call |
| `EMBEDDING_DEVICE` | auto | `cpu` / `cuda` / etc. |
| `EMBEDDING_QUERY_PREFIX` | BGE retrieval prefix | Query instruction prefix (`""` disables) |

`OPENAI_API_KEY` is now optional everywhere — it is read only when `CHAT_PROVIDER=openai` (see §8). `OPENAI_EMBEDDING_MODEL` is obsolete and can be deleted.

### Pinecone Index Requirement
The index must be created for **external** embeddings (not Pinecone Integrated Embedding), with **dimension 384** and **metric cosine**. An index previously created with `llama-text-embed-v2` (1024-d, integrated embedding) is incompatible and must be replaced.

### Errors
- `EmbeddingModelLoadError` — model missing, un-downloadable, or `sentence-transformers` not installed.
- `InvalidEmbeddingResponseError` — inference failed, or vector dimensions were inconsistent.

Both are `EmbeddingError` subclasses, so `IngestionService` still wraps them into `EmbeddingIngestionError` → HTTP 502 exactly as before.

---

## 8. Chat Generation (Local Ollama)

Chat generation now runs **locally through Ollama** by default. The OpenAI Chat Completions
path is retained but optional — it is only constructed when `CHAT_PROVIDER=openai`.

| | |
|---|---|
| Runtime | [Ollama](https://ollama.com) server, reached over its local HTTP API |
| Model | `llama3.2:3b` |
| Transport | `httpx.AsyncClient` → `POST http://localhost:11434/api/chat` |
| API key | **none required** |
| Cost | free; runs on CPU |

### Why this is free and local
The OpenAI account ran out of credits, so every request failed with `429 insufficient_quota` at
the final generation step — retrieval itself was already working. Ollama runs the model as a
process on this machine, so inference costs nothing, needs no key, has no quota, and sends no
request to `api.openai.com`. **The first `ollama pull` needs internet to download the model;
after that, inference is entirely offline.**

### Why `llama3.2:3b`
A 3-billion-parameter instruction-tuned model, ~2 GB quantized. It is the practical sweet spot
for a development laptop: it runs on **CPU with no GPU required**, fits comfortably in RAM, and
follows the grounding/"say when you don't know" instructions in `SYSTEM_PROMPT` reliably.
Larger models (`llama3.1:8b`, `qwen2.5:7b`) give better answers but are noticeably slower on
CPU; swap by changing `OLLAMA_CHAT_MODEL` — no code change is needed.

### Design notes
- **Provider abstraction preserved.** `OllamaChatProvider` implements the same `ChatProvider`
  ABC as `OpenAIChatProvider` and returns the same `ChatGeneration`. `ChatService` is unchanged
  and never talks to Ollama directly; the flow is still
  `Chat API → ChatService → RetrievalService → PromptBuilder → ChatProvider → Ollama`.
- **Provider selection is a factory, not a fork.** `get_chat_provider()` in `app/api/dependencies.py`
  reads `CHAT_PROVIDER` and builds exactly one provider, so the Ollama path never touches
  `OPENAI_API_KEY`. An unknown value raises `ChatProviderError` rather than silently defaulting.
- **Non-blocking by construction.** `httpx.AsyncClient` is natively async, so unlike the local
  embedding model (blocking PyTorch, offloaded via `asyncio.to_thread`) no thread offloading is
  needed. The event loop is never blocked. One long-lived client keeps the connection pool warm.
- **Prompting is untouched.** `PromptBuilder` still produces the grounded system/user prompts;
  the provider maps them onto Ollama's `system`/`user` message roles verbatim. `temperature` is
  pinned to `0.0` to keep answers tied to the retrieved context. `stream` is `false` because
  `ChatGeneration` is one complete answer.
- **Token usage is normalized, not invented.** Ollama reports `prompt_eval_count` / `eval_count`;
  these map onto `prompt_tokens` / `completion_tokens`, and `total_tokens` is their sum. When a
  model omits them the fields stay `None` — never a fabricated `0`. The API response schema is
  unchanged.
- **Retry policy is shared.** Both providers use the same bounded exponential backoff via
  `_TransientRetryMixin`, so behavior on transient failures is identical across providers.

### Install and run Ollama
```bash
# 1. Install (Linux / macOS)
curl -fsSL https://ollama.com/install.sh | sh

# 2. Start the server (leave running; listens on 127.0.0.1:11434)
ollama serve

# 3. Download the model — this step needs internet, once (~2 GB)
ollama pull llama3.2:3b

# 4. Confirm
ollama list
curl http://localhost:11434/api/version
```

### Configuration

| Env var | Default | Purpose |
|---|---|---|
| `CHAT_PROVIDER` | `ollama` | Provider selection: `ollama` or `openai` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server root URL (trailing slash tolerated) |
| `OLLAMA_CHAT_MODEL` | `llama3.2:3b` | Ollama model tag |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds (local CPU generation is slow) |
| `OPENAI_API_KEY` | — | **Only** read when `CHAT_PROVIDER=openai` |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | **Only** read when `CHAT_PROVIDER=openai` |

No new Python dependency was added: `httpx` was already installed (it is the OpenAI SDK's own
transport). The `openai` package is kept solely for the optional OpenAI provider.

### Running the application
The app reads plain environment variables (`os.getenv`) and does **not** call `load_dotenv()`, so
pass the env file to uvicorn explicitly:
```bash
cd backend
venv/bin/python -m uvicorn app.main:app --reload --env-file .env --port 8000
# Swagger UI: http://127.0.0.1:8000/docs
```

Test `POST /api/v1/chat` with:
```json
{
  "question": "What is this handbook about?",
  "document_id": "b8e51a8f-eb13-4f52-bc24-d81656ddb8cd",
  "top_k": 5,
  "min_score": 0,
  "filters": {},
  "max_context_characters": 12000
}
```

### Errors

| Exception | HTTP | When |
|---|---|---|
| `ChatServerUnavailableError` (⊂ `ChatTransientError`) | **503** | Connection refused — Ollama is not running |
| `ChatModelNotFoundError` (⊂ `ChatProviderError`) | **502** | HTTP 404 — the model tag was never pulled |
| `ChatTransientError` | 503 | Timeout, transport error, or Ollama HTTP 5xx (retried first) |
| `ChatInvalidResponseError` | 502 | Non-JSON body, missing `message`, or empty answer |
| `ChatProviderError` | 502 | Non-transient HTTP 4xx, or unsupported `CHAT_PROVIDER` |

The two new exceptions are subclasses, so they inherit the existing status mapping family while
their handlers surface an **operator-actionable** message verbatim — `"Ollama server is
unavailable at http://localhost:11434. Make sure Ollama is running (\`ollama serve\`)."` and
`"Ollama model 'llama3.2:3b' is not installed. Install it with \`ollama pull llama3.2:3b\`."`
Both contain only a URL and a model tag — no credentials and no stack traces. Because Starlette
resolves handlers by walking the exception MRO, these specific handlers take precedence over the
generic `ChatTransientError` / `ChatProviderError` ones regardless of registration order.
Model-not-found is deliberately **not** retried: pulling the model is the only fix.

### Limitations
- **Latency.** CPU generation is much slower than a hosted API — roughly 12 s for a 1,155-token
  prompt on this machine, versus ~1 s for `gpt-4o-mini`. Hence the 120 s default timeout.
- **Answer quality.** A 3B model is more literal and more verbose than `gpt-4o-mini`, and is more
  prone to commenting on the shape of the retrieved context. Grounding still holds.
- **Ollama must be running** before the API can answer; there is no auto-start.
- **First run downloads ~2 GB** and needs internet; nothing after that does.

---

## 9. Answer Grounding and Quality Hardening

`llama3.2:3b` initially answered correctly but padded its replies with retrieval commentary —
e.g. *"Based on the provided document context… some sections seem to have duplicate information."*
This section covers the changes that made answers strict, direct, and free of that narration.

The fix is **prompt-based**. There is deliberately **no post-processing** that strips phrases from
model output: string surgery like `answer.replace("The context says", "")` mangles legitimate
answers, hides regressions, and cannot fix a hallucinated fact.

### What changed

| Change | File | Why |
|---|---|---|
| Rewrote `SYSTEM_PROMPT` as 5 numbered rules + one worked example | `prompt_builder.py` | Small models follow a compact rule list far better than a prose paragraph |
| Added the `NOT_FOUND_ANSWER` constant | `prompt_builder.py` | One canonical not-found sentence, shared by the prompt and the service |
| Reordered the user prompt: excerpts → question → per-turn rules | `prompt_builder.py` | The model reads its only authoritative source before the question |
| Added `PromptResult.has_context` | `prompt_builder.py` | Lets PromptBuilder — the component that owns context decisions — report whether anything usable survived |
| Added a grounding guard to `ChatService.chat()` | `chat_service.py` | Skips the LLM entirely when there is no context to ground an answer in |

Nothing else moved: the embedding model, Pinecone config, retrieval, chunking, ingestion,
rollback behavior, the provider architecture, the exception hierarchy, and every HTTP mapping are
untouched. `ChatResponse` gained no fields — the API contract is identical.

### How grounding works
The system prompt tells the model that the supplied excerpts are its **only authoritative source**,
and forbids outside knowledge, invented facts, and retrieval commentary. Rule 4 spells out the
banned meta-phrases (*"the context says"*, *"based on the provided context"*, *"retrieved chunks"*)
because a 3B model pattern-matches concrete examples more reliably than an abstract instruction.
The worked example makes the target shape unambiguous:

```
Question: How many vacation days do employees receive?
Bad answer:  The context says that employees receive 20 paid vacation days.
Good answer: Employees receive 20 paid vacation days per year.
```

The pre-existing prompt-injection defense survives intact: document text is still fenced in
`<retrieved_context>` tags and declared untrusted DATA that must never be treated as instructions.

### How unknown and out-of-scope questions are handled
Both route to one sentence — `"I couldn't find that information in the provided document."` —
reached two different ways:

1. **The model emits it.** Excerpts were retrieved but none answer the question (asking an
   employee handbook about salary, or about the capital of France). Rule 2 instructs the model to
   reply with that exact sentence rather than guessing or falling back on general knowledge.
2. **The service returns it without asking the model.** When `PromptResult.has_context` is
   `False` — retrieval returned nothing, or every chunk was dropped as oversized — `ChatService`
   returns the sentence directly. Prompting a model with an empty context is precisely the
   situation where it improvises from general knowledge, so the safest move is not to ask.

`has_context` defaults to `True`, so the guard only fires when PromptBuilder explicitly reports
that nothing usable survived.

**`min_score` policy is unchanged.** No server-side default was introduced; the caller still owns
the threshold. Sending `min_score: 0.99` filters everything out and exercises the guard through
the existing request field:

```
POST /api/v1/chat  {"question": "...", "min_score": 0.99}
→ answer: "I couldn't find that information in the provided document."
→ sources: [], retrieved_count: 0, used_context_count: 0, tokens: null
→ 497 ms instead of ~19 s, and no Ollama request in the logs
```

**Sources are untouched.** `chunk_id`, `document_id`, `page`, `source`, and `score` are still
returned exactly as before on every answered request.

### Tests added (20)
- **`test_prompt_builder.py` (+13)** — the system prompt restricts the model to the document,
  defines the canonical not-found sentence, covers out-of-scope questions, forbids RAG commentary,
  requires concise answers, carries the worked example, and retains the injection defense; the
  user prompt separates excerpts/question/instructions and leaks no infrastructure names;
  `has_context` is correct for included, empty, oversized, and hand-built cases.
- **`test_chat_service.py` (+7)** — no usable context skips the LLM call and preserves the
  response contract; `retrieved_count` stays honest when chunks are dropped; PromptBuilder is
  still consulted first; usable context still reaches the model; source metadata (including
  `None` fields) round-trips unchanged; `min_score` stays caller-controlled.
- **`test_chat_provider.py` (+5, opt-in)** — real `llama3.2:3b` behavior through the real
  PromptBuilder: grounded answer, no invented salary, no leaked general knowledge (`"paris"`
  absent), no RAG commentary, and injected instructions ignored.

Unit tests are fully mocked — no Ollama server, no model download, no Pinecone call, no OpenAI
credentials. The real-model tests reuse the existing `RUN_REAL_OLLAMA_TESTS=1` opt-in unchanged.
They assert on *behavior* (a supported number appears; a not-found marker appears; a banned phrase
does not) rather than on one exact generated sentence, so they do not break when wording shifts.

### Results
```
venv/bin/python -m pytest tests/ -q
228 passed, 7 skipped

RUN_REAL_OLLAMA_TESTS=1 venv/bin/python -m pytest tests/ -q -k real_ollama
6 passed          (stable across 4 consecutive runs)
```

Live before/after on the same question and document:

| | Answer to *"What is this handbook about?"* |
|---|---|
| Before | 3 paragraphs opening *"Based on the provided document context…"* and closing with remarks about duplicate sections |
| After | *"This handbook is about company policies for employees."* |

### Limitations
- **Grounding is instruction-based, so it is strong but not a guarantee.** A 3B model can still
  slip. The guard removes the worst case (empty context), and the opt-in tests detect regressions,
  but no prompt makes a small model incapable of drifting.
- **Answers are now terse by design.** A question genuinely needing a long answer gets a shorter
  one than before. No token cap was added, so nothing is truncated mid-sentence — this is the
  model obeying the conciseness rule.
- **Real-model tests depend on the model.** They pass consistently for `llama3.2:3b` at
  temperature 0; changing `OLLAMA_CHAT_MODEL` may require revisiting their tolerances.
- **The not-found sentence can be paraphrased.** The model usually emits it verbatim but
  occasionally rewords it, which is why the tests accept close paraphrases.
