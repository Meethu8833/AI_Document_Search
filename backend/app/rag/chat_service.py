"""Orchestrator for the complete RAG question-answering workflow.

Coordinates RetrievalService, PromptBuilder, and ChatProvider to execute the
RAG pipeline and generate contextual answers to user questions.
"""

import logging
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from app.rag.chat_provider import ChatProvider
from app.rag.prompt_builder import NOT_FOUND_ANSWER, PromptBuilder, PromptRequest
from app.rag.retrieval_service import RetrievalService, RetrievalRequest
from app.utils.exceptions import (
    ChatServiceError,
    EmptyChatQuestionError,
    ChatRetrievalError,
    ChatPromptBuildError,
    ChatProviderError,
    RetrievalError,
    PromptBuilderError,
)

logger = logging.getLogger(__name__)


# =====================================================================
# PYDANTIC SCHEMAS FOR CHAT SERVICE
# =====================================================================

class ChatRequest(BaseModel):
    """Schema representing a user question request to the ChatService."""

    question: str = Field(
        ...,
        description="The natural-language question or query string"
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID constraint to restrict search to a single document"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="The maximum number of relevant chunks to retrieve"
    )
    min_score: Optional[float] = Field(
        default=None,
        description="Optional similarity score threshold to filter out low-relevance results"
    )
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional generic metadata filter dictionary"
    )
    max_context_characters: int = Field(
        default=12000,
        gt=0,
        description="The maximum context length in characters to include in prompt"
    )

    def __init__(self, **data: Any) -> None:
        """Pre-validates question to ensure domain level validation rules are respected."""
        question = data.get("question")
        if question is not None:
            if not isinstance(question, str) or not question.strip():
                raise EmptyChatQuestionError("Question must not be empty or contain only whitespace.")
        else:
            raise EmptyChatQuestionError("Question is required and cannot be empty.")
        super().__init__(**data)


class ChatSource(BaseModel):
    """Schema representing context source information returned in the chat response."""

    chunk_id: str = Field(..., description="The unique identifier of the text chunk")
    document_id: str = Field(..., description="The parent document's unique UUID string")
    page: Optional[int] = Field(default=None, description="The page number from which the chunk was extracted")
    source: Optional[str] = Field(default=None, description="The source identifier (e.g. filename)")
    score: Optional[float] = Field(default=None, description="The similarity search score")


class ChatResponse(BaseModel):
    """Schema representing the completed response from the RAG chat service."""

    answer: str = Field(..., description="The generated textual answer")
    sources: List[ChatSource] = Field(..., description="List of sources used/cited in the context")
    document_id: Optional[str] = Field(default=None, description="The document ID used for filtering if supplied")
    retrieved_count: int = Field(..., description="Total number of chunks returned by RetrievalService")
    used_context_count: int = Field(..., description="Total number of chunks actually built into prompt context")
    model: str = Field(..., description="The exact chat model name used by ChatProvider")
    latency_ms: float = Field(..., description="Total elapsed processing time in milliseconds")
    
    # Optional token usage fields
    prompt_tokens: Optional[int] = Field(default=None, description="Token usage of the prompt request")
    completion_tokens: Optional[int] = Field(default=None, description="Token usage of the response completion")
    total_tokens: Optional[int] = Field(default=None, description="Total tokens consumed")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "FastAPI is a modern, fast (high-performance) web framework for building APIs with Python.",
                "sources": [
                    {
                        "chunk_id": "chunk_0",
                        "document_id": "4ef0f56b-acde-4f11-b8de-acde48001122",
                        "page": 1,
                        "source": "fastapi_manual.pdf",
                        "score": 0.895
                    }
                ],
                "document_id": "4ef0f56b-acde-4f11-b8de-acde48001122",
                "retrieved_count": 1,
                "used_context_count": 1,
                "model": "llama3.2:3b",
                "latency_ms": 1450.5,
                "prompt_tokens": 120,
                "completion_tokens": 45,
                "total_tokens": 165
            }
        }
    )


# =====================================================================
# CORE CHAT SERVICE
# =====================================================================

class ChatService:
    """Orchestrator coordinates RetrievalService, PromptBuilder, and ChatProvider.

    Ensures clean application-level boundaries and is decoupled from any
    concrete vector database or LLM SDK APIs.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        prompt_builder: PromptBuilder,
        chat_provider: ChatProvider,
    ) -> None:
        """Initializes the ChatService with required dependency abstractions.

        Args:
            retrieval_service: Service responsible for semantic retrieval.
            prompt_builder: Service responsible for structuring grounded prompts.
            chat_provider: Abstraction responsible for calling the LLM.
        """
        self.retrieval_service = retrieval_service
        self.prompt_builder = prompt_builder
        self.chat_provider = chat_provider

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Executes the complete RAG chatbot pipeline.

        Args:
            request: Structured ChatRequest containing the user's query and parameters.

        Returns:
            ChatResponse: The generated answer, source citations, and pipeline metrics.

        Raises:
            EmptyChatQuestionError: If the question is empty or whitespace-only.
            ChatRetrievalError: If the RetrievalService throws a RetrievalError.
            ChatPromptBuildError: If PromptBuilder fails.
            ChatProviderError: If ChatProvider fails (or one of its transient/auth subclasses).
        """
        overall_start = time.perf_counter()

        logger.info(
            "Chat request started | top_k=%d | document_id=%s | max_context_chars=%d",
            request.top_k,
            request.document_id or "None",
            request.max_context_characters
        )

        # 1. Retrieval Phase
        retrieval_start = time.perf_counter()
        try:
            retrieval_request = RetrievalRequest(
                question=request.question,
                top_k=request.top_k,
                document_id=request.document_id,
                min_score=request.min_score,
                filters=request.filters
            )
            retrieval_result = await self.retrieval_service.retrieve(retrieval_request)
        except RetrievalError as err:
            logger.error("Retrieval phase failed in ChatService: %s", str(err))
            raise ChatRetrievalError(f"Retrieval step failed: {str(err)}") from err
        retrieval_latency = (time.perf_counter() - retrieval_start) * 1000.0

        # 2. Prompt Building Phase
        prompt_start = time.perf_counter()
        try:
            prompt_request = PromptRequest(
                question=request.question,
                retrieved_results=retrieval_result.results,
                max_context_characters=request.max_context_characters,
                include_scores=True,
                include_source_metadata=True
            )
            prompt_result = self.prompt_builder.build_prompt(prompt_request)
        except PromptBuilderError as err:
            logger.error("Prompt building phase failed in ChatService: %s", str(err))
            raise ChatPromptBuildError(f"Prompt build step failed: {str(err)}") from err
        prompt_latency = (time.perf_counter() - prompt_start) * 1000.0

        # 2b. Grounding guard: with no document excerpt in the context there is nothing
        # for the model to ground an answer in, and asking it anyway invites an answer
        # from general knowledge. Return the canonical not-found answer directly instead.
        if not prompt_result.has_context:
            overall_latency = (time.perf_counter() - overall_start) * 1000.0
            logger.info(
                "Chat request answered without LLM call: no usable document context | "
                "retrieved_count=%d | document_id=%s | "
                "latency_ms=%.2f (retrieval_ms=%.2f, prompt_ms=%.2f)",
                retrieval_result.result_count,
                request.document_id or "None",
                overall_latency,
                retrieval_latency,
                prompt_latency
            )
            return ChatResponse(
                answer=NOT_FOUND_ANSWER,
                sources=[],
                document_id=request.document_id,
                retrieved_count=retrieval_result.result_count,
                used_context_count=0,
                model=self.chat_provider.model_name,
                latency_ms=overall_latency,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None
            )

        # 3. LLM Generation Phase
        llm_start = time.perf_counter()
        # ChatProviderError or subclasses (e.g. ChatAuthenticationError, etc.) are allowed to propagate
        generation = await self.chat_provider.generate(
            system_prompt=prompt_result.system_prompt,
            user_prompt=prompt_result.user_prompt
        )
        llm_latency = (time.perf_counter() - llm_start) * 1000.0

        # 4. Assemble response and metrics
        overall_latency = (time.perf_counter() - overall_start) * 1000.0

        chat_sources = [
            ChatSource(
                chunk_id=src.chunk_id,
                document_id=src.document_id,
                page=src.page,
                source=src.source,
                score=src.score
            )
            for src in prompt_result.sources
        ]

        logger.info(
            "Chat request completed successfully | retrieved_count=%d | "
            "used_count=%d | model=%s | truncated=%s | "
            "latency_ms=%.2f (retrieval_ms=%.2f, prompt_ms=%.2f, llm_ms=%.2f)",
            retrieval_result.result_count,
            prompt_result.source_count,
            generation.model,
            str(prompt_result.truncated),
            overall_latency,
            retrieval_latency,
            prompt_latency,
            llm_latency
        )

        return ChatResponse(
            answer=generation.answer,
            sources=chat_sources,
            document_id=request.document_id,
            retrieved_count=retrieval_result.result_count,
            used_context_count=prompt_result.source_count,
            model=generation.model,
            latency_ms=overall_latency,
            prompt_tokens=generation.prompt_tokens,
            completion_tokens=generation.completion_tokens,
            total_tokens=generation.total_tokens
        )
