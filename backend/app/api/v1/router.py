"""Aggregate and configure all version 1 (v1) API routers.

As the API grows, new endpoints (like search, embeddings, chat) should be registered here.
"""

from fastapi import APIRouter

from app.api.v1.endpoints.documents import router as documents_router
from app.api.v1.endpoints.chat import router as chat_router

api_router = APIRouter()

# Register routers
api_router.include_router(documents_router)
api_router.include_router(chat_router)
