"""Aggregate and configure all version 1 (v1) API routers.

As the API grows, new endpoints (like search, embeddings, chat) should be registered here.
"""

from fastapi import APIRouter

from app.api.v1.endpoints.auth import router as auth_router
from app.api.v1.endpoints.documents import router as documents_router
from app.api.v1.endpoints.chat import router as chat_router
from app.api.v1.endpoints.guest import router as guest_router

api_router = APIRouter()

# Register routers. Each router declares its own authentication requirements;
# nothing is applied here, so registering the auth router leaves the document
# and chat endpoints exactly as public as they were.
api_router.include_router(auth_router)
api_router.include_router(guest_router)
api_router.include_router(documents_router)
api_router.include_router(chat_router)
