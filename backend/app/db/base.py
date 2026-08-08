"""Declarative base for the persistent (SQL) side of the application.

Only authentication is persisted in SQL today. The document catalog remains an
on-disk JSON store and the embeddings remain in Pinecone; neither is mapped
here and neither is affected by anything in this package.

Alembic autogenerates against :attr:`Base.metadata`, so any future model must be
imported in ``alembic/env.py`` to be visible to a migration.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
