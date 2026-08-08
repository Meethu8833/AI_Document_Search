"""create users table

The first migration in the project: it introduces the authentication schema and
nothing else. No existing structure is touched — the document catalog is an
on-disk JSON store and the embeddings live in Pinecone, so neither has a table
here to alter or drop.

Fully reversible. ``downgrade`` drops only what ``upgrade`` created.

Revision ID: e6e0860010b4
Revises:
Create Date: 2026-08-08 18:15:24.857203

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e6e0860010b4'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the users table and its unique email index."""
    op.create_table(
        'users',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('email', sa.String(length=320), nullable=False),
        # Holds an Argon2id encoded hash only. The plaintext password is never
        # written to this or any other column.
        sa.Column('password_hash', sa.String(length=255), nullable=False),
        sa.Column('is_active', sa.Boolean(), server_default='true', nullable=False),
        # `timezone=True` maps to TIMESTAMPTZ, and the defaults are applied by
        # the database rather than the application, so rows written outside the
        # ORM are stamped consistently.
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    # A single unique index serves both duties: it enforces one account per
    # normalized address, and it is the structure every login and registration
    # lookup reads.
    op.create_index(op.f('ix_users_email'), 'users', ['email'], unique=True)


def downgrade() -> None:
    """Drop the users table and its index."""
    op.drop_index(op.f('ix_users_email'), table_name='users')
    op.drop_table('users')
