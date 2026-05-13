"""add document_embeddings table with pgvector

Revision ID: 002
Revises: 001
Create Date: 2026-05-13
"""
from typing import Sequence, Union

from alembic import op

revision: str = "002"
down_revision: Union[str, None] = "001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE document_embeddings (
            id          UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
            document_id UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            embedding   vector(768) NOT NULL,
            extracted_data JSONB   NOT NULL,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    # HNSW index for cosine similarity — works well for small-to-medium collections
    op.execute("""
        CREATE INDEX ON document_embeddings
        USING hnsw (embedding vector_cosine_ops)
    """)
    op.execute("CREATE INDEX ON document_embeddings (document_id)")


def downgrade() -> None:
    op.execute("DROP TABLE document_embeddings")
