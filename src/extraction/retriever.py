"""
Few-shot retrieval via pgvector.

Production flow:
  1. After successful extraction — store_embedding(document_id, page_text, invoice)
  2. Before extraction on a new doc — retrieve_few_shot(page_text) → list of invoice dicts

Vectors are stored as PostgreSQL vector(768) literals in raw SQL to avoid asyncpg
codec registration complexity. The f-string vector literal is safe because it
contains only float values produced by the embedding API.
"""
from __future__ import annotations

import json
import logging

from langchain_openai import OpenAIEmbeddings
from sqlalchemy import text

from src.core.config import settings
from src.core.db import AsyncSessionFactory
from src.domain.schemas import Invoice

logger = logging.getLogger(__name__)


def make_embedder() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.llm_embedding_model,
        base_url=settings.llm_api_url,
        api_key=settings.llm_api_key,
        check_embedding_ctx_length=False,
        dimensions=settings.embedding_dimensions,
    )


async def embed_text(page_text: str) -> list[float]:
    embedder = make_embedder()
    return await embedder.aembed_query(page_text)


def _vec_literal(v: list[float]) -> str:
    """Format a float list as a pgvector literal string: '[0.1,0.2,...]'."""
    return "[" + ",".join(str(float(x)) for x in v) + "]"


async def store_embedding(
    document_id: str,
    page_text: str,
    invoice: Invoice,
) -> None:
    """Embed page_text and store with the extracted invoice in pgvector."""
    if not page_text.strip():
        logger.debug("store_embedding: empty page_text for %s, skipping", document_id)
        return

    vector = await embed_text(page_text)
    vec_lit = _vec_literal(vector)
    invoice_json = json.dumps(invoice.model_dump(mode="json"))

    async with AsyncSessionFactory() as db:
        await db.execute(
            text(f"""
                INSERT INTO document_embeddings (document_id, embedding, extracted_data)
                VALUES (:doc_id, '{vec_lit}'::vector, :data::jsonb)
            """),
            {"doc_id": str(document_id), "data": invoice_json},
        )
        await db.commit()
    logger.debug("store_embedding: stored for %s", document_id)


async def retrieve_few_shot(
    page_text: str,
    k: int = 3,
    exclude_document_id: str | None = None,
) -> list[dict]:
    """Return up to k extracted invoice dicts most similar to page_text."""
    if not page_text.strip():
        return []

    vector = await embed_text(page_text)
    vec_lit = _vec_literal(vector)

    async with AsyncSessionFactory() as db:
        if exclude_document_id:
            result = await db.execute(
                text(f"""
                    SELECT extracted_data
                    FROM document_embeddings
                    WHERE document_id != :excl
                    ORDER BY embedding <=> '{vec_lit}'::vector
                    LIMIT :k
                """),
                {"excl": str(exclude_document_id), "k": k},
            )
        else:
            result = await db.execute(
                text(f"""
                    SELECT extracted_data
                    FROM document_embeddings
                    ORDER BY embedding <=> '{vec_lit}'::vector
                    LIMIT :k
                """),
                {"k": k},
            )
        rows = result.fetchall()

    return [row[0] for row in rows]
