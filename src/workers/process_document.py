import logging
import time

from sqlalchemy import update

from src.core.config import settings
from src.core.db import AsyncSessionFactory
from src.core.storage import download_file
from src.domain.models import Document
from src.domain.schemas import DocumentStatus, DocumentType, Invoice
from src.extraction.chain import build_extraction_chain, make_llm
from src.extraction.classifier import build_classifier_chain
from src.extraction.loaders import pdf_first_page_text, pdf_to_base64_images
from src.extraction.retriever import retrieve_few_shot, store_embedding
from src.extraction.validators import validate_invoice
from src.observability.callbacks import TokenUsageCallback
from src.observability.langsmith import get_run_config

logger = logging.getLogger(__name__)


async def process_document(ctx: dict, document_id: str) -> None:
    logger.info(f"Processing document {document_id}")
    start = time.monotonic()

    async with AsyncSessionFactory() as db:
        result = await db.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(status=DocumentStatus.PROCESSING)
            .returning(Document.storage_path)
        )
        await db.commit()
        row = result.fetchone()

    if row is None:
        logger.error(f"Document {document_id} not found in DB")
        return

    storage_path: str = row[0]

    # Single callback instance accumulates tokens across classify + extract calls.
    token_cb = TokenUsageCallback()
    run_cfg = get_run_config(document_id, callbacks=[token_cb])

    try:
        pdf_bytes = download_file(storage_path)
        images = pdf_to_base64_images(pdf_bytes)
        first_page_text = pdf_first_page_text(pdf_bytes)
        logger.info(f"Document {document_id}: {len(images)} page(s)")

        cheap_llm = make_llm(settings.llm_cheap_model)

        # 1. Classify
        classifier = build_classifier_chain(cheap_llm)
        classification = await classifier.ainvoke({"images": images}, config=run_cfg)
        doc_type = classification.document_type
        logger.info(f"Document {document_id}: classified as {doc_type}")

        if doc_type == DocumentType.OTHER:
            await _save(
                document_id, DocumentStatus.NEEDS_REVIEW, doc_type, start,
                token_cb=token_cb,
                error_message="Document is not an invoice or receipt",
            )
            return

        # 2. Retrieve few-shot examples from pgvector
        examples: list[dict] = []
        try:
            examples = await retrieve_few_shot(
                first_page_text, k=3, exclude_document_id=document_id
            )
            if examples:
                logger.info(f"Document {document_id}: {len(examples)} few-shot example(s) retrieved")
        except Exception as exc:
            logger.warning(f"Document {document_id}: few-shot retrieval failed — {exc}")

        # 3. Extract
        try:
            chain = build_extraction_chain()
            invoice: Invoice = await chain.ainvoke(
                {"images": images, "examples": examples}, config=run_cfg
            )
        except Exception as exc:
            logger.warning(f"Document {document_id}: extraction failed — {exc}")
            await _save(
                document_id, DocumentStatus.NEEDS_REVIEW, doc_type, start,
                token_cb=token_cb,
                error_message=f"Extraction failed: {exc}",
            )
            return

        logger.info(
            f"Document {document_id}: extraction done, "
            f"invoice_number={invoice.header.invoice_number!r}"
        )

        # 4. Validate
        invoice = validate_invoice(invoice)
        status = (
            DocumentStatus.NEEDS_REVIEW if invoice.needs_review_reasons
            else DocumentStatus.SUCCESS
        )
        if invoice.needs_review_reasons:
            logger.warning(
                f"Document {document_id}: needs review — {invoice.needs_review_reasons}"
            )

        await _save(document_id, status, doc_type, start, token_cb=token_cb, invoice=invoice)
        logger.info(
            f"Document {document_id}: {status}, confidence={invoice.confidence}, "
            f"tokens={token_cb.total_tokens}, cost=${token_cb.cost_usd:.5f}"
        )

        # 5. Store embedding for future few-shot retrieval (best-effort, non-blocking)
        if status == DocumentStatus.SUCCESS:
            try:
                await store_embedding(document_id, first_page_text, invoice)
            except Exception as exc:
                logger.warning(f"Document {document_id}: failed to store embedding — {exc}")

    except Exception as exc:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.exception(f"Document {document_id} failed: {exc}")
        async with AsyncSessionFactory() as db:
            await db.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(
                    status=DocumentStatus.FAILED,
                    error_message=str(exc),
                    processing_time_ms=elapsed_ms,
                    tokens_used=token_cb.total_tokens or None,
                    cost_usd=token_cb.cost_usd or None,
                    model_used=token_cb.model_name or settings.llm_cheap_model,
                )
            )
            await db.commit()


async def _save(
    document_id: str,
    status: DocumentStatus,
    doc_type: DocumentType,
    start: float,
    *,
    token_cb: TokenUsageCallback,
    invoice: Invoice | None = None,
    error_message: str | None = None,
) -> None:
    elapsed_ms = int((time.monotonic() - start) * 1000)
    async with AsyncSessionFactory() as db:
        await db.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                status=status,
                document_type=doc_type,
                extracted_data=invoice.model_dump(mode="json") if invoice else None,
                error_message=error_message,
                processing_time_ms=elapsed_ms,
                tokens_used=token_cb.total_tokens or None,
                cost_usd=token_cb.cost_usd or None,
                model_used=token_cb.model_name or settings.llm_cheap_model,
            )
        )
        await db.commit()
