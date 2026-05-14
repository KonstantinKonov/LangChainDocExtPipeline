# LangChain Doc Extraction Pipeline

Pipeline for extracting structured data from PDF docs

**Stack:** FastAPI · arq · LangChain LCEL · Postgres/pgvector · MinIO · Redis · Docker  
**LLM:** Any lightweight multimodal, I tested with`google/gemini-3.1-flash-lite`

## Eval metrics

Dataset: [Voxel51 high-quality-invoice-images-for-ocr](https://huggingface.co/datasets/Voxel51/high-quality-invoice-images-for-ocr) — 1 489 synthetic annotated invoices (English, JPEG → PDF).

> Baseline on CORD receipts dataset available in `evals/reports/baseline.json`.

| Field | F1 |
|---|---|
| header / invoice_number | — |
| header / issue_date | — |
| header / seller_name | — |
| header / buyer_name | — |
| line_items / description | — |
| line_items / quantity | — |
| line_items / unit_price | — |
| line_items / amount | — |
| totals / subtotal | — |
| totals / vat_total | — |
| totals / grand_total | — |
| **Macro F1** | **—** |

_Run `python scripts/prepare_voxel51_dataset.py` then `python -m evals.run_eval` to populate._

Prepare dataset: `python scripts/prepare_voxel51_dataset.py [--limit N]`  
Run evals: `python -m evals.run_eval` — uses `.eval_cache.json`, ~1 min per 20 docs.

## Architecture

![](./pics/image.png)

### LangChain extraction chain

```python
# src/extraction/chain.py
RunnableParallel(
    header    = prompt | llm.with_structured_output(InvoiceHeader),
    line_items= prompt | llm.with_structured_output(_LineItemsWrapper),
    totals    = prompt | llm.with_structured_output(InvoiceTotals),
) | RunnableLambda(merge_into_invoice)
```

Three focused prompts run concurrently (different few-shot examples per section).  
`with_structured_output` handles JSON schema enforcement and auto-retry on malformed output.

### Document processing flow

1. **Classify** — cheap multimodal LLM decides `invoice | receipt | other`. Non-invoices → `needs_review`.
2. **Retrieve** — pgvector cosine search returns 3 similar previously-processed docs as few-shot examples.
3. **Extract** — `RunnableParallel` runs header / line-items / totals extraction concurrently.
4. **Validate** — deterministic checks: `sum(line_items) ≈ subtotal`, `subtotal + vat ≈ grand_total`, INN checksum, date sanity.
5. **Persist** — `extracted_data jsonb` + status (`success | needs_review | failed`) + token cost.
6. **Embed** — on success, first-page text embedded → pgvector for future few-shot retrieval.

## Quick start

```bash
cp .env.example .env          # add LLM_API_KEY and LangSmith API_KEY
docker-compose up -d --build
docker-compose exec api alembic upgrade head

# upload an invoice
curl -F "file=@invoice.pdf" http://localhost:8000/documents
# → {"document_id": "abc123", "status": "queued"}

# poll result
curl http://localhost:8000/documents/abc123
# → {"status": "success", "extracted_data": {...}}
```

## Run evals

```bash
pip install -e ".[dev]"
export LLM_API_KEY=...
python -m evals.run_eval           # 20 docs, uses .eval_cache.json
python -m evals.run_eval --limit 5 # quick smoke test
python -m evals.run_eval --baseline # save result as new baseline
```

CI runs evals on every PR via [`.github/workflows/eval.yml`](.github/workflows/eval.yml) and posts a metric table as a PR comment.

## Key files

| File | Purpose |
|---|---|
| [`src/extraction/chain.py`](src/extraction/chain.py) | LCEL chain with `RunnableParallel` |
| [`src/extraction/prompts.py`](src/extraction/prompts.py) | Multimodal prompts (images as `image_url`) |
| [`src/extraction/validators.py`](src/extraction/validators.py) | Business rules: totals check, INN checksum, date range |
| [`src/extraction/retriever.py`](src/extraction/retriever.py) | pgvector few-shot retrieval |
| [`src/extraction/classifier.py`](src/extraction/classifier.py) | Document type classifier |
| [`src/workers/process_document.py`](src/workers/process_document.py) | End-to-end worker orchestration |
| [`src/observability/callbacks.py`](src/observability/callbacks.py) | Token usage + cost tracking |
| [`evals/metrics.py`](evals/metrics.py) | F1, fuzzy match, Hungarian matching for line items |
| [`evals/run_eval.py`](evals/run_eval.py) | Eval runner with LLM response caching |

## Architecture Decision Record

See [`docs/adr/`](docs/adr/) for the full rationale behind key choices:

- [ADR-001](docs/adr/001-arq-vs-celery.md) — arq over Celery as task queue
- [ADR-002](docs/adr/002-jsonb-vs-normalized.md) — JSONB column over normalized tables (initially)
- [ADR-003](docs/adr/003-lcel-vs-langgraph.md) — LangChain LCEL over LangGraph
- [ADR-004](docs/adr/004-runnable-parallel.md) — `RunnableParallel` for section extraction
- [ADR-005](docs/adr/005-multimodal-vs-ocr.md) — Multimodal LLM over local OCR stack
- [ADR-006](docs/adr/006-polza-gateway.md) — polza.ai as unified LLM gateway

## Project layout

```
src/
├── api/                  # FastAPI routes + dependencies
├── core/                 # config, db, storage, queue
├── domain/               # Pydantic schemas + SQLAlchemy models
├── extraction/           # chain, prompts, validators, retriever, classifier
├── workers/              # arq worker entry point + task
└── observability/        # LangSmith tracing + token callbacks
evals/
├── metrics.py            # F1, fuzzy, Hungarian
├── run_eval.py           # CLI runner
└── reports/              # timestamped JSON + Markdown reports
docs/adr/                 # Architecture Decision Records
```

## Roadmap

- Human-in-the-loop review UI for `needs_review` documents (just tag in the DB, not a classical LangGraph HIL)
- Header fields (invoice number, dates, seller) — need a richer labeled dataset beyond CORD receipts
- CORD dataset has errors in labelled data, so actual precision is higher
