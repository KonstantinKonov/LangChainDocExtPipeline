# ADR-001: arq over Celery as task queue

**Status:** Accepted  
**Date:** 2026-05-13

## Context

The pipeline processes documents asynchronously: the API receives a PDF upload, persists it to MinIO, and enqueues a `process_document` task. A worker picks it up, calls the LLM, and writes results back to Postgres. We needed a task queue that fits a FastAPI + asyncio codebase.

## Decision

Use **arq** (Async Redis Queue) instead of Celery.

## Rationale

| Criterion | arq | Celery |
|---|---|---|
| Async-native | Yes — tasks are `async def` | No — requires gevent or separate async bridge |
| Broker setup | Redis only (already in stack) | Redis or RabbitMQ (extra complexity) |
| Worker startup | `python -m src.workers.main` | `celery worker -A ...` + separate beat process |
| Dependencies | Single lightweight package | celery + kombu + billiard + optional extras |
| Result backend | Stored in Redis via arq protocol | Separate backend config (Redis/DB) |
| Monitoring | Basic Redis introspection | Flower (extra service) |

The LLM calls inside `process_document` are all `async` (`chain.ainvoke`, `db.execute`). Celery would force us to wrap them in `asyncio.run()` or use the gevent pool — both add friction and obscure tracebacks. arq workers are plain coroutines, so `await` just works.

The trade-off: Celery has a larger ecosystem (beat scheduler, canvas primitives, mature monitoring). For a single task type without complex dependencies or recurring schedules, that ecosystem is overhead, not value.

## Consequences

- `src/workers/main.py` registers tasks in an arq `WorkerSettings` dict.
- The worker is started with `python -m src.workers.main` — same Dockerfile, different command.
- No separate broker/result-backend config: Redis handles both.
- If the project grows to need periodic tasks (e.g., nightly re-eval), arq's `cron` decorator covers it without adding Celery Beat.
