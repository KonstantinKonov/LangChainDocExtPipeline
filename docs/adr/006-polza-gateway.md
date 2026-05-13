# ADR-006: polza.ai as unified LLM gateway

**Status:** Accepted  
**Date:** 2026-05-13

## Context

The pipeline uses two model tiers: a cheap/fast model for the majority of documents and an expensive/accurate model for fallback. We needed to decide how to manage access to multiple LLM providers (Google Gemini, Anthropic Claude, etc.).

## Decision

Route all LLM traffic through **polza.ai**, an OpenAI-compatible gateway that proxies to multiple underlying providers. Use `langchain-openai`'s `ChatOpenAI` with a custom `base_url`.

## Rationale

**Single API key, single client.** With direct provider SDKs, the cheap model (Gemini Flash Lite) uses `langchain-google-genai` and the expensive model (Claude Sonnet) uses `langchain-anthropic`. Each has different auth, rate-limit headers, and error shapes. With polza.ai, both use `ChatOpenAI` with `base_url=https://polza.ai/api/v1`:

```python
def make_llm(model: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=settings.llm_api_url,
        api_key=settings.llm_api_key,
        temperature=0,
    )
```

**Switching models requires only an env var change.** `LLM_CHEAP_MODEL=google/gemini-3.1-flash-lite` → `LLM_CHEAP_MODEL=qwen/qwen3.6-flash` — no code changes, no new SDK imports.

**LangSmith compatibility.** `langchain-openai` integration emits structured traces to LangSmith including token counts and model names. Provider-specific SDKs have varying LangSmith support quality.

**Cost tracking.** polza.ai returns `usage` fields in OpenAI format. `src/observability/callbacks.py` reads `response.usage_metadata` and records tokens + cost per document in the `documents` table.

**Trade-off.** polza.ai is an intermediary — it adds a network hop and is a single point of failure. For a portfolio project this is acceptable. In production, rate-limit quotas and SLA guarantees from the gateway provider would need evaluation.

## Consequences

- `src/core/config.py` exposes `llm_api_url`, `llm_api_key`, `llm_cheap_model` — all configurable via `.env`.
- Model IDs are never hardcoded in source; they live entirely in configuration.
- Adding a new model tier (e.g., a mid-tier for medium complexity documents) requires only a new env var and a new `make_llm()` call.
- `langchain-google-genai` and `langchain-anthropic` are not in `pyproject.toml` — only `langchain-openai`.
