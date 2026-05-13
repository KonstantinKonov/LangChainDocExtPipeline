# ADR-004: RunnableParallel for section extraction

**Status:** Accepted  
**Date:** 2026-05-13

## Context

An invoice has three logical sections with different structure: **header** (metadata, IDs, parties), **line items** (variable-length table), and **totals** (three numeric fields). We had to decide whether to extract all fields in a single LLM call or in separate calls.

## Decision

Use **`RunnableParallel`** to run three concurrent LLM calls, each targeting one section with its own Pydantic schema.

```python
RunnableParallel(
    header    = build_header_prompt    | llm.with_structured_output(InvoiceHeader),
    line_items= build_line_items_prompt| llm.with_structured_output(_LineItemsWrapper),
    totals    = build_totals_prompt    | llm.with_structured_output(InvoiceTotals),
)
```

## Rationale

**Schema complexity.** A single prompt containing `InvoiceHeader` + `list[LineItem]` + `InvoiceTotals` produces a deeply nested JSON schema. Models hallucinate structural elements more often when the target schema is large. Three focused schemas each have ≤ 8 fields.

**Different few-shot needs.** Header extraction benefits from examples of varied party names and INN formats. Line items need examples with different quantity/price representations (e.g., `"1 × 24000"` vs `"qty:1 price:24000"`). Totals need examples of documents that print subtotal before or after VAT. Separate prompts let us tailor examples per section.

**Parallelism is free.** LCEL's `RunnableParallel` launches all branches concurrently using `asyncio.gather` under the hood. Three IO-bound LLM calls in parallel have the same wall-clock time as one. The extra cost is ~2× the token count for prompt overhead — measured as acceptable.

**`with_structured_output` retry scope.** When structured output fails (model returns malformed JSON), the retry applies to one focused call, not the entire large prompt. A line-items retry doesn't re-run header extraction.

## Consequences

- Three API calls per document instead of one — increases cost by ~30% vs a single large call on average. Justified by accuracy gain on line items (the hardest section).
- `src/extraction/prompts.py` maintains three separate prompt builders.
- `_LineItemsWrapper(items: list[LineItem])` is needed because `with_structured_output` cannot return a bare `list` — it requires a `BaseModel` at the top level.
- Totals validation (cross-checking `sum(line_items) == subtotal`) happens in `validators.py` after merge, not inside any single extraction call.
