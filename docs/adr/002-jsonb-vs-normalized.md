# ADR-002: JSONB column over normalized tables (initially)

**Status:** Accepted  
**Date:** 2026-05-13

## Context

Extracted invoice data has a nested structure: a header, a variable-length list of line items, and totals. We needed to decide how to store this in Postgres from day one.

## Decision

Store the full extraction result as a **`jsonb` column** (`extracted_data`) on the `documents` table. Do not normalize into `extracted_invoices` + `extracted_line_items` tables until the schema stabilizes.

## Rationale

**Schema instability is the main risk.** During development, field names, types, and nesting change with every iteration of the Pydantic models and prompt. A normalized schema would require an Alembic migration for every such change — turning exploration into churn.

**JSONB is still queryable.** Postgres JSONB supports path operators (`->>`, `#>>`) and GIN indexes, so we can filter or aggregate on specific fields without a schema change:

```sql
SELECT extracted_data->>'header'->>'invoice_number'
FROM documents WHERE status = 'success';
```

**Pydantic round-trips cleanly.** `invoice.model_dump(mode="json")` → JSONB → `Invoice.model_validate(row["extracted_data"])` with no mapping layer.

**The migration path is defined.** Once the schema is stable (post-eval iteration), we'll add `extracted_invoices` and `extracted_line_items` tables and backfill from `extracted_data`. The JSONB column stays as an audit trail.

## Consequences

- `documents.extracted_data jsonb` holds the full `Invoice` dump.
- No ORM models for header/line-items at this stage.
- Alembic migrations are lean — schema changes only require updating Pydantic models and the single `jsonb` column holds whatever shape the code produces.
- Complex aggregation queries (e.g., "total VAT across all invoices this month") require JSON path expressions, which are more verbose than SQL on normalized tables. This is acceptable while the data model is in flux.
