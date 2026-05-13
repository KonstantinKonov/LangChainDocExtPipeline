"""
CLI cost / latency report for the last N processed documents.

Usage:
    python -m src.observability.report
    python -m src.observability.report --limit 50
"""

import argparse
import asyncio
from datetime import datetime

from sqlalchemy import select

from src.core.db import AsyncSessionFactory
from src.domain.models import Document


def _percentile(data: list[float], p: int) -> str:
    if not data:
        return "–"
    s = sorted(data)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    val = s[lo] + (s[hi] - s[lo]) * (k - lo)
    return f"{val:.0f}"


def _pct(n: int, total: int) -> str:
    return f"{n / total * 100:.1f}%" if total else "–"


async def _generate(limit: int) -> None:
    async with AsyncSessionFactory() as db:
        result = await db.execute(
            select(Document)
            .where(Document.status.in_(["success", "needs_review", "failed"]))
            .order_by(Document.created_at.desc())
            .limit(limit)
        )
        docs = result.scalars().all()

    if not docs:
        print("No processed documents found.")
        return

    total = len(docs)
    by_status: dict[str, int] = {}
    for d in docs:
        by_status[d.status] = by_status.get(d.status, 0) + 1

    latencies = [d.processing_time_ms for d in docs if d.processing_time_ms]
    costs = [d.cost_usd for d in docs if d.cost_usd]
    model_counts: dict[str, int] = {}
    for d in docs:
        if d.model_used:
            model_counts[d.model_used] = model_counts.get(d.model_used, 0) + 1

    lines: list[str] = [
        f"# Extraction Report — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"\nLast **{total}** documents.\n",
        "## Status",
        "| Status | Count | % |",
        "|---|---|---|",
    ]
    for status in ("success", "needs_review", "failed"):
        n = by_status.get(status, 0)
        lines.append(f"| {status} | {n} | {_pct(n, total)} |")

    lines += [
        "",
        "## Latency",
        "| p50 | p95 | p99 |",
        "|---|---|---|",
        f"| {_percentile(latencies, 50)} ms | {_percentile(latencies, 95)} ms | {_percentile(latencies, 99)} ms |",
        "",
        "## Cost",
    ]

    if costs:
        avg = sum(costs) / len(costs)
        total_cost = sum(costs)
        lines += [
            f"- Avg per document: **${avg:.5f}**",
            f"- Total ({len(costs)} docs with cost data): **${total_cost:.4f}**",
        ]
    else:
        lines.append("No cost data yet — tokens not captured or all runs used cached responses.")

    lines += ["", "## Model usage"]
    for model, count in sorted(model_counts.items(), key=lambda x: -x[1]):
        lines.append(f"- `{model}`: {count} ({_pct(count, total)})")

    # Cheap vs expensive split (cheap = anything without "sonnet"/"opus"/"pro")
    cheap_models = {m for m in model_counts if not any(k in m for k in ("sonnet", "opus", "pro", "flash-001"))}
    cheap_count = sum(model_counts[m] for m in cheap_models)
    expensive_count = total - cheap_count
    lines += [
        "",
        "## Cheap vs expensive model",
        f"- Cheap model: **{cheap_count}** ({_pct(cheap_count, total)})",
        f"- Expensive model / unknown: **{expensive_count}** ({_pct(expensive_count, total)})",
    ]

    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extraction cost/latency report")
    parser.add_argument("--limit", type=int, default=100, help="Number of recent documents to include")
    args = parser.parse_args()
    asyncio.run(_generate(args.limit))


if __name__ == "__main__":
    main()
