"""
Eval runner for the CORD golden set.

Usage:
    python -m evals.run_eval [--limit N] [--concurrency N] [--baseline] [--no-cache] [--few-shot]

    --limit N        process only first N documents (quick smoke-test)
    --concurrency N  max parallel LLM calls (default: 5)
    --baseline       save result as evals/reports/baseline.json
    --no-cache       ignore doc-level extraction cache, re-run all LLM calls
    --few-shot       enable few-shot retrieval (leave-one-out from cached extractions)

Document-level JSON cache lives at evals/.eval_cache.json.
Each entry key: "{doc_id}" (no few-shot) or "{doc_id}:few_shot".
Cache survives restarts and is immune to LLM serialization issues.

Embedding cache for few-shot mode lives at evals/.embedding_cache.json.
Each entry: {doc_id: [float, ...]}.

Outputs:
    evals/reports/{timestamp}.json   full per-document results + aggregated metrics
    prints markdown summary to stdout
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.domain.schemas import Invoice
from src.extraction.chain import build_extraction_chain
from src.extraction.loaders import pdf_first_page_text, pdf_to_base64_images
from src.extraction.retriever import embed_text
from src.extraction.validators import validate_invoice
from evals.metrics import aggregate

VOXEL51_DIR = Path(__file__).parent.parent / "data" / "voxel51"
REPORTS_DIR = Path(__file__).parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)
CACHE_FILE = Path(__file__).parent / ".eval_cache.json"
EMBEDDING_CACHE_FILE = Path(__file__).parent / ".embedding_cache.json"


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _load_doc_cache() -> dict:
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    return {}


def _save_doc_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, indent=2, default=str))


def _load_embedding_cache() -> dict:
    if EMBEDDING_CACHE_FILE.exists():
        return json.loads(EMBEDDING_CACHE_FILE.read_text())
    return {}


def _save_embedding_cache(cache: dict) -> None:
    EMBEDDING_CACHE_FILE.write_text(json.dumps(cache, indent=2, default=str))


# ---------------------------------------------------------------------------
# In-memory few-shot store (cosine similarity over pre-computed embeddings)
# ---------------------------------------------------------------------------

class InMemoryEmbeddingStore:
    """Stores (doc_id, embedding, invoice_dict) tuples; retrieves by cosine similarity."""

    def __init__(self) -> None:
        self._entries: list[tuple[str, list[float], dict]] = []

    def store(self, doc_id: str, embedding: list[float], invoice_dict: dict) -> None:
        self._entries.append((doc_id, embedding, invoice_dict))

    def retrieve(
        self, embedding: list[float], k: int = 3, exclude_id: str | None = None
    ) -> list[dict]:
        if not self._entries:
            return []
        q = np.array(embedding, dtype=np.float32)
        q_norm_val = np.linalg.norm(q)
        if q_norm_val < 1e-10:
            return []
        q_unit = q / q_norm_val

        scored: list[tuple[float, dict]] = []
        for did, emb, inv in self._entries:
            if exclude_id and did == exclude_id:
                continue
            e = np.array(emb, dtype=np.float32)
            e_norm_val = np.linalg.norm(e)
            if e_norm_val < 1e-10:
                continue
            sim = float(np.dot(q_unit, e / e_norm_val))
            scored.append((sim, inv))

        scored.sort(key=lambda x: -x[0])
        return [inv for _, inv in scored[:k]]

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def load_dataset(limit: int | None) -> list[dict]:
    """Return list of {pdf_path, gt, id} dicts for all usable Voxel51 samples."""
    gt_dir = VOXEL51_DIR / "ground_truth"
    pdf_dir = VOXEL51_DIR / "pdfs"

    samples = []
    for gt_file in sorted(gt_dir.glob("*.json")):
        gt = json.loads(gt_file.read_text())
        pdf_path = pdf_dir / f"{gt_file.stem}.pdf"
        if not pdf_path.exists():
            continue
        samples.append({"pdf_path": pdf_path, "gt": gt, "id": gt_file.stem})

    if limit:
        samples = samples[:limit]
    return samples


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

async def extract_one(
    chain,
    sample: dict,
    sem: asyncio.Semaphore,
    doc_cache: dict,
    cache_lock: asyncio.Lock,
    use_cache: bool,
    few_shot_store: InMemoryEmbeddingStore | None = None,
    emb_cache: dict | None = None,
) -> dict:
    """Run extraction for a single document; catch all errors."""
    doc_id = sample["id"]
    # Separate cache key for few-shot runs so both sets of results coexist
    cache_key = f"{doc_id}:few_shot" if few_shot_store is not None else doc_id

    if use_cache:
        async with cache_lock:
            if cache_key in doc_cache:
                cached = doc_cache[cache_key]
                invoice = (
                    Invoice.model_validate(cached["invoice"]) if cached["invoice"] else None
                )
                return {
                    "id": doc_id,
                    "gt": sample["gt"],
                    "invoice": invoice,
                    "error": cached.get("error"),
                    "from_cache": True,
                }

    async with sem:
        try:
            pdf_bytes = sample["pdf_path"].read_bytes()
            images = pdf_to_base64_images(pdf_bytes)

            # Build few-shot examples via leave-one-out retrieval
            examples: list[dict] = []
            if few_shot_store is not None and emb_cache is not None:
                doc_emb = emb_cache.get(doc_id)
                if doc_emb:
                    examples = few_shot_store.retrieve(doc_emb, k=3, exclude_id=doc_id)

            invoice: Invoice = await chain.ainvoke({"images": images, "examples": examples})
            invoice = validate_invoice(invoice)
            error = None
        except Exception as exc:
            invoice = None
            error = str(exc)

    async with cache_lock:
        doc_cache[cache_key] = {
            "invoice": json.loads(invoice.model_dump_json()) if invoice else None,
            "error": error,
        }
        _save_doc_cache(doc_cache)

    return {
        "id": doc_id,
        "gt": sample["gt"],
        "invoice": invoice,
        "error": error,
        "from_cache": False,
    }


# ---------------------------------------------------------------------------
# Few-shot pre-build: embed every sample and populate InMemoryEmbeddingStore
# ---------------------------------------------------------------------------

async def build_few_shot_store(
    samples: list[dict],
    doc_cache: dict,
) -> tuple[InMemoryEmbeddingStore, dict]:
    """Embed first-page text of each sample; return store + embedding cache.

    Only docs that already have a successful (non-few-shot) cached extraction
    are added to the store — they become the retrieval corpus.
    Embeddings are persisted in .embedding_cache.json to avoid re-embedding.
    """
    emb_cache = _load_embedding_cache()
    to_embed = [s for s in samples if s["id"] not in emb_cache]

    if to_embed:
        print(
            f"  Embedding {len(to_embed)} doc(s) for few-shot store "
            f"(already cached: {len(emb_cache)}) ...",
            flush=True,
        )
        for s in to_embed:
            doc_id = s["id"]
            page_text = pdf_first_page_text(s["pdf_path"].read_bytes())
            if page_text.strip():
                try:
                    emb = await embed_text(page_text)
                    emb_cache[doc_id] = emb
                    _save_embedding_cache(emb_cache)
                except Exception as exc:
                    print(f"  WARNING: embedding failed for {doc_id}: {exc}", flush=True)
            else:
                print(f"  Skipping {doc_id}: no text layer in first page", flush=True)

    # Populate store from docs that have a successful cached extraction
    store = InMemoryEmbeddingStore()
    for s in samples:
        doc_id = s["id"]
        cached = doc_cache.get(doc_id)
        emb = emb_cache.get(doc_id)
        if cached and cached.get("invoice") and emb:
            store.store(doc_id, emb, cached["invoice"])

    print(f"  Few-shot store built: {len(store)} entries", flush=True)
    return store, emb_cache


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _invoice_to_dict(inv: Invoice | None) -> dict | None:
    if inv is None:
        return None
    return json.loads(inv.model_dump_json())


def _format_markdown(report_dict: dict, timestamp: str) -> str:
    r = report_dict
    few_shot_tag = " (few-shot)" if r.get("few_shot") else ""
    lines = [
        f"## Eval report — {timestamp}{few_shot_tag}",
        "",
        "| | |",
        "|---|---|",
        f"| Documents | {r['n_total']} |",
        f"| Extracted | {r['n_success']} ({r['success_rate']*100:.1f}%) |",
        f"| Needs review | {r['n_needs_review']} |",
        f"| **Macro F1** | **{r['macro_f1']:.4f}** |",
    ]

    if r.get("header"):
        lines += [
            "",
            "### Header",
            "",
            "| Field | Precision | Recall | F1 |",
            "|---|---|---|---|",
        ]
        for fname, m in r["header"].items():
            lines.append(f"| {fname} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")

    lines += [
        "",
        "### Line items",
        "",
        "| Field | Precision | Recall | F1 |",
        "|---|---|---|---|",
    ]
    for fname, m in r["line_items"].items():
        lines.append(f"| {fname} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")

    lines += [
        "",
        "### Totals",
        "",
        "| Field | Precision | Recall | F1 |",
        "|---|---|---|---|",
    ]
    for fname, m in r["totals"].items():
        lines.append(f"| {fname} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")

    return "\n".join(lines)


def _delta_markdown(current: dict, baseline: dict) -> str:
    """Compare two report dicts and return a markdown delta table."""
    b_tag = " (few-shot)" if baseline.get("few_shot") else " (no few-shot)"
    c_tag = " (few-shot)" if current.get("few_shot") else " (no few-shot)"
    lines = [
        f"### Delta: baseline{b_tag} → current{c_tag}",
        "",
        "| Field | Baseline F1 | Current F1 | Δ |",
        "|---|---|---|---|",
    ]

    def rows(section: str) -> None:
        for fname, m in current.get(section, {}).items():
            b_f1 = baseline.get(section, {}).get(fname, {}).get("f1", 0.0)
            c_f1 = m["f1"]
            delta = c_f1 - b_f1
            sign = "+" if delta >= 0 else ""
            lines.append(
                f"| {section}/{fname} | {b_f1:.4f} | {c_f1:.4f} | {sign}{delta:.4f} |"
            )

    rows("header")
    rows("line_items")
    rows("totals")

    b_macro = baseline.get("macro_f1", 0.0)
    c_macro = current["macro_f1"]
    delta = c_macro - b_macro
    sign = "+" if delta >= 0 else ""
    lines.append(
        f"| **macro_f1** | {b_macro:.4f} | {c_macro:.4f} | **{sign}{delta:.4f}** |"
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main(
    limit: int | None,
    concurrency: int,
    save_baseline: bool,
    use_cache: bool,
    use_few_shot: bool,
) -> None:
    print(f"Loading dataset from {VOXEL51_DIR} ...", flush=True)
    samples = load_dataset(limit)
    print(f"  {len(samples)} samples loaded", flush=True)

    doc_cache = _load_doc_cache() if use_cache else {}
    cache_lock = asyncio.Lock()
    chain = build_extraction_chain()
    sem = asyncio.Semaphore(concurrency)

    few_shot_store: InMemoryEmbeddingStore | None = None
    emb_cache: dict | None = None

    if use_few_shot:
        print("Building few-shot store ...", flush=True)
        # Always read non-few-shot cache for the retrieval corpus regardless of use_cache flag
        corpus_cache = _load_doc_cache()
        few_shot_store, emb_cache = await build_few_shot_store(samples, corpus_cache)

    n_cached = (
        sum(
            1 for s in samples
            if (f"{s['id']}:few_shot" if use_few_shot else s["id"]) in doc_cache
        )
        if use_cache
        else 0
    )
    mode_tag = "few-shot" if use_few_shot else "no few-shot"
    print(
        f"Running extraction ({mode_tag}, concurrency={concurrency}, "
        f"cached={n_cached}/{len(samples)}) ...",
        flush=True,
    )

    tasks = [
        extract_one(
            chain, s, sem, doc_cache, cache_lock, use_cache,
            few_shot_store=few_shot_store,
            emb_cache=emb_cache,
        )
        for s in samples
    ]

    doc_results = []
    for coro in asyncio.as_completed(tasks):
        result = await coro
        cached_tag = " (cached)" if result.get("from_cache") else ""
        status = "ok" if result["invoice"] else f"ERROR: {result['error'][:80]}"
        print(f"  [{result['id']}]{cached_tag} {status}", flush=True)
        doc_results.append(result)

    report = aggregate(doc_results)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_dict = report.to_dict()
    report_dict["timestamp"] = timestamp
    report_dict["model"] = "default"
    report_dict["limit"] = limit
    report_dict["few_shot"] = use_few_shot

    report_dict["documents"] = [
        {
            "id": r["id"],
            "error": r["error"],
            "needs_review": bool(r["invoice"] and r["invoice"].needs_review_reasons),
            "predicted": _invoice_to_dict(r["invoice"]),
        }
        for r in doc_results
    ]

    report_path = REPORTS_DIR / f"{timestamp}.json"
    report_path.write_text(json.dumps(report_dict, indent=2, default=str))
    print(f"\nReport saved: {report_path}", flush=True)

    if save_baseline:
        baseline_path = REPORTS_DIR / "baseline.json"
        baseline_path.write_text(json.dumps(report_dict, indent=2, default=str))
        print(f"Baseline saved: {baseline_path}", flush=True)

    md = _format_markdown(report_dict, timestamp)
    print("\n" + md)

    baseline_path = REPORTS_DIR / "baseline.json"
    if baseline_path.exists() and not save_baseline:
        baseline = json.loads(baseline_path.read_text())
        print("\n" + _delta_markdown(report_dict, baseline))

    (REPORTS_DIR / f"{timestamp}.md").write_text(md)

    if report_dict["macro_f1"] < 0.3 and not limit:
        print("\nWARNING: macro_f1 below 0.30 threshold", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument(
        "--no-cache", dest="no_cache", action="store_true",
        help="Ignore doc-level cache, re-run all LLM calls",
    )
    parser.add_argument(
        "--few-shot", dest="few_shot", action="store_true",
        help=(
            "Enable few-shot retrieval via leave-one-out over cached extractions. "
            "Run a baseline pass first to populate the extraction cache."
        ),
    )
    args = parser.parse_args()

    asyncio.run(
        main(
            args.limit,
            args.concurrency,
            args.baseline,
            use_cache=not args.no_cache,
            use_few_shot=args.few_shot,
        )
    )
