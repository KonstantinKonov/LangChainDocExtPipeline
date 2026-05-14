"""Convert Voxel51 invoice dataset → data/voxel51/ golden set.

Only the 1 489 annotated samples (those with non-null json_annotation) are used.
For each sample:
  - data/voxel51/pdfs/{id:04d}.pdf          — invoice image wrapped in PDF
  - data/voxel51/ground_truth/{id:04d}.json — Invoice-shaped GT

GT covers header fields (invoice_number, issue_date, due_date, seller_name,
buyer_name) in addition to line_items and totals — the main improvement over CORD.

Annotation schema (Voxel51):
  invoice.invoice_number, invoice.invoice_date (MM/DD/YYYY), invoice.due_date
  invoice.seller_name, invoice.client_name (buyer)
  items[].description, items[].quantity, items[].total_price  (line total, not unit)
  subtotal.total (grand total), subtotal.tax (vat)

Usage:
    python scripts/prepare_voxel51_dataset.py [--limit N]
"""

from __future__ import annotations

import argparse
import io
import json
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import img2pdf
from datasets import load_dataset as hf_load_dataset
from PIL import Image

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "voxel51"
PDF_DIR = OUTPUT_DIR / "pdfs"
GT_DIR = OUTPUT_DIR / "ground_truth"

PDF_DIR.mkdir(parents=True, exist_ok=True)
GT_DIR.mkdir(parents=True, exist_ok=True)


def _parse_decimal(value) -> str | None:
    if value is None:
        return None
    try:
        return str(Decimal(str(value).strip().replace(",", "")))
    except InvalidOperation:
        return None


def _parse_date(value: str | None) -> str | None:
    """Parse MM/DD/YYYY → ISO date string YYYY-MM-DD."""
    if not value:
        return None
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value.strip(), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _build_line_items(items: list[dict]) -> list[dict]:
    result = []
    for item in items:
        description = (item.get("description") or "").strip()
        qty = _parse_decimal(item.get("quantity"))
        amount = _parse_decimal(item.get("total_price"))

        if not description or amount is None:
            continue

        # Derive unit_price = total_price / quantity when possible
        unit_price = None
        if qty and Decimal(qty) > 0:
            try:
                unit_price = str(Decimal(amount) / Decimal(qty))
            except (InvalidOperation, ZeroDivisionError):
                pass

        result.append({
            "description": description,
            "quantity": qty or "1",
            "unit_price": unit_price,
            "amount": amount,
            "vat_rate": None,
        })
    return result


def _build_totals(subtotal: dict) -> dict:
    grand_total = _parse_decimal(subtotal.get("total"))
    tax = _parse_decimal(subtotal.get("tax"))

    # subtotal (pre-tax) = grand_total - tax
    pre_tax = None
    if grand_total is not None and tax is not None:
        try:
            pre_tax = str(Decimal(grand_total) - Decimal(tax))
        except InvalidOperation:
            pass

    return {
        "subtotal": pre_tax or grand_total,
        "vat_total": tax or "0",
        "grand_total": grand_total,
    }


def voxel51_to_invoice_gt(annotation: dict, idx: int) -> dict:
    inv = annotation.get("invoice") or {}
    items = annotation.get("items") or []
    subtotal = annotation.get("subtotal") or {}

    line_items = _build_line_items(items)
    totals = _build_totals(subtotal)

    return {
        "header": {
            "invoice_number": inv.get("invoice_number") or None,
            "issue_date": _parse_date(inv.get("invoice_date")),
            "due_date": _parse_date(inv.get("due_date")),
            "seller_name": (inv.get("seller_name") or "").strip() or None,
            "buyer_name": (inv.get("client_name") or "").strip() or None,
            "seller_inn": None,
            "buyer_inn": None,
            "currency": None,
        },
        "line_items": line_items,
        "totals": totals,
        "_source": "voxel51-invoices",
        "_sample_idx": idx,
        "_eval_fields": ["header", "line_items", "totals"],
    }


def pil_to_pdf(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return img2pdf.convert(buf.getvalue())


def _get_pil_image(example: dict) -> Image.Image | None:
    """Extract PIL image from a dataset example (handles different field layouts)."""
    for key in ("image", "filepath", "media"):
        val = example.get(key)
        if isinstance(val, Image.Image):
            return val
    return None


def main(limit: int | None = None) -> None:
    print("Loading Voxel51 invoice dataset from HuggingFace...", flush=True)
    ds = hf_load_dataset(
        "Voxel51/high-quality-invoice-images-for-ocr",
        split="train",
        trust_remote_code=True,
    )
    print(f"  {len(ds)} total samples", flush=True)

    saved = 0
    skipped = 0

    for idx, example in enumerate(ds):
        ann_raw = example.get("json_annotation")
        if not ann_raw:
            continue

        try:
            annotation = json.loads(ann_raw) if isinstance(ann_raw, str) else ann_raw
        except (json.JSONDecodeError, TypeError):
            skipped += 1
            continue

        name = f"{saved:04d}"

        # PDF
        pdf_path = PDF_DIR / f"{name}.pdf"
        if not pdf_path.exists():
            pil = _get_pil_image(example)
            if pil is None:
                print(f"  [{idx}] WARNING: no image found, skipping", flush=True)
                skipped += 1
                continue
            pdf_path.write_bytes(pil_to_pdf(pil))

        # Ground truth
        gt = voxel51_to_invoice_gt(annotation, idx)
        if not gt["line_items"] and gt["totals"]["grand_total"] is None:
            gt["_skip"] = True
            skipped += 1

        (GT_DIR / f"{name}.json").write_text(
            json.dumps(gt, indent=2, ensure_ascii=False)
        )

        saved += 1
        if saved % 50 == 0:
            print(f"  {saved} annotated samples processed...", flush=True)

        if limit and saved >= limit:
            break

    print(f"\nDone. {saved} samples saved, {skipped} skipped.")
    print(f"PDFs:  {PDF_DIR}")
    print(f"GT:    {GT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N annotated samples")
    args = parser.parse_args()
    main(args.limit)
