"""Convert CORD test split → data/cord/ golden set.

For each of the 100 test receipts:
  - data/cord/pdfs/{id:04d}.pdf      — receipt image wrapped in PDF
  - data/cord/ground_truth/{id:04d}.json  — partial Invoice GT

GT schema matches Invoice but header fields that CORD doesn't annotate
(invoice_number, seller/buyer names, INNs, dates) are set to None so
the eval framework can skip them.

Usage:
    python scripts/prepare_cord_dataset.py
"""

from __future__ import annotations

import io
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import img2pdf
from datasets import load_dataset
from PIL import Image

CORD_SPLIT = "test"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "cord"
PDF_DIR = OUTPUT_DIR / "pdfs"
GT_DIR = OUTPUT_DIR / "ground_truth"

PDF_DIR.mkdir(parents=True, exist_ok=True)
GT_DIR.mkdir(parents=True, exist_ok=True)


def _parse_decimal(value) -> str | None:
    """Parse numeric string (or list of strings) to Decimal-compatible str."""
    if value is None:
        return None
    # Some CORD fields are lists of repeated annotations — take the first
    if isinstance(value, list):
        value = value[0] if value else None
    if not value:
        return None
    # Normalize: comma may be decimal separator (Indonesian) or thousands sep
    clean = str(value).strip()
    # Count dots and commas to decide format
    dots = clean.count(".")
    commas = clean.count(",")
    if commas == 1 and dots == 0:
        # "1,234" or "1,23" — ambiguous; treat as decimal if <=2 digits after comma
        parts = clean.split(",")
        if len(parts[1]) <= 2:
            clean = clean.replace(",", ".")
        else:
            clean = clean.replace(",", "")
    elif commas > 0:
        # thousands separators with commas: "1,234,567"
        clean = clean.replace(",", "")
    # Handle multiple dots (thousands sep): "1.234.567" → "1234567"
    parts = clean.split(".")
    if len(parts) > 2:
        clean = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return str(Decimal(clean))
    except InvalidOperation:
        return None


def _normalize_menu(menu_raw) -> list[dict]:
    """Normalize CORD menu field to a list of dicts."""
    if isinstance(menu_raw, dict):
        return [menu_raw]
    if isinstance(menu_raw, list):
        return menu_raw
    return []


def _build_line_items(menu_items: list[dict]) -> list[dict]:
    items = []
    for m in menu_items:
        nm = m.get("nm") or m.get("name") or ""
        cnt_raw = m.get("cnt") or "1"
        price_raw = m.get("price") or "0"
        subtotal_raw = m.get("itemsubtotal") or m.get("sub_price")

        qty = _parse_decimal(cnt_raw) or "1"
        unit_price = _parse_decimal(price_raw)
        if unit_price is None:
            continue

        # Amount: prefer explicit itemsubtotal, fall back to qty * unit_price
        if subtotal_raw:
            amount = _parse_decimal(subtotal_raw)
        else:
            try:
                amount = str(Decimal(qty) * Decimal(unit_price))
            except InvalidOperation:
                amount = unit_price

        items.append({
            "description": nm,
            "quantity": qty,
            "unit_price": unit_price,
            "amount": amount,
            "vat_rate": None,
        })
    return items


def _build_totals(gt_parse: dict) -> dict:
    sub = gt_parse.get("sub_total", {})
    tot = gt_parse.get("total", {})

    subtotal = _parse_decimal(sub.get("subtotal_price") or tot.get("total_price"))
    vat_total = _parse_decimal(sub.get("tax_price") or sub.get("service_price"))
    grand_total = _parse_decimal(tot.get("total_price"))

    return {
        "subtotal": subtotal or grand_total,
        "vat_total": vat_total or "0",
        "grand_total": grand_total,
    }


def cord_to_invoice_gt(gt_parse: dict, image_id: int) -> dict:
    """Map CORD gt_parse to partial Invoice-shaped GT dict."""
    menu_raw = gt_parse.get("menu", [])
    menu_items = _normalize_menu(menu_raw)
    line_items = _build_line_items(menu_items)
    totals = _build_totals(gt_parse)

    return {
        "header": {
            "invoice_number": None,   # CORD doesn't annotate
            "issue_date": None,
            "due_date": None,
            "seller_name": None,
            "seller_inn": None,
            "buyer_name": None,
            "buyer_inn": None,
            "currency": None,         # likely KRW/IDR but not annotated
        },
        "line_items": line_items,
        "totals": totals,
        # Eval metadata
        "_source": "cord-v2",
        "_image_id": image_id,
        "_eval_fields": ["line_items", "totals"],  # fields to evaluate
    }


def image_to_pdf(pil_image: Image.Image) -> bytes:
    """Convert PIL Image to PDF bytes via img2pdf."""
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return img2pdf.convert(buf.getvalue())


def main() -> None:
    print("Loading CORD test split...")
    ds = load_dataset("naver-clova-ix/cord-v2", split=CORD_SPLIT)
    print(f"  {len(ds)} samples")

    skipped = 0
    for idx, example in enumerate(ds):
        image_id: int = json.loads(example["ground_truth"])["meta"]["image_id"]
        name = f"{idx:04d}"

        # PDF
        pdf_path = PDF_DIR / f"{name}.pdf"
        if not pdf_path.exists():
            pdf_bytes = image_to_pdf(example["image"])
            pdf_path.write_bytes(pdf_bytes)

        # Ground truth
        gt_path = GT_DIR / f"{name}.json"
        gt_parse = json.loads(example["ground_truth"])["gt_parse"]
        gt = cord_to_invoice_gt(gt_parse, image_id)

        if not gt["line_items"] and gt["totals"]["grand_total"] is None:
            skipped += 1
            gt["_skip"] = True

        gt_path.write_text(json.dumps(gt, indent=2, ensure_ascii=False))

        if (idx + 1) % 20 == 0:
            print(f"  {idx + 1}/{len(ds)} processed")

    print(f"\nDone. {len(ds) - skipped} usable, {skipped} skipped (no parseable data)")
    print(f"PDFs:   {PDF_DIR}")
    print(f"GT:     {GT_DIR}")


if __name__ == "__main__":
    main()
