"""
Field-level evaluation metrics for invoice extraction.

Header: per-field fuzzy/exact match for invoice_number, issue_date, seller_name, buyer_name.
Line items: Hungarian matching on description similarity, then per-field comparison.
Totals: per-field numeric comparison with 1% relative tolerance.
Aggregation: micro precision/recall/F1 across all documents.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

import Levenshtein
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.domain.schemas import Invoice, InvoiceHeader, InvoiceTotals, LineItem

FUZZY_THRESHOLD = 0.85
NUMERIC_REL_TOL = Decimal("0.01")  # 1% relative tolerance


# --- Low-level helpers ---

def _ratio(a: str, b: str) -> float:
    return Levenshtein.ratio(a.lower().strip(), b.lower().strip())


def _to_decimal(v: Any) -> Decimal | None:
    if v is None:
        return None
    try:
        return Decimal(str(v))
    except InvalidOperation:
        return None


def _decimal_close(a: Decimal | None, b: Decimal | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if b == 0:
        return a == 0
    return abs(a - b) / abs(b) <= NUMERIC_REL_TOL


def _parse_date(v: Any) -> date | None:
    if v is None:
        return None
    if isinstance(v, date):
        return v
    from datetime import datetime
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(v).strip(), fmt).date()
        except ValueError:
            continue
    return None


# --- Per-document comparisons ---


@dataclass
class HeaderResult:
    """Per-field match flags for one document's header."""
    invoice_number: bool = False
    issue_date: bool = False
    seller_name: bool = False
    buyer_name: bool = False


def compare_header(pred: InvoiceHeader, gt: dict) -> HeaderResult:
    result = HeaderResult()

    gt_inv_num = gt.get("invoice_number")
    if gt_inv_num and pred.invoice_number:
        result.invoice_number = (
            _ratio(pred.invoice_number, gt_inv_num) >= FUZZY_THRESHOLD
        )

    gt_date = _parse_date(gt.get("issue_date"))
    result.issue_date = (pred.issue_date == gt_date) if gt_date else False

    gt_seller = gt.get("seller_name")
    if gt_seller and pred.seller_name:
        result.seller_name = _ratio(pred.seller_name, gt_seller) >= FUZZY_THRESHOLD

    gt_buyer = gt.get("buyer_name")
    if gt_buyer and pred.buyer_name:
        result.buyer_name = _ratio(pred.buyer_name, gt_buyer) >= FUZZY_THRESHOLD

    return result

@dataclass
class LineItemsResult:
    """Raw counts from Hungarian matching for one document."""
    n_pred: int
    n_gt: int
    description: int = 0  # matched pairs where field is correct
    quantity: int = 0
    unit_price: int = 0
    amount: int = 0


def compare_line_items(pred: list[LineItem], gt_items: list[dict]) -> LineItemsResult:
    """
    Match predicted vs GT line items via Hungarian algorithm on description similarity,
    then count per-field matches.
    """
    n_pred, n_gt = len(pred), len(gt_items)
    result = LineItemsResult(n_pred=n_pred, n_gt=n_gt)

    if n_pred == 0 or n_gt == 0:
        return result

    cost = np.zeros((n_pred, n_gt))
    for i, p in enumerate(pred):
        for j, g in enumerate(gt_items):
            cost[i, j] = 1.0 - _ratio(p.description, g.get("description", ""))

    row_ind, col_ind = linear_sum_assignment(cost)

    for i, j in zip(row_ind, col_ind):
        p = pred[i]
        g = gt_items[j]
        sim = 1.0 - cost[i, j]

        if sim >= FUZZY_THRESHOLD:
            result.description += 1
        if _decimal_close(p.quantity, _to_decimal(g.get("quantity"))):
            result.quantity += 1
        if _decimal_close(p.unit_price, _to_decimal(g.get("unit_price"))):
            result.unit_price += 1
        if _decimal_close(p.amount, _to_decimal(g.get("amount"))):
            result.amount += 1

    return result


@dataclass
class TotalsResult:
    """Per-field match flags for one document's totals."""
    subtotal: bool = False
    vat_total: bool = False
    grand_total: bool = False


def compare_totals(pred: InvoiceTotals, gt: dict) -> TotalsResult:
    return TotalsResult(
        subtotal=_decimal_close(pred.subtotal, _to_decimal(gt.get("subtotal"))),
        vat_total=_decimal_close(pred.vat_total, _to_decimal(gt.get("vat_total"))),
        grand_total=_decimal_close(pred.grand_total, _to_decimal(gt.get("grand_total"))),
    )


# --- Aggregation ---

@dataclass
class FieldMetric:
    precision: float
    recall: float
    f1: float

    @staticmethod
    def from_counts(tp: int, n_pred: int, n_gt: int) -> "FieldMetric":
        p = tp / n_pred if n_pred > 0 else 0.0
        r = tp / n_gt if n_gt > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return FieldMetric(precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4))


@dataclass
class EvalReport:
    n_total: int
    n_success: int      # extraction succeeded (no exception)
    n_needs_review: int
    header: dict[str, FieldMetric] = field(default_factory=dict)
    line_items: dict[str, FieldMetric] = field(default_factory=dict)
    totals: dict[str, FieldMetric] = field(default_factory=dict)
    macro_f1: float = 0.0

    def to_dict(self) -> dict:
        return {
            "n_total": self.n_total,
            "n_success": self.n_success,
            "n_needs_review": self.n_needs_review,
            "success_rate": round(self.n_success / self.n_total, 4) if self.n_total else 0,
            "header": {k: vars(v) for k, v in self.header.items()},
            "line_items": {k: vars(v) for k, v in self.line_items.items()},
            "totals": {k: vars(v) for k, v in self.totals.items()},
            "macro_f1": self.macro_f1,
        }


def aggregate(
    doc_results: list[dict],  # each: {"invoice": Invoice | None, "gt": dict, "error": str | None}
) -> EvalReport:
    """
    Compute micro precision/recall/F1 per field across all documents.

    doc_results entries where invoice is None are counted as failures —
    all GT fields are treated as false negatives for recall, zero predictions for precision.
    """
    n_total = len(doc_results)
    n_success = sum(1 for r in doc_results if r["invoice"] is not None)
    n_needs_review = sum(
        1 for r in doc_results
        if r["invoice"] is not None and r["invoice"].needs_review_reasons
    )

    # Accumulators for header fields (accuracy = TP / n_docs with GT value present)
    hdr_fields = ("invoice_number", "issue_date", "seller_name", "buyer_name")
    hdr_tp: dict[str, int] = {f: 0 for f in hdr_fields}
    hdr_n: dict[str, int] = {f: 0 for f in hdr_fields}  # docs where GT field is non-null

    # Accumulators for line items (micro)
    li_tp: dict[str, int] = {f: 0 for f in ("description", "quantity", "unit_price", "amount")}
    total_n_pred_li = total_n_gt_li = 0

    # Accumulators for totals (accuracy = TP / n_docs with GT totals)
    tot_tp: dict[str, int] = {f: 0 for f in ("subtotal", "vat_total", "grand_total")}
    n_docs_totals = 0

    for r in doc_results:
        gt = r["gt"]
        invoice: Invoice | None = r["invoice"]
        eval_fields: list[str] = gt.get("_eval_fields", [])

        # --- header ---
        if "header" in eval_fields and gt.get("header"):
            gt_hdr = gt["header"]
            for f in hdr_fields:
                if gt_hdr.get(f) is not None:
                    hdr_n[f] += 1
                    if invoice is not None:
                        hdr_res = compare_header(invoice.header, gt_hdr)
                        hdr_tp[f] += int(getattr(hdr_res, f))

        # --- line items ---
        if "line_items" in eval_fields:
            gt_items = gt.get("line_items") or []
            total_n_gt_li += len(gt_items)

            if invoice is not None:
                li_res = compare_line_items(invoice.line_items, gt_items)
                total_n_pred_li += li_res.n_pred
                for f in li_tp:
                    li_tp[f] += getattr(li_res, f)
            # extraction failed → GT items are FN, total_n_pred_li unchanged

        # --- totals ---
        if "totals" in eval_fields and gt.get("totals"):
            n_docs_totals += 1
            if invoice is not None:
                tot_res = compare_totals(invoice.totals, gt["totals"])
                for f in tot_tp:
                    tot_tp[f] += int(getattr(tot_res, f))

    hdr_metrics = {
        f: FieldMetric.from_counts(hdr_tp[f], hdr_n[f], hdr_n[f])
        for f in hdr_fields
        if hdr_n[f] > 0
    }
    li_metrics = {
        f: FieldMetric.from_counts(li_tp[f], total_n_pred_li, total_n_gt_li)
        for f in li_tp
    }
    tot_metrics = {
        f: FieldMetric.from_counts(tot_tp[f], n_docs_totals, n_docs_totals)
        for f in tot_tp
    }

    all_f1 = (
        [m.f1 for m in hdr_metrics.values()]
        + [m.f1 for m in li_metrics.values()]
        + [m.f1 for m in tot_metrics.values()]
    )
    macro_f1 = round(sum(all_f1) / len(all_f1), 4) if all_f1 else 0.0

    return EvalReport(
        n_total=n_total,
        n_success=n_success,
        n_needs_review=n_needs_review,
        header=hdr_metrics,
        line_items=li_metrics,
        totals=tot_metrics,
        macro_f1=macro_f1,
    )
