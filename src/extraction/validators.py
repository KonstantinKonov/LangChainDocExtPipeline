from datetime import date
from decimal import Decimal

from src.domain.schemas import Invoice

# Weights for Russian INN (ИНН) checksum algorithm (per FTS specification)
_W10 = [2, 4, 10, 3, 5, 9, 4, 6, 8]
_W12_1 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
_W12_2 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]

_TOLERANCE = Decimal("0.02")
_MIN_YEAR = 2000
_MAX_YEAR_OFFSET = 2  # allow dates up to 2 years in the future


def validate_inn(inn: str) -> bool:
    if not inn or not inn.isdigit():
        return False
    d = [int(c) for c in inn]
    if len(d) == 10:
        return sum(w * v for w, v in zip(_W10, d)) % 11 % 10 == d[9]
    if len(d) == 12:
        ok1 = sum(w * v for w, v in zip(_W12_1, d)) % 11 % 10 == d[10]
        ok2 = sum(w * v for w, v in zip(_W12_2, d)) % 11 % 10 == d[11]
        return ok1 and ok2
    return False


def validate_invoice(invoice: Invoice) -> Invoice:
    """Run business validators and return a copy with confidence and needs_review_reasons set."""
    reasons: list[str] = []

    # 1. Line items sum ≈ subtotal
    if invoice.line_items:
        computed = sum(item.amount for item in invoice.line_items)
        diff = abs(computed - invoice.totals.subtotal)
        if diff > _TOLERANCE:
            reasons.append(
                f"line_items sum {computed} != subtotal {invoice.totals.subtotal} (diff={diff})"
            )

    # 2. subtotal + vat_total ≈ grand_total
    computed_grand = invoice.totals.subtotal + invoice.totals.vat_total
    diff = abs(computed_grand - invoice.totals.grand_total)
    if diff > _TOLERANCE:
        reasons.append(
            f"subtotal+vat {computed_grand} != grand_total {invoice.totals.grand_total} (diff={diff})"
        )

    # 3. INN checksum
    h = invoice.header
    if h.seller_inn and not validate_inn(h.seller_inn):
        reasons.append(f"seller_inn {h.seller_inn!r} failed checksum")
    if h.buyer_inn and not validate_inn(h.buyer_inn):
        reasons.append(f"buyer_inn {h.buyer_inn!r} failed checksum")

    # 4. Date sanity
    today = date.today()
    max_date = date(today.year + _MAX_YEAR_OFFSET, 12, 31)
    for field_name, d in [("issue_date", h.issue_date), ("due_date", h.due_date)]:
        if d is None:
            continue
        if d.year < _MIN_YEAR or d > max_date:
            reasons.append(f"{field_name} {d} is outside the expected range")

    total_checks = 4
    confidence = round(max(0.0, 1.0 - len(reasons) / total_checks), 2)

    return invoice.model_copy(update={
        "needs_review_reasons": reasons,
        "confidence": confidence,
    })
