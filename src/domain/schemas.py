from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class DocumentStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCESS = "success"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class DocumentType(StrEnum):
    INVOICE = "invoice"
    RECEIPT = "receipt"
    OTHER = "other"


# --- Extraction schemas ---

def _parse_decimal_or_percent(v: Any) -> Any:
    """Accept '20%' → Decimal('0.20'), '20' → Decimal('20'), pass-through otherwise."""
    if isinstance(v, str) and v.strip().endswith("%"):
        return Decimal(v.strip()[:-1]) / Decimal("100")
    return v


class LineItem(BaseModel):
    description: str
    quantity: Decimal
    unit_price: Decimal
    amount: Decimal
    vat_rate: Decimal | None = None

    @field_validator("vat_rate", mode="before")
    @classmethod
    def parse_vat_rate(cls, v: Any) -> Any:
        return _parse_decimal_or_percent(v)


class InvoiceHeader(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def _coerce_null_strings(cls, values: Any) -> Any:
        if isinstance(values, dict):
            return {k: None if v == "null" else v for k, v in values.items()}
        return values

    invoice_number: str | None = None
    issue_date: date | None = None
    due_date: date | None = None
    seller_name: str | None = None
    seller_inn: str | None = Field(None, pattern=r"^\d{10,12}$")
    buyer_name: str | None = None
    buyer_inn: str | None = Field(None, pattern=r"^\d{10,12}$")
    currency: str | None = Field(None, pattern=r"^[A-Z]{3}$")


class InvoiceTotals(BaseModel):
    subtotal: Decimal
    vat_total: Decimal
    grand_total: Decimal


class Invoice(BaseModel):
    header: InvoiceHeader
    line_items: list[LineItem]
    totals: InvoiceTotals
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_review_reasons: list[str] = []


# --- API schemas ---

class DocumentUploadResponse(BaseModel):
    document_id: str
    status: DocumentStatus


class DocumentResponse(BaseModel):
    document_id: str
    status: DocumentStatus
    document_type: DocumentType | None = None
    extracted_data: Invoice | None = None
    error_message: str | None = None
