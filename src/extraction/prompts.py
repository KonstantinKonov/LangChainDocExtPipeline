from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

CLASSIFIER_SYSTEM = """You are a document classification assistant.
Determine the type of document shown in the images.
Classify as exactly one of: invoice, receipt, other."""

HEADER_SYSTEM = """You are an invoice header extraction specialist.
Extract ONLY the header fields: invoice number, dates, seller info, buyer info, and currency.
- Dates must be ISO 8601 format: YYYY-MM-DD.
- Currency must be a 3-letter ISO 4217 code (e.g. RUB, USD, EUR).
- Russian INN (ИНН): 10 or 12 digits only.
- If a field is absent in the document, use null."""

LINE_ITEMS_SYSTEM = """You are an invoice line items extraction specialist.
Extract ONLY the line items table (products or services).
For each row provide: description, quantity, unit_price, amount.
VAT rate is optional — express as a decimal fraction (0.20 for 20%, not "20%").
Extract every row, even if the table is long."""

TOTALS_SYSTEM = """You are an invoice totals extraction specialist.
Extract ONLY the financial summary: subtotal (before VAT), VAT total, and grand total.
Use the exact decimal values shown in the document."""


def _image_content(images: list[str]) -> list[dict]:
    return [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img}"},
        }
        for img in images
    ]


def _few_shot_text(examples: list[dict], section: str) -> str:
    """Build a few-shot block for the given invoice section."""
    if not examples:
        return ""
    parts: list[str] = ["\n\nFew-shot examples from similar documents (use as reference only):"]
    for i, ex in enumerate(examples, 1):
        data = ex.get(section)
        if data:
            parts.append(
                f"\nExample {i}:\n{json.dumps(data, ensure_ascii=False, indent=2)}"
            )
    return "".join(parts)


def build_classifier_prompt(inputs: dict) -> list[SystemMessage | HumanMessage]:
    return [
        SystemMessage(content=CLASSIFIER_SYSTEM),
        HumanMessage(content=[
            {"type": "text", "text": "What type of document is this?"},
            *_image_content(inputs["images"]),
        ]),
    ]


def build_header_prompt(inputs: dict) -> list[SystemMessage | HumanMessage]:
    examples: list[dict] = inputs.get("examples") or []
    system_content = HEADER_SYSTEM + _few_shot_text(examples, "header")
    return [
        SystemMessage(content=system_content),
        HumanMessage(content=[
            {"type": "text", "text": "Extract the invoice header fields from these pages."},
            *_image_content(inputs["images"]),
        ]),
    ]


def build_line_items_prompt(inputs: dict) -> list[SystemMessage | HumanMessage]:
    examples: list[dict] = inputs.get("examples") or []
    system_content = LINE_ITEMS_SYSTEM + _few_shot_text(examples, "line_items")
    return [
        SystemMessage(content=system_content),
        HumanMessage(content=[
            {"type": "text", "text": "Extract all line items from this invoice."},
            *_image_content(inputs["images"]),
        ]),
    ]


def build_totals_prompt(inputs: dict) -> list[SystemMessage | HumanMessage]:
    examples: list[dict] = inputs.get("examples") or []
    system_content = TOTALS_SYSTEM + _few_shot_text(examples, "totals")
    return [
        SystemMessage(content=system_content),
        HumanMessage(content=[
            {"type": "text", "text": "Extract the financial totals from this invoice."},
            *_image_content(inputs["images"]),
        ]),
    ]
