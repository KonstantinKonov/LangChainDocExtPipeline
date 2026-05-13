from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.core.config import settings
from src.domain.schemas import Invoice, InvoiceHeader, InvoiceTotals, LineItem
from src.extraction.prompts import (
    build_header_prompt,
    build_line_items_prompt,
    build_totals_prompt,
)


class _LineItemsWrapper(BaseModel):
    """Wrapper so with_structured_output can return a typed list."""
    items: list[LineItem]


def _merge(parts: dict) -> Invoice:
    return Invoice(
        header=parts["header"],
        line_items=parts["line_items"].items,
        totals=parts["totals"],
    )


def make_llm(model: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=settings.llm_api_url,
        api_key=settings.llm_api_key,
        temperature=0,
        max_tokens=4096,
    )


def build_extraction_chain(model: str | None = None):
    """
    LCEL chain: {"images": list[str]} → Invoice.

    Three focused prompts run in parallel (header / line_items / totals),
    each with its own structured-output schema.
    """
    llm = make_llm(model or settings.llm_cheap_model)
    return (
        RunnableParallel(
            header=(
                RunnableLambda(build_header_prompt)
                | llm.with_structured_output(InvoiceHeader)
            ),
            line_items=(
                RunnableLambda(build_line_items_prompt)
                | llm.with_structured_output(_LineItemsWrapper)
            ),
            totals=(
                RunnableLambda(build_totals_prompt)
                | llm.with_structured_output(InvoiceTotals)
            ),
        )
        | RunnableLambda(_merge)
    )
