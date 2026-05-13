from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.domain.schemas import DocumentType
from src.extraction.prompts import build_classifier_prompt


class ClassificationResult(BaseModel):
    document_type: DocumentType


def build_classifier_chain(llm: ChatOpenAI):
    """Return LCEL chain: {"images": list[str]} → ClassificationResult."""
    return (
        RunnableLambda(build_classifier_prompt)
        | llm.with_structured_output(ClassificationResult)
    )
