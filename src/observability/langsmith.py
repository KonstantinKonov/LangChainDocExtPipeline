"""
LangSmith tracing helpers.

LANGCHAIN_TRACING_V2 / LANGCHAIN_API_KEY / LANGCHAIN_PROJECT are picked up
automatically from the environment by LangChain. This module only adds
per-document metadata so every trace is searchable by document_id in the
LangSmith UI.
"""

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig


def get_run_config(
    document_id: str,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> RunnableConfig:
    """Return RunnableConfig that tags the LangSmith trace with document_id."""
    return RunnableConfig(
        metadata={"document_id": str(document_id)},
        tags=[f"document_id:{document_id}"],
        callbacks=callbacks or [],
    )
