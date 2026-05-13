import os

from fastapi import FastAPI

from src.api.routes_documents import router as documents_router

# Enable LangSmith tracing if configured
if os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true":
    os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGCHAIN_PROJECT", "doc-extraction"))

app = FastAPI(
    title="Document Extraction API",
    description="Extracts structured data from PDF invoices using LangChain",
    version="0.1.0",
)

app.include_router(documents_router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
