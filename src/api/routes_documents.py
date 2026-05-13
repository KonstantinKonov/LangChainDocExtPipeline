import uuid
from typing import Annotated

from arq import ArqRedis
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_arq_pool
from src.core.db import get_db
from src.core.storage import upload_file
from src.domain.models import Document
from src.domain.schemas import DocumentResponse, DocumentStatus, DocumentUploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=DocumentUploadResponse)
async def upload_document(
    file: Annotated[UploadFile, File(description="PDF invoice")],
    db: AsyncSession = Depends(get_db),
    arq: ArqRedis = Depends(get_arq_pool),
) -> DocumentUploadResponse:
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are accepted",
        )

    document_id = uuid.uuid4()
    object_name = f"{document_id}/{file.filename}"

    content = await file.read()
    upload_file(object_name, content)

    doc = Document(
        id=document_id,
        status=DocumentStatus.PENDING,
        storage_path=object_name,
        original_filename=file.filename,
    )
    db.add(doc)
    await db.commit()

    await arq.enqueue_job("process_document", str(document_id))

    return DocumentUploadResponse(document_id=str(document_id), status=DocumentStatus.PENDING)


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document_id")

    result = await db.execute(select(Document).where(Document.id == doc_uuid))
    doc = result.scalar_one_or_none()

    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    return DocumentResponse(
        document_id=str(doc.id),
        status=DocumentStatus(doc.status),
        document_type=doc.document_type,
        extracted_data=doc.extracted_data,
        error_message=doc.error_message,
    )
