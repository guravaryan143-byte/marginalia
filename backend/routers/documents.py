from __future__ import annotations

from fastapi import APIRouter, Depends, File, Path, Response, UploadFile

from app.core.errors import FileTooLargeError, NotFoundError, UnsupportedFileError
from app.services.container import Container
from backend.dependencies import get_container, rate_limited, require_auth
from backend.schemas.common import UUID_PATTERN
from backend.schemas.documents import DocumentList, DocumentOut, DocumentUploadOut

router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(require_auth)])

# Declared types are client-controlled, so they are only an early filter; the content itself is
# checked by validate_upload (PDF header, UTF-8 text, no NUL bytes) inside DocumentService.upload.
ALLOWED_CONTENT_TYPES = {
    "application/pdf", "text/plain", "text/markdown", "text/x-markdown", "application/x-markdown",
    "application/octet-stream",
}
DocumentId = Path(pattern=UUID_PATTERN, description="Document id (UUID)")


def _out(info) -> dict:
    return {k: getattr(info, k) for k in DocumentOut.model_fields}


@router.post(
    "", status_code=201, response_model=DocumentUploadOut,
    dependencies=[Depends(rate_limited("upload"))],
    responses={200: {"description": "Identical file already indexed", "model": DocumentUploadOut}},
    summary="Upload and index a PDF, TXT or Markdown file",
)
def upload_document(
    response: Response, file: UploadFile = File(...), container: Container = Depends(get_container)
) -> DocumentUploadOut:
    """Validates, stores, extracts, chunks, embeds and indexes the file before responding.
    A failed document stays listed with status ``failed`` and an explanation."""
    declared = (file.content_type or "").split(";")[0].strip().lower()
    if declared and declared not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedFileError(f"Declared content type {declared!r}")
    limit = container.settings.max_upload_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLargeError(
            "Upload exceeds limit",
            user_message=f"This file is larger than the {container.settings.max_upload_size_mb} MB upload limit.",
        )
    result = container.documents.upload(file.filename or "", data)
    if result.duplicate:
        response.status_code = 200
    return DocumentUploadOut(**_out(result.document), duplicate=result.duplicate)


@router.get("", response_model=DocumentList, summary="List documents, newest first")
def list_documents(container: Container = Depends(get_container)) -> DocumentList:
    items = [DocumentOut(**_out(d)) for d in container.documents.list_documents()]
    return DocumentList(items=items, total=len(items))


@router.get("/{document_id}", response_model=DocumentOut, summary="One document, including processing status")
def get_document(document_id: str = DocumentId, container: Container = Depends(get_container)) -> DocumentOut:
    info = container.documents.get_document(document_id.lower())
    if info is None:
        raise NotFoundError("Unknown document", user_message="This document could not be found.")
    return DocumentOut(**_out(info))


@router.delete("/{document_id}", status_code=204, summary="Delete a document, its passages and stored file")
def delete_document(document_id: str = DocumentId, container: Container = Depends(get_container)) -> Response:
    if container.documents.get_document(document_id.lower()) is None:
        raise NotFoundError("Unknown document", user_message="This document could not be found.")
    container.documents.delete(document_id.lower())
    return Response(status_code=204)
