"""Document lifecycle: validate -> store -> extract -> chunk -> embed -> index."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select

from app.config import Settings
from app.core.errors import AppError
from app.core.security import new_storage_path, validate_upload
from app.database.engine import session_scope
from app.ingestion.chunking import Chunker
from app.ingestion.extractors import extract_document
from app.models.tables import Document, DocumentChunk
from app.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)

STATUS_LABELS = {
    "uploading": "Uploading",
    "processing": "Processing",
    "embedding": "Embedding",
    "indexed": "Indexed",
    "failed": "Failed",
}
ProgressCallback = Callable[[str, str], None]  # (status, detail)


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: str
    error_message: str | None
    page_count: int | None
    chunk_count: int
    created_at: datetime


@dataclass(frozen=True)
class UploadResult:
    document: DocumentInfo
    duplicate: bool = False


@dataclass(frozen=True)
class KnowledgeStats:
    documents: int
    indexed_documents: int
    chunks: int


def _info(doc: Document) -> DocumentInfo:
    return DocumentInfo(
        doc.id, doc.filename, doc.file_type, doc.size_bytes, doc.status, doc.error_message,
        doc.page_count, doc.chunk_count, doc.created_at,
    )


class DocumentService:
    def __init__(self, settings: Settings, providers, session_factory, vector_store: VectorStore, chunker: Chunker):
        self.settings = settings
        self._providers = providers
        self._sf = session_factory
        self._store = vector_store
        self._chunker = chunker

    def upload(self, filename: str, data: bytes, progress: ProgressCallback | None = None) -> UploadResult:
        """Validate and index one file. Raises AppError for rejected files; processing failures
        are recorded on the document (status ``failed``) and re-raised."""
        notify = progress or (lambda status, detail: None)
        upload = validate_upload(filename, data, self.settings.max_upload_bytes)

        with session_scope(self._sf) as session:
            existing = session.execute(
                select(Document).where(Document.sha256 == upload.sha256, Document.status == "indexed")
            ).scalars().first()
            if existing is not None:
                return UploadResult(_info(existing), duplicate=True)

        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        path = new_storage_path(self.settings.upload_dir, upload.extension)
        notify("uploading", "Saving file")
        with open(path, "xb") as handle:
            handle.write(data)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

        with session_scope(self._sf) as session:
            document = Document(
                filename=upload.filename,
                stored_name=path.name,
                file_type=upload.file_type,
                size_bytes=upload.size_bytes,
                sha256=upload.sha256,
                status="uploading",
            )
            session.add(document)
            session.flush()
            document_id = document.id

        try:
            self._set_status(document_id, "processing")
            notify("processing", "Reading text")
            extracted = extract_document(data, upload.file_type, max_pages=self.settings.max_pdf_pages)
            chunks = self._chunker.chunk(extracted)
            if not chunks:
                raise AppError("No chunks", user_message="No readable text was found in this document.")

            self._set_status(document_id, "embedding")
            notify("embedding", f"Embedding {len(chunks)} passages")
            vectors = self._providers.embedder.embed_documents([c.text for c in chunks])

            with session_scope(self._sf) as session:
                self._store.add_chunks(session, document_id, chunks, vectors)
                document = session.get(Document, document_id)
                document.status = "indexed"
                document.chunk_count = len(chunks)
                document.page_count = extracted.page_count
                document.error_message = None
                info = _info(document)
            notify("indexed", f"{len(chunks)} passages indexed")
            return UploadResult(info)
        except Exception as exc:
            user_message = exc.user_message if isinstance(exc, AppError) else "Processing failed unexpectedly."
            if not isinstance(exc, AppError):
                log.exception("Document processing failed")
            self._fail(document_id, user_message)
            path.unlink(missing_ok=True)
            notify("failed", user_message)
            raise

    def get_document(self, document_id: str) -> DocumentInfo | None:
        with session_scope(self._sf) as session:
            document = session.get(Document, document_id)
            return _info(document) if document is not None else None

    def list_documents(self) -> list[DocumentInfo]:
        with session_scope(self._sf) as session:
            rows = session.execute(select(Document).order_by(Document.created_at.desc())).scalars()
            return [_info(doc) for doc in rows]

    def indexed_documents(self) -> list[DocumentInfo]:
        return [d for d in self.list_documents() if d.status == "indexed"]

    def stats(self) -> KnowledgeStats:
        with session_scope(self._sf) as session:
            total = session.execute(select(func.count(Document.id))).scalar_one()
            indexed = session.execute(
                select(func.count(Document.id)).where(Document.status == "indexed")
            ).scalar_one()
            chunks = session.execute(select(func.count(DocumentChunk.id))).scalar_one()
            return KnowledgeStats(int(total), int(indexed), int(chunks))

    def delete(self, document_id: str) -> None:
        with session_scope(self._sf) as session:
            document = session.get(Document, document_id)
            if document is None:
                return
            stored_name = document.stored_name
            self._store.delete_document(session, document_id)
            session.delete(document)
        if stored_name:
            (self.settings.upload_dir / stored_name).unlink(missing_ok=True)

    def _set_status(self, document_id: str, status: str) -> None:
        with session_scope(self._sf) as session:
            session.get(Document, document_id).status = status

    def _fail(self, document_id: str, message: str) -> None:
        try:
            with session_scope(self._sf) as session:
                document = session.get(Document, document_id)
                self._store.delete_document(session, document_id)
                document.status = "failed"
                document.error_message = message
                document.chunk_count = 0
                document.stored_name = None
        except AppError:
            log.error("Could not record failure for document %s", document_id)
