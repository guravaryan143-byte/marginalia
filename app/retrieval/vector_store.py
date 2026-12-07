"""Vector stores. ``VectorStore`` is the seam; PostgreSQL + pgvector is the production backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from sqlalchemy import Engine, bindparam, delete, func, select, text
from sqlalchemy.orm import Session

from app.models.schemas import Chunk, RetrievedChunk
from app.models.tables import Document, DocumentChunk


class VectorStore(ABC):
    def add_chunks(
        self, session: Session, document_id: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        session.add_all(
            DocumentChunk(
                document_id=document_id,
                chunk_index=chunk.index,
                page_number=chunk.page_number,
                text=chunk.text,
                embedding=np.asarray(vector, dtype=np.float32),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        )

    def delete_document(self, session: Session, document_id: str) -> None:
        session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))

    def count(self, session: Session, document_ids: Sequence[str] | None = None) -> int:
        stmt = (
            select(func.count(DocumentChunk.id))
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == "indexed")
        )
        if document_ids:
            stmt = stmt.where(Document.id.in_(list(document_ids)))
        return int(session.execute(stmt).scalar_one())

    @abstractmethod
    def search(
        self,
        session: Session,
        query: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[str] | None = None,
        with_embeddings: bool = False,
    ) -> list[RetrievedChunk]:
        """Return up to ``limit`` indexed chunks ordered by cosine similarity (best first)."""


class NumpyVectorStore(VectorStore):
    """Exact cosine search in memory. For SQLite development and small corpora."""

    def search(self, session, query, *, limit, document_ids=None, with_embeddings=False):
        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.page_number,
                DocumentChunk.chunk_index,
                DocumentChunk.text,
                DocumentChunk.embedding,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == "indexed")
        )
        if document_ids:
            stmt = stmt.where(Document.id.in_(list(document_ids)))
        rows = session.execute(stmt).all()
        if not rows:
            return []
        matrix = np.vstack([row.embedding for row in rows]).astype(np.float32)
        q = np.asarray(query, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(q) or 1.0)
        scores = (matrix @ q) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-scores)[:limit]
        return [
            RetrievedChunk(
                chunk_id=rows[i].id,
                document_id=rows[i].document_id,
                filename=rows[i].filename,
                page=rows[i].page_number,
                chunk_index=rows[i].chunk_index,
                text=rows[i].text,
                score=float(scores[i]),
                embedding=matrix[i] if with_embeddings else None,
            )
            for i in order
        ]


class PgVectorStore(VectorStore):
    """Cosine search inside PostgreSQL using the pgvector ``<=>`` operator and an HNSW index."""

    def search(self, session, query, *, limit, document_ids=None, with_embeddings=False):
        literal = "[" + ",".join(f"{float(x):.8g}" for x in query) + "]"
        extra = ", CAST(c.embedding AS text) AS emb_text" if with_embeddings else ""
        where = "AND c.document_id IN :ids" if document_ids else ""
        stmt = text(
            f"""
            SELECT c.id, c.document_id, d.filename, c.page_number, c.chunk_index, c.text,
                   1 - (c.embedding <=> CAST(:q AS vector)) AS score{extra}
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'indexed' {where}
            ORDER BY c.embedding <=> CAST(:q AS vector)
            LIMIT :limit
            """
        )
        params: dict = {"q": literal, "limit": limit}
        if document_ids:
            stmt = stmt.bindparams(bindparam("ids", expanding=True))
            params["ids"] = list(document_ids)
        rows = session.execute(stmt, params).all()
        return [
            RetrievedChunk(
                chunk_id=row.id,
                document_id=row.document_id,
                filename=row.filename,
                page=row.page_number,
                chunk_index=row.chunk_index,
                text=row.text,
                score=float(row.score),
                embedding=(
                    np.asarray(row.emb_text.strip("[]").split(","), dtype=np.float32)
                    if with_embeddings
                    else None
                ),
            )
            for row in rows
        ]


def create_vector_store(engine: Engine) -> VectorStore:
    return PgVectorStore() if engine.dialect.name == "postgresql" else NumpyVectorStore()
