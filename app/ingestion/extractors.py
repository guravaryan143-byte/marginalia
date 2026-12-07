from __future__ import annotations

import logging
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.errors import ExtractionError
from app.ingestion.cleaning import clean_text
from app.models.schemas import ExtractedDocument, ExtractedPage

log = logging.getLogger(__name__)


def extract_document(data: bytes, file_type: str, *, max_pages: int = 500) -> ExtractedDocument:
    """Extract cleaned text per page. Text and Markdown files are a single page-less section."""
    if file_type == "pdf":
        pages = _extract_pdf(data, max_pages)
    elif file_type in ("text", "markdown"):
        pages = [ExtractedPage(None, clean_text(data.decode("utf-8-sig")))]
    else:
        raise ExtractionError(f"Unsupported file type {file_type!r}")
    pages = [p for p in pages if p.text]
    if not pages:
        raise ExtractionError(
            "No extractable text",
            user_message="No readable text was found. Scanned PDFs need OCR before upload.",
        )
    return ExtractedDocument(pages=pages)


def _extract_pdf(data: bytes, max_pages: int) -> list[ExtractedPage]:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError(
                "Encrypted PDF", user_message="This PDF is password-protected and cannot be read."
            )
        if len(reader.pages) > max_pages:
            raise ExtractionError(
                f"{len(reader.pages)} pages exceeds {max_pages}",
                user_message=f"This PDF has more than {max_pages} pages.",
            )
        return [
            ExtractedPage(number, clean_text(page.extract_text() or ""))
            for number, page in enumerate(reader.pages, start=1)
        ]
    except ExtractionError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        log.warning("PDF extraction failed: %s", exc.__class__.__name__, exc_info=True)
        raise ExtractionError(
            "Malformed PDF", user_message="This PDF is damaged or malformed and could not be read."
        ) from exc
