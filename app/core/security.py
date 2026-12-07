"""Upload validation and safe file handling."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import (
    FileTooLargeError,
    InvalidFilenameError,
    UnsupportedFileError,
    UploadError,
)

ALLOWED_TYPES = {".pdf": "pdf", ".txt": "text", ".md": "markdown", ".markdown": "markdown"}
_MAX_NAME_LENGTH = 120
_UNSAFE_CHARS = re.compile(r"[^\w\-. ()\[\]]", re.UNICODE)


@dataclass(frozen=True)
class ValidatedUpload:
    filename: str
    extension: str
    file_type: str
    size_bytes: int
    sha256: str


def sanitize_filename(raw: str) -> str:
    """Reduce an uploaded file name to a safe display name (never used as a path)."""
    if not raw or "\x00" in raw:
        raise InvalidFilenameError("Empty or null-byte file name")
    name = unicodedata.normalize("NFKC", raw).replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C")
    name = _UNSAFE_CHARS.sub("_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name or set(name) <= {"_", "."}:
        raise InvalidFilenameError("File name is empty after sanitising")
    if len(name) > _MAX_NAME_LENGTH:
        stem, dot, ext = name.rpartition(".")
        keep = _MAX_NAME_LENGTH - len(ext) - 1
        name = f"{stem[:keep]}.{ext}" if dot and len(ext) < 10 else name[:_MAX_NAME_LENGTH]
    return name


def validate_upload(filename: str, data: bytes, max_bytes: int) -> ValidatedUpload:
    """Check name, extension, size and that the content matches the declared type."""
    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower()
    file_type = ALLOWED_TYPES.get(extension)
    if file_type is None:
        raise UnsupportedFileError(f"Extension {extension!r} is not allowed")
    if not data:
        raise UploadError("Empty file", user_message="This file is empty.")
    if len(data) > max_bytes:
        raise FileTooLargeError(
            f"{len(data)} bytes exceeds {max_bytes}",
            user_message=f"This file is larger than the {max_bytes // (1024 * 1024)} MB upload limit.",
        )
    if file_type == "pdf":
        if b"%PDF-" not in data[:1024]:
            raise UnsupportedFileError(
                "Missing PDF header", user_message="This file is not a valid PDF."
            )
    else:
        head = data[:8192]
        if b"\x00" in head:
            raise UnsupportedFileError(
                "Binary content in text file",
                user_message="This file looks binary, not text.",
            )
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise UnsupportedFileError(
                "Not UTF-8", user_message="Text files must be UTF-8 encoded."
            ) from None
    return ValidatedUpload(
        filename=safe_name,
        extension=extension,
        file_type=file_type,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def new_storage_path(upload_dir: Path, extension: str) -> Path:
    """A server-chosen path inside ``upload_dir``; the user's file name never reaches the disk."""
    base = upload_dir.resolve()
    target = (base / f"{uuid.uuid4().hex}{extension}").resolve()
    if base not in target.parents:
        raise UploadError("Resolved path escapes the upload directory")
    return target
