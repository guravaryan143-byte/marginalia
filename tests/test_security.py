import pytest

from app.core.errors import FileTooLargeError, InvalidFilenameError, UnsupportedFileError, UploadError
from app.core.security import new_storage_path, sanitize_filename, validate_upload
from tests.pdfs import make_pdf

MB = 1024 * 1024


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("C:\\Users\\me\\notes.txt", "notes.txt"),
        ("my report (final).PDF", "my report (final).PDF"),
        ("bad<>:\"|?*name.md", "bad_______name.md"),
    ],
)
def test_filename_sanitising(raw, expected):
    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", "..", "...", "a\x00b.txt", "///", "   "])
def test_dangerous_filenames_are_rejected(raw):
    with pytest.raises(InvalidFilenameError):
        sanitize_filename(raw)


def test_long_filenames_are_truncated_but_keep_the_extension():
    name = sanitize_filename("x" * 400 + ".pdf")
    assert len(name) <= 120 and name.endswith(".pdf")


def test_valid_pdf_and_text_pass():
    pdf = validate_upload("a.pdf", make_pdf(["hello"]), MB)
    assert (pdf.file_type, pdf.extension, len(pdf.sha256)) == ("pdf", ".pdf", 64)
    assert validate_upload("a.md", "# Title\ntext".encode(), MB).file_type == "markdown"
    assert validate_upload("a.txt", "héllo".encode(), MB).file_type == "text"


@pytest.mark.parametrize("name", ["virus.exe", "page.html", "archive.zip", "noextension", "doc.pdf.exe"])
def test_unsupported_types_are_rejected(name):
    with pytest.raises(UnsupportedFileError):
        validate_upload(name, b"data", MB)


def test_oversized_and_empty_files_are_rejected():
    with pytest.raises(FileTooLargeError):
        validate_upload("a.txt", b"x" * (MB + 1), MB)
    with pytest.raises(UploadError):
        validate_upload("a.txt", b"", MB)


def test_content_must_match_the_declared_type():
    with pytest.raises(UnsupportedFileError):
        validate_upload("fake.pdf", b"this is not a pdf", MB)
    with pytest.raises(UnsupportedFileError):
        validate_upload("bin.txt", b"abc\x00\x01\x02", MB)
    with pytest.raises(UnsupportedFileError):
        validate_upload("latin.txt", "café".encode("latin-1"), MB)


def test_storage_path_stays_inside_upload_dir_and_ignores_user_names(tmp_path):
    path = new_storage_path(tmp_path, ".pdf")
    assert tmp_path.resolve() in path.parents and path.suffix == ".pdf"
    assert new_storage_path(tmp_path, ".pdf") != path
