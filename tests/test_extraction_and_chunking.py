import pytest

from app.core.errors import ExtractionError
from app.ingestion.chunking import RecursiveChunker
from app.ingestion.cleaning import clean_text
from app.ingestion.extractors import extract_document
from app.models.schemas import ExtractedDocument, ExtractedPage
from tests.pdfs import make_pdf


def test_pdf_extraction_keeps_page_numbers():
    doc = extract_document(make_pdf(["First page text", "Second page text"]), "pdf")
    assert [(p.page_number, p.text) for p in doc.pages] == [(1, "First page text"), (2, "Second page text")]
    assert doc.page_count == 2


def test_pdf_pages_without_text_are_skipped_but_numbering_is_kept():
    doc = extract_document(make_pdf(["Alpha", " ", "Gamma"]), "pdf")
    assert [p.page_number for p in doc.pages] == [1, 3]


def test_text_and_markdown_extraction():
    assert extract_document("# Title\r\n\r\n\r\n\r\nBody".encode(), "markdown").pages[0].text == "# Title\n\nBody"
    assert extract_document(b"\xef\xbb\xbfplain", "text").pages[0] == ExtractedPage(None, "plain")


def test_corrupt_pdf_raises_a_safe_error():
    with pytest.raises(ExtractionError) as caught:
        extract_document(b"%PDF-1.4\nthis is garbage", "pdf")
    assert "damaged" in caught.value.user_message


def test_pdf_without_text_explains_ocr():
    with pytest.raises(ExtractionError) as caught:
        extract_document(make_pdf([" "]), "pdf")
    assert "OCR" in caught.value.user_message


def test_page_limit_is_enforced():
    with pytest.raises(ExtractionError):
        extract_document(make_pdf(["a", "b", "c"]), "pdf", max_pages=2)


def test_clean_text_repairs_hyphenation_and_whitespace():
    assert clean_text("inter-\nnational   trade\x00\n\n\n\nnext") == "international trade\n\nnext"


def _doc(text, page=1):
    return ExtractedDocument([ExtractedPage(page, text)])


def test_chunks_respect_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "lorem ipsum dolor sit amet " * 12 for i in range(8))
    chunks = RecursiveChunker(300, 60).chunk(_doc(text))
    assert len(chunks) > 3 and all(len(c.text) <= 300 for c in chunks)
    assert any(a.text[-k:] == b.text[:k] for a, b in zip(chunks, chunks[1:]) for k in range(10, 61))


def test_chunk_metadata_is_propagated_and_never_crosses_pages():
    doc = ExtractedDocument([ExtractedPage(1, "word " * 200), ExtractedPage(2, "second page " * 40)])
    chunks = RecursiveChunker(200, 20).chunk(doc)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {c.page_number for c in chunks} == {1, 2}
    assert all("second" not in c.text for c in chunks if c.page_number == 1)


def test_unbroken_text_is_hard_split():
    chunks = RecursiveChunker(100, 20).chunk(_doc("x" * 350))
    assert len(chunks) == 5 and all(len(c.text) <= 100 for c in chunks)


def test_short_text_is_one_chunk():
    assert [c.text for c in RecursiveChunker(500, 50).chunk(_doc("tiny"))] == ["tiny"]


@pytest.mark.parametrize("size,overlap", [(100, 100), (100, 150), (100, -1)])
def test_invalid_chunk_parameters_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        RecursiveChunker(size, overlap)
