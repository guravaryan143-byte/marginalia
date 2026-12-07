"""Upload, list, inspect and delete documents through the HTTP API."""

import io

import pytest

from tests.api_support import REFUND, SHIPPING, upload_text
from tests.fakes import FakeEmbedder
from tests.pdfs import make_pdf


def _files(upload_dir):
    return sorted(p.name for p in upload_dir.iterdir()) if upload_dir.exists() else []


def test_upload_text_returns_201_with_real_index_metadata(client):
    r = upload_text(client, "refunds.txt", REFUND)
    assert r.status_code == 201
    body = r.json()
    assert (body["filename"], body["file_type"], body["status"], body["duplicate"]) == ("refunds.txt", "text", "indexed", False)
    assert body["chunk_count"] == 1 and body["size_bytes"] == len(REFUND) and body["error_message"] is None


def test_upload_pdf_and_markdown(client):
    pdf = client.post("/api/v1/documents", files={"file": ("p.pdf", make_pdf(["Refund rules.", "Shipping rules."]), "application/pdf")})
    assert pdf.status_code == 201 and pdf.json()["page_count"] == 2 and pdf.json()["chunk_count"] == 2
    md = client.post("/api/v1/documents", files={"file": ("notes.md", b"# Title\n\nSome notes here.", "text/markdown")})
    assert md.status_code == 201 and md.json()["file_type"] == "markdown"


def test_duplicate_upload_returns_200_and_the_same_document(client, api):
    first = upload_text(client, "a.txt", REFUND).json()
    batches = len(client.providers.embedder.batches)
    second = upload_text(client, "renamed.txt", REFUND)
    assert second.status_code == 200 and second.json()["duplicate"] and second.json()["id"] == first["id"]
    assert len(client.providers.embedder.batches) == batches  # not embedded again


def test_list_get_and_delete_cycle(client):
    a = upload_text(client, "a.txt", REFUND).json()
    b = upload_text(client, "b.txt", SHIPPING).json()
    listing = client.get("/api/v1/documents").json()
    assert listing["total"] == 2 and [d["id"] for d in listing["items"]] == [b["id"], a["id"]]  # newest first
    assert client.get(f"/api/v1/documents/{a['id']}").json()["status"] == "indexed"
    stored = _files(client.settings.upload_dir)
    assert len(stored) == 2
    assert client.delete(f"/api/v1/documents/{a['id']}").status_code == 204
    assert client.get(f"/api/v1/documents/{a['id']}").status_code == 404
    assert client.delete(f"/api/v1/documents/{a['id']}").status_code == 404
    assert client.get("/api/v1/knowledge/stats").json() == {"documents": 1, "indexed_documents": 1, "chunks": 1}
    assert len(_files(client.settings.upload_dir)) == 1  # the stored file was removed too


@pytest.mark.parametrize("bad_id", ["nope", "../../etc/passwd", "1234", "00000000-0000-0000-0000-00000000000g"])
def test_malformed_document_ids_are_rejected_before_any_lookup(client, bad_id):
    assert client.get(f"/api/v1/documents/{bad_id}").status_code in (404, 422)
    assert client.delete(f"/api/v1/documents/{bad_id}").status_code in (404, 422)


def test_unknown_but_well_formed_id_is_a_clean_404(client):
    r = client.get("/api/v1/documents/00000000-0000-4000-8000-000000000000")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    "name,data,ctype,status,code",
    [
        ("virus.exe", b"MZ\x90\x00", "application/octet-stream", 415, "unsupported_file"),
        ("page.html", b"<script>alert(1)</script>", "text/html", 415, "unsupported_file"),
        ("photo.txt", b"\x89PNG", "image/png", 415, "unsupported_file"),   # declared type not allowed
        ("fake.pdf", b"this is not a pdf", "application/pdf", 415, "unsupported_file"),
        ("binary.txt", b"abc\x00def", "text/plain", 415, "unsupported_file"),
        ("latin1.txt", "caf\xe9".encode("latin-1"), "text/plain", 415, "unsupported_file"),
        ("empty.txt", b"", "text/plain", 400, "upload_error"),
        ("..", b"hello", "text/plain", 400, "invalid_filename"),
    ],
)
def test_invalid_uploads_are_rejected_and_leave_no_trace(client, name, data, ctype, status, code):
    r = client.post("/api/v1/documents", files={"file": (name, data, ctype)})
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert client.get("/api/v1/knowledge/stats").json()["documents"] == 0
    assert _files(client.settings.upload_dir) == []


def test_missing_file_part_is_a_validation_error(client):
    assert client.post("/api/v1/documents", data={"x": "y"}).status_code == 422


@pytest.mark.parametrize(
    "filename,expected",
    [("../../etc/passwd.txt", "passwd.txt"), ("..\\..\\windows\\evil.txt", "evil.txt"),
     ("/abs/path/notes.txt", "notes.txt"), ("a<b>|c?.txt", "a_b__c_.txt")],
)
def test_malicious_filenames_never_reach_the_filesystem(client, tmp_path, filename, expected):
    r = upload_text(client, filename, "Harmless searchable content here.")
    assert r.status_code == 201 and r.json()["filename"] == expected
    names = _files(client.settings.upload_dir)
    assert len(names) == 1 and expected not in names[0]            # server-chosen uuid name
    assert not (tmp_path / "passwd.txt").exists() and not (tmp_path.parent / "passwd.txt").exists()


def test_upload_over_the_limit_is_413_by_content_length(api):
    with api(max_upload_size_mb=1) as (c, _):
        r = c.post("/api/v1/documents", files={"file": ("big.txt", b"a " * 1_600_000, "text/plain")})  # ~3.2 MB
        assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"
        assert c.get("/api/v1/knowledge/stats").json()["documents"] == 0


def test_upload_slightly_over_the_limit_is_rejected_by_the_route(api):
    with api(max_upload_size_mb=1) as (c, _):
        r = c.post("/api/v1/documents", files={"file": ("big.txt", b"a " * 600_000, "text/plain")})  # ~1.2 MB
        assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"
        assert "1 MB" in r.json()["error"]["message"]


def test_upload_under_the_limit_succeeds(api):
    with api(max_upload_size_mb=1) as (c, _):
        assert upload_text(c, "ok.txt", "word " * 1000).status_code == 201


def test_embedding_failure_is_a_502_and_the_document_is_marked_failed(api):
    class Failing(FakeEmbedder):
        def _embed_batch(self, texts):
            raise RuntimeError("provider exploded with key sk-internal-123")

    with api(embedder=Failing(512)) as (c, _):
        r = upload_text(c, "a.txt", REFUND)
        assert r.status_code == 502 and r.json()["error"]["code"] == "embedding_failed"
        assert "sk-internal-123" not in r.text and "RuntimeError" not in r.text
        (doc,) = c.get("/api/v1/documents").json()["items"]
        assert doc["status"] == "failed" and "embed" in doc["error_message"].lower() and doc["chunk_count"] == 0
        assert _files(c.settings.upload_dir) == []
        assert c.get("/api/v1/knowledge/stats").json()["chunks"] == 0


def test_unreadable_pdf_is_a_422_with_guidance(client):
    r = client.post("/api/v1/documents", files={"file": ("scan.pdf", make_pdf([" "]), "application/pdf")})
    assert r.status_code == 422 and "OCR" in r.json()["error"]["message"]


def test_missing_embedding_key_gives_an_actionable_503(api):
    from tests.api_support import make_settings  # noqa: F401
    with api(embedding_api_key=None, llm_api_key=None) as (c, _):
        # real providers are not injected here, so the real factory reports the missing key
        c.app_ref.state.container.providers = __import__("app.services.container", fromlist=["Providers"]).Providers(c.settings)
        c.app_ref.state.container.documents._providers = c.app_ref.state.container.providers
        r = upload_text(c, "a.txt", REFUND)
        assert r.status_code == 503 and "EMBEDDING_API_KEY" in r.json()["error"]["message"]
