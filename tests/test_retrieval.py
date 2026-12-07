import pytest

from app.core.errors import ConfigurationError, RetrievalError
from app.database.engine import session_scope
from app.models.tables import Document, DocumentChunk
from app.retrieval.rerank import mmr_rerank
from app.models.schemas import RetrievedChunk
from tests.fakes import FakeEmbedder, FakeLLM, Providers
from app.services.container import build_container

DOCS = {
    "refunds.txt": "Customers may request a refund within thirty days of purchase.",
    "shipping.txt": "Standard shipping is free for orders above fifty dollars.",
    "security.txt": "All remote work must use the company VPN and disk encryption.",
}


def _load(container, docs=DOCS):
    return {name: container.documents.upload(name, text.encode()).document for name, text in docs.items()}


def test_search_returns_best_match_first_with_full_metadata(container):
    _load(container)
    results = container.retriever.retrieve("refund within thirty days")
    assert results[0].filename == "refunds.txt" and results[0].score > 0.5
    first = results[0]
    assert first.document_id and first.chunk_id and first.chunk_index == 0 and first.page is None
    assert first.text.startswith("Customers may request")
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_top_k_limits_results(container):
    _load(container)
    assert len(container.retriever.retrieve("the", top_k=2, threshold=0.0)) == 2
    assert len(container.retriever.retrieve("the", top_k=1, threshold=0.0)) == 1


def test_similarity_threshold_filters_weak_matches(container):
    _load(container)
    assert container.retriever.retrieve("quantum chromodynamics zebra") == []
    assert len(container.retriever.retrieve("quantum zebra", threshold=-1.0, top_k=3)) == 3


def test_metadata_filter_restricts_to_chosen_documents(container):
    docs = _load(container)
    only_shipping = container.retriever.retrieve("refund", document_ids=[docs["shipping.txt"].id], threshold=0.0)
    assert {r.filename for r in only_shipping} == {"shipping.txt"}


def test_pdf_page_numbers_flow_into_results(container):
    from tests.pdfs import make_pdf
    container.documents.upload("policy.pdf", make_pdf(["Refund rules apply", "Shipping costs vary by region"]))
    hit = container.retriever.retrieve("shipping costs region")[0]
    assert (hit.filename, hit.page) == ("policy.pdf", 2)


def test_failed_or_deleted_documents_are_never_searchable(container):
    docs = _load(container)
    container.documents.delete(docs["refunds.txt"].id)
    assert all(r.filename != "refunds.txt" for r in container.retriever.retrieve("refund", threshold=-1.0))
    with session_scope(container.session_factory) as session:
        doc = session.get(Document, docs["shipping.txt"].id)
        doc.status = "failed"
    assert all(r.filename != "shipping.txt" for r in container.retriever.retrieve("shipping", threshold=-1.0))


def test_has_content_reflects_the_index(container):
    assert container.retriever.has_content() is False
    docs = _load(container, {"a.txt": DOCS["refunds.txt"]})
    assert container.retriever.has_content() and container.retriever.has_content([docs["a.txt"].id])
    assert container.retriever.has_content(["missing-id"]) is False


def test_mmr_prefers_diverse_results_over_near_duplicates():
    def chunk(i, score, vec):
        import numpy as np
        return RetrievedChunk(str(i), "d", "f", None, i, f"c{i}", score, np.asarray(vec, dtype=float))

    candidates = [chunk(0, 0.95, [1, 0]), chunk(1, 0.94, [0.999, 0.04]), chunk(2, 0.80, [0, 1])]
    picked = mmr_rerank([1, 0], candidates, k=2, lambda_=0.5)
    assert [c.chunk_id for c in picked] == ["0", "2"]


def test_mmr_without_embeddings_falls_back_to_rank_order():
    chunks = [RetrievedChunk(str(i), "d", "f", None, i, "t", 1 - i / 10) for i in range(4)]
    assert [c.chunk_id for c in mmr_rerank([1.0], chunks, k=2, lambda_=0.7)] == ["0", "1"]


def test_retriever_with_mmr_enabled_end_to_end(settings, providers):
    container = build_container(settings.model_copy(update={"rerank": "mmr"}), providers)
    _load(container)
    results = container.retriever.retrieve("refund shipping vpn", top_k=2, threshold=0.0)
    assert len(results) == 2 and all(r.embedding is None for r in results)


def test_embedding_service_failure_surfaces_as_an_app_error(settings):
    class NoKey:
        @property
        def embedder(self):
            raise ConfigurationError("missing", user_message="Embedding service is not configured: set EMBEDDING_API_KEY.")
        llm = FakeLLM("x")

    container = build_container(settings, Providers(FakeEmbedder(512), FakeLLM("x")))
    _load(container)
    container.retriever._providers = NoKey()
    with pytest.raises(ConfigurationError):
        container.retriever.retrieve("refund")


def test_unexpected_search_failures_become_retrieval_errors(container):
    _load(container)
    container.retriever._store = None  # simulate a broken backend
    with pytest.raises(RetrievalError):
        container.retriever.retrieve("refund")
