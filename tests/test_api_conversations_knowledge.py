"""Conversation CRUD and the knowledge endpoints."""

import pytest
from sqlalchemy import func, select

from app.database.engine import session_scope
from app.models.tables import Message
from tests.api_support import REFUND, SHIPPING, upload_text
from tests.fakes import FakeLLM


def test_create_list_get_delete_conversation(api):
    with api(llm=FakeLLM("Answer [1].")) as (c, _):
        created = c.post("/api/v1/conversations", json={"title": "  My topic  "})
        assert created.status_code == 201
        conv = created.json()
        assert conv["title"] == "My topic" and conv["message_count"] == 0
        assert c.post("/api/v1/conversations").json()["title"] == "New chat"      # body is optional

        upload_text(c, "refunds.txt", REFUND)
        chat = c.post("/api/v1/chat", json={"message": "refund within thirty days", "conversation_id": conv["id"]}).json()
        detail = c.get(f"/api/v1/conversations/{conv['id']}").json()
        assert detail["message_count"] == 2 and [m["role"] for m in detail["messages"]] == ["user", "assistant"]
        assert detail["messages"][1]["sources"][0]["filename"] == "refunds.txt"
        assert chat["conversation_id"] == conv["id"]

        listing = c.get("/api/v1/conversations").json()
        assert listing["total"] == 2 and listing["items"][0]["id"] == conv["id"]   # two conversations; the one just used is first

        assert c.delete(f"/api/v1/conversations/{conv['id']}").status_code == 204
        assert c.get(f"/api/v1/conversations/{conv['id']}").status_code == 404
        assert c.delete(f"/api/v1/conversations/{conv['id']}").status_code == 404
        container = c.app_ref.state.container
        with session_scope(container.session_factory) as s:
            assert s.execute(select(func.count(Message.id))).scalar_one() == 0        # messages cascade


@pytest.mark.parametrize("limit,status", [(1, 200), (200, 200), (0, 422), (201, 422), ("x", 422)])
def test_conversation_list_limit_is_bounded(client, limit, status):
    assert client.get("/api/v1/conversations", params={"limit": limit}).status_code == status


def test_conversation_inputs_are_validated(client):
    assert client.post("/api/v1/conversations", json={"title": "x" * 201}).status_code == 422
    assert client.post("/api/v1/conversations", json={"unknown": 1}).status_code == 422
    for bad in ("nope", "1234"):
        assert client.get(f"/api/v1/conversations/{bad}").status_code == 422
    assert client.get("/api/v1/conversations/00000000-0000-4000-8000-000000000000").status_code == 404


def test_knowledge_stats_reflect_real_state(client):
    assert client.get("/api/v1/knowledge/stats").json() == {"documents": 0, "indexed_documents": 0, "chunks": 0}
    upload_text(client, "a.txt", REFUND)
    upload_text(client, "b.txt", SHIPPING)
    assert client.get("/api/v1/knowledge/stats").json() == {"documents": 2, "indexed_documents": 2, "chunks": 2}


def test_knowledge_search_ranks_real_passages_without_calling_the_llm(api):
    llm = FakeLLM("should never be called")
    with api(llm=llm) as (c, _):
        a = upload_text(c, "refunds.txt", REFUND).json()
        upload_text(c, "shipping.txt", SHIPPING)
        r = c.post("/api/v1/knowledge/search", json={"query": "refund within thirty days"})
        assert r.status_code == 200
        results = r.json()["results"]
        assert results[0]["filename"] == "refunds.txt" and results[0]["number"] == 1 and results[0]["cited"] is False
        assert [x["score"] for x in results] == sorted((x["score"] for x in results), reverse=True)
        scoped = c.post("/api/v1/knowledge/search", json={"query": "refund", "document_ids": [a["id"]], "threshold": 0}).json()
        assert {x["filename"] for x in scoped["results"]} == {"refunds.txt"}
        assert c.post("/api/v1/knowledge/search", json={"query": "quantum chromodynamics zebra"}).json()["results"] == []
        assert llm.calls == []


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "x" * 501}, {}, {"query": "ok", "top_k": 99}])
def test_knowledge_search_validation(client, payload):
    assert client.post("/api/v1/knowledge/search", json=payload).status_code == 422


def test_sql_injection_strings_are_just_text(client):
    upload_text(client, "a.txt", REFUND)
    for evil in ("'; DROP TABLE documents; --", "\" OR 1=1 --", "refund' UNION SELECT * FROM messages --"):
        assert client.post("/api/v1/knowledge/search", json={"query": evil, "threshold": 0}).status_code == 200
        assert client.post("/api/v1/chat", json={"message": evil}).status_code == 200
        assert client.post("/api/v1/conversations", json={"title": evil}).status_code == 201
        assert upload_text(client, evil[:20] + ".txt", evil + " plus some words to index").status_code in (201, 200)
    assert client.get("/api/v1/knowledge/stats").json()["documents"] >= 1      # tables intact
    assert client.get("/api/v1/documents").status_code == 200


def test_system_info_is_complete_and_contains_no_secrets(client):
    info = client.get("/api/v1/system/info").json()
    assert info["database"] == "sqlite" and info["llm_api_key_configured"] is True
    assert info["embedding_api_key_status"] == "configured" and info["runtime_problems"] == []
    assert "test-llm-key" not in str(info) and "test-embedding-key" not in str(info)
    assert (info["top_k"], info["similarity_threshold"]) == (3, 0.1)
