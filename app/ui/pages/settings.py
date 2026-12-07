from __future__ import annotations

import streamlit as st

from app.ui.components import key_values, page_header, panel


def _yes_no(flag: bool) -> str:
    return "Configured" if flag else "Not set"


def render(api, info) -> None:
    s = info
    page_header("Settings", "What this workspace is running on. Change values in your .env file and restart; secrets are never shown.")

    left, right = st.columns(2, gap="large")
    with left:
        panel("Language model", key_values([
            ("Provider", s.llm_provider),
            ("Model", s.llm_model),
            ("Streaming", "On" if s.llm_streaming else "Off"),
            ("Max answer tokens", str(s.llm_max_tokens)),
            ("API key", _yes_no(s.llm_api_key_configured)),
        ]))
        panel("Embeddings", key_values([
            ("Provider", s.embedding_provider),
            ("Model", s.embedding_model),
            ("Dimensions", str(s.embedding_dim)),
            ("API key", {"configured": "Configured", "missing": "Not set"}.get(s.embedding_api_key_status, "Not needed")),
        ]))
    with right:
        panel("Storage", key_values([
            ("Database", "PostgreSQL + pgvector" if s.database == "postgresql" else "SQLite (development)"),
            ("Connection", s.database_url),
            ("Max upload", f"{s.max_upload_size_mb} MB"),
        ]))
        panel("Indexing", key_values([
            ("Passage size", f"{s.chunk_size} characters"),
            ("Overlap", f"{s.chunk_overlap} characters"),
            ("Reranking", "Maximal marginal relevance" if s.rerank == "mmr" else "Off"),
        ]))

    ready = api.ready()
    checks = ready.get("checks", {})
    panel("Backend", key_values([
        ("API", f"v{s.version} at {api.base_url}"),
        ("Status", str(ready.get("status", "unknown")).title()),
        ("Database", str(checks.get("database", "unknown")).upper()),
        ("Schema", str(checks.get("schema", "unknown")).upper()),
    ]))

    st.html("<h3 style='margin:.4rem 0 .2rem'>This session</h3>")
    st.caption("These sliders change retrieval for your current browser session only.")
    a, b = st.columns(2, gap="large")
    a.slider("Passages per answer", 1, 20, key="top_k_override")
    b.slider("Minimum similarity", 0.0, 1.0, step=0.05, key="threshold_override")

    if s.auth_required and st.button("Sign out", icon=":material/logout:"):
        st.session_state.pop("api_token", None)
        st.rerun()
