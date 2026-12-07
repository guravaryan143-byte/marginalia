from __future__ import annotations

import streamlit as st

from app.ui.api_client import ApiError, AuthRequired
from app.ui.components import page_header, render_sources, tiles


def render(api, info) -> None:
    page_header("Knowledge", "Search your indexed passages directly, without asking the model. Useful for checking what a question will find.")
    stats = api.stats()
    st.html(tiles([("Documents indexed", str(stats.indexed_documents)), ("Passages searchable", f"{stats.chunks:,}")]))

    with st.form("knowledge_search", border=False):
        query = st.text_input("Search passages", placeholder="Find the section about…", max_chars=500)
        submitted = st.form_submit_button("Search", type="primary", icon=":material/search:")
    if not submitted:
        return
    if not query.strip():
        st.info("Enter a few words to search for.")
        return
    problem = info.embedding_problem
    if problem:
        st.warning(problem, icon=":material/key:")
        return
    scope = st.session_state.doc_scope or None
    try:
        with st.spinner("Searching…"):
            results = api.search(
                query.strip(),
                document_ids=scope,
                top_k=st.session_state.top_k_override,
                threshold=st.session_state.threshold_override,
            )
    except AuthRequired:
        raise
    except ApiError as exc:
        st.error(exc.user_message)
        return
    if not results:
        st.info("No passages matched. Try different words, or lower the similarity threshold in Settings.")
        return
    render_sources(results, show_cited=False, expanded=True)
