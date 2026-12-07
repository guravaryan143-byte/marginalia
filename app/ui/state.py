"""Per-browser-session UI state. Nothing here is shared between users."""

from __future__ import annotations

import streamlit as st

from app.ui.api_client import ApiError

CHAT, DOCUMENTS, KNOWLEDGE, HISTORY, SETTINGS = "Chat", "Documents", "Knowledge", "History", "Settings"
PAGES = [
    (CHAT, "forum"),
    (DOCUMENTS, "description"),
    (KNOWLEDGE, "search"),
    (HISTORY, "history"),
    (SETTINGS, "tune"),
]


def request_page(page: str) -> None:
    """Navigate from inside the script body (callbacks can set ``page`` directly)."""
    st.session_state["_goto"] = page


def init_state(info) -> None:
    target = st.session_state.pop("_goto", None)
    if target:
        st.session_state.page = target
    defaults = {
        "page": CHAT,
        "messages": [],
        "conversation_id": None,
        "doc_scope": [],
        "queued_prompt": None,
        "last_retrieval": None,
        "uploader_nonce": 0,
        "upload_report": [],
        "top_k_override": info.top_k,
        "threshold_override": info.similarity_threshold,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def go(page: str) -> None:
    st.session_state.page = page


def new_chat() -> None:
    st.session_state.conversation_id = None
    st.session_state.messages = []
    st.session_state.last_retrieval = None
    st.session_state.page = CHAT


def open_conversation(api, conversation_id: str) -> None:
    try:
        stored = api.get_conversation(conversation_id)
    except ApiError as exc:
        st.toast(exc.user_message, icon=":material/error:")
        return
    st.session_state.conversation_id = conversation_id
    st.session_state.messages = [
        {"role": m.role, "content": m.content, "sources": m.sources} for m in stored
    ]
    st.session_state.last_retrieval = None
    st.session_state.page = CHAT


def queue_prompt(text: str) -> None:
    st.session_state.queued_prompt = text
