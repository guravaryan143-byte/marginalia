from __future__ import annotations

from html import escape

import streamlit as st

from app.ui.api_client import ApiError, AuthRequired
from app.ui.components import page_header
from app.ui.state import open_conversation


def _delete(api, conversation_id: str) -> None:
    try:
        api.delete_conversation(conversation_id)
    except AuthRequired:
        st.session_state.pop("api_token", None)
        return
    except ApiError as exc:
        if exc.status != 404:  # already gone is fine
            st.toast(exc.user_message, icon=":material/error:")
            return
    if st.session_state.conversation_id == conversation_id:
        st.session_state.conversation_id = None
        st.session_state.messages = []
        st.session_state.last_retrieval = None


def render(api, info) -> None:
    page_header("History", "Pick up an earlier conversation. Each one keeps its answers and sources.")
    conversations = api.list_conversations()
    if not conversations:
        st.info("No conversations yet. Ask a question in Chat and it will appear here.", icon=":material/forum:")
        return
    for item in conversations:
        with st.container(key=f"card-conv-{item.id}"):
            text_col, open_col, delete_col = st.columns([6, 1.2, 1.2], vertical_alignment="center")
            stamp = item.updated_at.strftime("%d %b %Y, %H:%M UTC")
            text_col.html(
                f'<div class="doc-name">{escape(item.title)}</div>'
                f'<div class="muted" style="font-size:.85rem">{item.message_count} messages, updated {escape(stamp)}</div>'
            )
            open_col.button("Open", key=f"open_{item.id}", icon=":material/arrow_forward:",
                            on_click=open_conversation, args=(api, item.id))
            with delete_col.popover("Delete", icon=":material/delete:"):
                st.write("Delete this conversation?")
                st.button("Delete conversation", key=f"delconv_{item.id}", type="primary",
                          on_click=_delete, args=(api, item.id))
