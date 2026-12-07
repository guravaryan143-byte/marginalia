from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from html import escape

import streamlit as st

from app.core.errors import AppError
from app.ui import state
from app.ui.api_client import ApiError, AuthRequired
from app.ui.components import hero, key_values, panel, render_sources, tiles
from app.ui.pages.documents import FILE_TYPES, ingest_files

log = logging.getLogger(__name__)
AVATARS = {"user": ":material/person:", "assistant": ":material/auto_stories:"}
CHAT_PLACEHOLDER = "Ask your documents anything…"


@dataclass
class ChatSlots:
    live: object   # container where a new turn streams in
    empty: object  # placeholder holding the empty state, cleared as soon as a turn starts


def render(api, info) -> ChatSlots:
    """Draw the conversation and context panel. Returns the slots a new turn writes into."""
    ss = st.session_state
    with st.container(key="workspace"):
        main, side = st.columns([2.7, 1.05], gap="large")

    with main:
        title = ss.messages[0]["content"][:70] if ss.messages else "New conversation"
        head, action = st.columns([5, 1.4], vertical_alignment="center")
        head.html(f'<h2 class="page-title" style="margin:0;font-size:1.25rem">{escape(title)}</h2>')
        action.button("New chat", icon=":material/add:", key="new_chat", on_click=state.new_chat,
                      disabled=not ss.messages, width="stretch")
        for problem in info.runtime_problems:
            st.warning(problem, icon=":material/key:")
        for message in ss.messages:
            with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    render_sources(message.get("sources", []))
        empty_slot = st.empty()
        if not ss.messages:
            with empty_slot.container():
                _empty_state(api)
        live = st.container()

    with side, st.container(key="context"):
        _context_panel(api)
    return ChatSlots(live, empty_slot)


def _empty_state(api) -> None:
    hero("Ask your documents anything.", "Search, understand and reason across your knowledge base.")
    documents = api.indexed_documents()
    if not documents:
        _, middle, _ = st.columns([1, 2, 1])
        with middle:
            st.button("Add your first document", icon=":material/upload_file:", type="primary",
                      on_click=state.go, args=(state.DOCUMENTS,), width="stretch", key="cta_docs")
        return
    prompts = [f"Summarize {doc.filename}" for doc in documents[:2]]
    prompts.append(f"What are the key points in {documents[0].filename}?")
    if len(documents) > 1:
        prompts.append("What do my documents have in common, and where do they differ?")
    with st.container(key="suggest"):
        columns = st.columns(2)
        for index, prompt in enumerate(prompts[:4]):
            columns[index % 2].button(prompt, key=f"suggest_{index}", icon=":material/arrow_outward:",
                                      on_click=state.queue_prompt, args=(prompt,), width="stretch")


def _context_panel(api) -> None:
    ss = st.session_state
    stats = api.stats()
    panel("Knowledge", tiles([("Documents indexed", str(stats.indexed_documents)), ("Passages", f"{stats.chunks:,}")]))

    indexed = {doc.id: doc.filename for doc in api.indexed_documents()}
    ss.doc_scope = [doc_id for doc_id in ss.doc_scope if doc_id in indexed]
    if indexed:
        st.multiselect("Search in", options=list(indexed), format_func=indexed.get, key="doc_scope",
                       placeholder="All documents", help="Limit answers to the documents you pick.")

    last = ss.last_retrieval
    if last:
        rows = [("Passages used", str(last["passages"]))]
        if last["best"] is not None:
            rows.append(("Best similarity", f"{last['best']:.2f}"))
        if last["rewritten"]:
            rows.append(("Searched for", last["query"]))
        panel("Latest retrieval", key_values(rows))


def handle_submission(api, submission, slots: ChatSlots) -> None:
    text, files = _unpack(submission)
    slots.empty.empty()
    if files:
        with slots.live:
            report = ingest_files(api, files)
        failed = [f"{name}: {message}" for name, ok, message in report if not ok]
        if not text:
            st.session_state.upload_report = list(report)
            state.request_page(state.DOCUMENTS)
            st.rerun()
        for line in failed:
            st.toast(line, icon=":material/error:")
    if text:
        answer(api, text, slots.live)


def _unpack(submission) -> tuple[str, list]:
    if isinstance(submission, str):
        return submission.strip(), []
    text = getattr(submission, "text", None)
    files = getattr(submission, "files", None)
    if text is None and hasattr(submission, "get"):
        text, files = submission.get("text"), submission.get("files")
    return (text or "").strip(), list(files or [])


def _tokens(events, outcome: dict):
    """Feed st.write_stream with the answer text; collect the conversation id and the final result."""
    for event in events:
        if event.name == "meta":
            st.session_state.conversation_id = event.data["conversation_id"]
        elif event.name == "token":
            yield event.data["text"]
        elif event.name == "done":
            outcome["done"] = event.data
        elif event.name == "error":
            outcome["error"] = event.data.get("message") or "The response could not be generated."
            return


def answer(api, prompt: str, slot) -> None:
    ss = st.session_state
    ss.messages.append({"role": "user", "content": prompt, "sources": []})
    outcome: dict = {}

    with slot:
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            try:
                events = api.stream_chat(
                    prompt,
                    conversation_id=ss.conversation_id,
                    document_ids=ss.doc_scope or None,
                    top_k=ss.top_k_override,
                    threshold=ss.threshold_override,
                )
                # The server retrieves before it answers; the first event arrives when that is done.
                with st.spinner("Searching your documents…"):
                    first = next(events, None)
                if first is not None:
                    st.write_stream(_tokens(itertools.chain([first], events), outcome))
            except AuthRequired:
                raise
            except ApiError as exc:
                if exc.status == 404 and ss.conversation_id:
                    ss.conversation_id = None  # it was deleted elsewhere; the next question starts a new one
                st.error(exc.user_message, icon=":material/error:")
                return
            except AppError as exc:
                st.error(exc.user_message, icon=":material/error:")
                return
            except Exception:
                log.exception("Unexpected failure while answering")
                st.error("The response could not be generated.", icon=":material/error:")
                return
            if "error" in outcome:
                st.error(outcome["error"], icon=":material/error:")
                return
            if "done" not in outcome:
                st.error("The response ended unexpectedly. Please try again.", icon=":material/error:")
                return

    result = outcome["done"]
    if result.get("invalid_citations"):
        log.warning("Removed citation numbers with no matching source: %s", result["invalid_citations"])
    sources = result["message"]["sources"]
    ss.messages.append({"role": "assistant", "content": result["message"]["content"], "sources": sources})
    ss.last_retrieval = {
        "passages": len(sources),
        "best": max((s["score"] for s in sources), default=None),
        "query": result["standalone_query"],
        "rewritten": result["standalone_query"].strip() != prompt.strip(),
    }
    st.rerun()
