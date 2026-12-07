from __future__ import annotations

from html import escape

import streamlit as st

from app.core.errors import AppError
from app.ui.api_client import ApiError, AuthRequired
from app.ui.components import human_size, page_header, status_badge

FILE_TYPES = ["pdf", "txt", "md", "markdown"]
IN_PROGRESS = {"uploading", "processing", "embedding"}


def ingest_files(api, files) -> list[tuple[str, bool, str]]:
    """Send each file to the API (which indexes it before answering). Returns (name, ok, message) per file."""
    report: list[tuple[str, bool, str]] = []
    for uploaded in files:
        with st.status(f"{uploaded.name}: uploading and indexing…", expanded=True) as status:
            try:
                result = api.upload(uploaded.name, uploaded.getvalue())
            except AuthRequired:
                raise
            except AppError as exc:
                status.update(label=f"{uploaded.name}: failed", state="error")
                st.write(exc.user_message)
                report.append((uploaded.name, False, exc.user_message))
            except Exception:
                status.update(label=f"{uploaded.name}: failed", state="error")
                st.write("The file could not be processed.")
                report.append((uploaded.name, False, "The file could not be processed."))
            else:
                done = "already indexed" if result.duplicate else f"{result.document.chunk_count} passage{'s' if result.document.chunk_count != 1 else ''} indexed"
                status.update(label=f"{uploaded.name}: {done}", state="complete", expanded=False)
                report.append((uploaded.name, True, done))
    return report


def render(api, info) -> None:
    page_header("Documents", "Add PDF, text or Markdown files. Each one is split into passages and indexed so answers can cite it.")

    for name, ok, message in st.session_state.pop("upload_report", []):
        (st.success if ok else st.error)(f"{name}: {message}", icon=":material/check_circle:" if ok else ":material/error:")

    problem = info.embedding_problem
    if problem:
        st.warning(problem, icon=":material/key:")

    nonce = st.session_state.uploader_nonce
    files = st.file_uploader(
        "Upload documents",
        type=FILE_TYPES,
        accept_multiple_files=True,
        key=f"uploader_{nonce}",
        help=f"Up to {info.max_upload_size_mb} MB per file.",
    )
    if files:
        if st.button("Add to knowledge base", type="primary", icon=":material/library_add:", disabled=bool(problem)):
            st.session_state.upload_report = ingest_files(api, files)
            st.session_state.uploader_nonce += 1  # clears the uploader, so a rerun cannot upload the same files twice
            st.rerun()

    head, refresh = st.columns([5, 1], vertical_alignment="center")
    head.html("<h3 style='margin:1.2rem 0 .4rem'>Your library</h3>")
    if refresh.button("Refresh", icon=":material/refresh:", key="refresh_docs"):
        st.rerun()

    documents = api.list_documents()
    if not documents:
        st.info("No documents yet. Upload a file above to start building your knowledge base.", icon=":material/upload_file:")
        return
    if any(doc.status in IN_PROGRESS for doc in documents):
        st.caption("Some documents are still being processed. Use Refresh to update their status.")

    for doc in documents:
        with st.container(key=f"card-doc-{doc.id}"):
            row_info, action = st.columns([6, 1], vertical_alignment="center")
            details = [f'<span class="chip">{escape(doc.file_type.upper())}</span>', f'<span class="chip">{human_size(doc.size_bytes)}</span>']
            if doc.status == "indexed":
                if doc.page_count:
                    details.append(f'<span class="chip">{doc.page_count} page{"s" if doc.page_count != 1 else ""}</span>')
                details.append(f'<span class="chip">{doc.chunk_count} passage{"s" if doc.chunk_count != 1 else ""}</span>')
            row_info.html(
                f'<div class="doc-row"><span class="doc-name">{escape(doc.filename)}</span>{status_badge(doc.status)}</div>'
                f'<div style="margin-top:.4rem">{"".join(details)}</div>'
            )
            if doc.status == "failed" and doc.error_message:
                row_info.caption(doc.error_message)
            with action.popover("Remove", icon=":material/delete:"):
                st.write(f"Remove **{doc.filename}** and its indexed passages?")
                if st.button("Remove document", key=f"del_{doc.id}", type="primary"):
                    try:
                        api.delete_document(doc.id)
                    except AuthRequired:
                        raise
                    except ApiError as exc:
                        if exc.status != 404:  # already removed elsewhere is fine
                            st.error(exc.user_message, icon=":material/error:")
                            continue
                    st.session_state.doc_scope = [d for d in st.session_state.doc_scope if d != doc.id]
                    st.rerun()
