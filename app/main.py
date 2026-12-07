"""Streamlit entry point: python -m streamlit run app/main.py

The UI is a client of the FastAPI backend (API_BASE_URL). It never opens the database or calls an AI
provider, so it holds no API keys; after sign-in it keeps only a short-lived token in this browser
session's server-side state.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.config.frontend import get_frontend_settings  # noqa: E402
from app.core.errors import AppError, ConfigurationError  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.ui import api_client, components, state  # noqa: E402
from app.ui.api_client import ApiClient, ApiError, AuthRequired, BackendUnavailable  # noqa: E402
from app.ui.effects import inject_effects  # noqa: E402
from app.ui.pages import chat, documents, history, knowledge, settings as settings_page  # noqa: E402
from app.ui.theme import inject_theme  # noqa: E402

PAGE_RENDERERS = {
    state.DOCUMENTS: documents.render,
    state.KNOWLEDGE: knowledge.render,
    state.HISTORY: history.render,
    state.SETTINGS: settings_page.render,
}


@st.cache_resource(show_spinner=False)
def get_http():
    """One connection pool shared by every browser session."""
    return api_client.build_http_client(get_frontend_settings())


def get_api(settings) -> ApiClient:
    """Per run and per session: carries this session's token. Cached GETs live only as long as one run."""
    return ApiClient(get_http(), settings, token=st.session_state.get("api_token"))


def _fatal(message: str, *, retry: bool = False, name: str = "Marginalia") -> None:
    with st.container(key="window"):
        components.brand(name)
        st.error(message, icon=":material/error:")
        if retry:
            st.button("Try again", icon=":material/refresh:")
    st.stop()


def _login(api: ApiClient, settings) -> None:
    with st.container(key="window"):
        components.brand(settings.app_name)
        components.hero("Welcome back.", "Enter the workspace password to continue.")
        _, middle, _ = st.columns([1, 2, 1])
        with middle:
            with st.form("login", border=False):
                password = st.text_input("Password", type="password", max_chars=200)
                if st.form_submit_button("Unlock", type="primary", width="stretch"):
                    try:
                        token = api.login(password)
                    except ApiError as exc:  # wrong password, rate limited, or the API is down
                        st.error(exc.user_message)
                    else:
                        st.session_state.api_token = token
                        st.rerun()
    st.stop()


def _topbar(api: ApiClient, info) -> None:
    icons = dict(state.PAGES)
    with st.container(key="topbar"):
        left, middle, right = st.columns([2.4, 5.2, 2.4], vertical_alignment="center")
        with left:
            components.brand(info.app_name)
        with middle:
            st.segmented_control(
                "Navigate", [name for name, _ in state.PAGES], key="page", required=True,
                label_visibility="collapsed", format_func=lambda name: f":material/{icons[name]}: {name}",
            )
        with right, st.container(key="status"):
            stats = api.stats()
            ready = not info.runtime_problems
            noun = "document" if stats.indexed_documents == 1 else "documents"
            components.status_chip(ready, f"{stats.indexed_documents} {noun} indexed", "Setup needed")


def _rail() -> None:
    with st.container(key="rail"):
        st.button("New chat", icon=":material/add:", key="rail_new", help="New chat", on_click=state.new_chat)
        st.divider()
        for name, icon in state.PAGES:
            st.button(
                name, icon=f":material/{icon}:", key=f"rail_{name}", help=name,
                type="primary" if st.session_state.page == name else "secondary",
                on_click=state.go, args=(name,),
            )


def main() -> None:
    try:
        settings = get_frontend_settings()
    except ConfigurationError as exc:
        st.set_page_config(page_title="Marginalia", page_icon=":material/auto_stories:", layout="wide")
        inject_theme()
        _fatal(exc.user_message)
        return

    st.set_page_config(
        page_title=settings.app_name, page_icon=":material/auto_stories:", layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_theme()
    inject_effects()
    configure_logging(settings.log_level)
    api = get_api(settings)

    slots = None
    try:
        if api.auth_required() and not api.has_token:
            _login(api, settings)
        info = api.system_info()
        state.init_state(info)

        with st.container(key="window"):
            _topbar(api, info)
            with st.container(key="shell"):
                rail_col, body_col = st.columns([1, 16], gap="small")
                with rail_col:
                    _rail()
                with body_col, st.container(key="content"):
                    if st.session_state.page == state.CHAT:
                        slots = chat.render(api, info)
                    else:
                        PAGE_RENDERERS[st.session_state.page](api, info)

        if st.session_state.page == state.CHAT and slots is not None:
            submission = st.chat_input(
                chat.CHAT_PLACEHOLDER, accept_file="multiple", file_type=documents.FILE_TYPES, max_chars=4000
            )
            queued = st.session_state.pop("queued_prompt", None)
            if submission or queued:
                chat.handle_submission(api, submission or queued, slots)
    except AuthRequired:
        st.session_state.pop("api_token", None)  # expired or revoked: back to the sign-in form
        st.rerun()
    except BackendUnavailable as exc:
        _fatal(exc.user_message, retry=True, name=settings.app_name)
    except AppError as exc:
        st.error(exc.user_message, icon=":material/error:")


main()
