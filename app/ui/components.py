"""Reusable presentation pieces. Every dynamic value is HTML-escaped before it reaches st.html."""

from __future__ import annotations

import base64
from html import escape

import streamlit as st

def _data_uri(svg: str) -> str:
    """Inline <svg> is stripped by Streamlit's HTML sanitiser; a data-URI image survives."""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


BRAND_MARK_URI = _data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#0b1412" stroke-width="1.9" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5h9l4 4V20a.5.5 0 0 1-.5.5h-12A.5.5 0 0 1 6 20z"/>'
    '<path d="M15 3.5V8h4"/><path d="M9 12h6M9 15.5h4"/></svg>'
)

HERO_ART_URI = _data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96" fill="none">'
    '<defs><linearGradient id="hg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#e3fbb0"/>'
    '<stop offset=".5" stop-color="#8ef0d6"/><stop offset="1" stop-color="#3cc4b4"/></linearGradient></defs>'
    '<rect x="22" y="14" width="52" height="66" rx="13" fill="#ffffff" fill-opacity=".05" stroke="#ffffff" stroke-opacity=".2" transform="rotate(-9 48 48)"/>'
    '<rect x="22" y="14" width="52" height="66" rx="13" fill="#ffffff" fill-opacity=".08" stroke="#ffffff" stroke-opacity=".3" transform="rotate(5 48 48)"/>'
    '<rect x="22" y="14" width="52" height="66" rx="13" fill="#ffffff" fill-opacity=".15" stroke="#ffffff" stroke-opacity=".42"/>'
    '<path d="M34 34h28M34 56h16" stroke="#ffffff" stroke-opacity=".5" stroke-width="3.2" stroke-linecap="round"/>'
    '<path d="M34 45h28" stroke="#7ee8d0" stroke-width="3.6" stroke-linecap="round"/>'
    '<circle cx="71" cy="21" r="8" fill="url(#hg)"/><path d="M67.5 21h7M71 17.5v7" stroke="#0b1412" stroke-width="1.8" stroke-linecap="round"/></svg>'
)

_STATUS = {
    "indexed": ("ok", "✓", "Indexed"),
    "uploading": ("busy", "●", "Uploading"),
    "processing": ("busy", "●", "Processing"),
    "embedding": ("busy", "●", "Embedding"),
    "failed": ("bad", "!", "Failed"),
}


def brand(name: str) -> None:
    st.html(
        f'<div class="brand"><div class="brand-mark"><img src="{BRAND_MARK_URI}" width="22" height="22" alt=""></div><div>'
        f'<div class="brand-name">{escape(name)}</div><div class="brand-sub">Document intelligence</div></div></div>'
    )


def status_chip(ready: bool, ready_label: str, warn_label: str) -> None:
    cls, label = ("", ready_label) if ready else ("warn", warn_label)
    st.html(f'<span class="status-chip {cls}"><span class="dot"></span>{escape(label)}</span>')


def status_badge(status: str) -> str:
    cls, glyph, label = _STATUS.get(status, ("busy", "●", status.title()))
    return f'<span class="badge {cls}"><span class="glyph">{glyph}</span>{escape(label)}</span>'


def page_header(title: str, lede: str) -> None:
    st.html(f'<h2 class="page-title">{escape(title)}</h2><p class="page-lede">{escape(lede)}</p>')


def tiles(items: list[tuple[str, str]]) -> str:
    cells = "".join(f"<div class='tile'><b>{escape(value)}</b><span>{escape(label)}</span></div>" for label, value in items)
    return f'<div class="tiles">{cells}</div>'


def key_values(rows: list[tuple[str, str]]) -> str:
    return "".join(f'<div class="kv"><span>{escape(k)}</span><span>{escape(v)}</span></div>' for k, v in rows)


def panel(title: str, body_html: str) -> None:
    st.html(f'<div class="panel"><h3>{escape(title)}</h3>{body_html}</div>')


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def hero(title: str, lede: str) -> None:
    st.html(f'<div class="hero"><img src="{HERO_ART_URI}" width="104" height="104" alt=""><h1>{escape(title)}</h1><p>{escape(lede)}</p></div>')


def render_sources(sources: list[dict], *, show_cited: bool = True, expanded: bool = False) -> None:
    """Expandable source cards. Text is shown with st.text so document content is never parsed as Markdown."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/article:", expanded=expanded):
        for source in sources:
            chips = []
            if source.get("page") is not None:
                chips.append(f'<span class="chip">Page {int(source["page"])}</span>')
            chips.append(f'<span class="chip">Similarity {float(source.get("score", 0)):.2f}</span>')
            if show_cited:
                chips.append(
                    '<span class="chip cited">Cited in answer</span>'
                    if source.get("cited")
                    else '<span class="chip">Retrieved, not cited</span>'
                )
            st.html(
                f'<div class="src-head"><span class="src-n">{int(source.get("number", 0))}</span>'
                f'<span class="src-name">{escape(str(source.get("filename", "")))}</span>{"".join(chips)}</div>'
            )
            st.text(str(source.get("excerpt", "")))
