"""Small HTML/CSS building blocks for the Streamlit UI.

Kept deliberately thin: real interactivity stays in native Streamlit widgets
(so state, callbacks, and reruns keep working normally) — these only render
static markup around them.
"""
from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

_ASSETS_DIR = Path(__file__).parent / "assets"


def _image_data_uri(filename: str) -> str:
    payload = base64.b64encode((_ASSETS_DIR / filename).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def page_icon_path() -> str:
    """Absolute path to the bull logo, for `st.set_page_config(page_icon=...)`.

    Streamlit resolves a bare relative string against the process's current
    working directory, not this module's location — which breaks depending on
    where `streamlit run` was launched from (e.g. `deploy.bat` runs from the
    project root, not `ui/`). An absolute path removes that ambiguity.
    """
    return str(_ASSETS_DIR / "bulllogo.png")


def inject_css() -> None:
    css = (_ASSETS_DIR / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, badges: list[str] | None = None) -> None:
    badges_html = "".join(f'<span class="cq-pill">{html.escape(b)}</span>' for b in (badges or []))
    st.markdown(
        f"""
        <div class="cq-hero">
            <img class="cq-hero-logo" src="{_image_data_uri('bulllogo.png')}" alt="Bull logo" />
            <div>
                <p class="cq-hero-title">{html.escape(title)}</p>
                <p class="cq-hero-sub">{subtitle}</p>
            </div>
            <div class="cq-hero-badges">{badges_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(icon: str, text: str) -> None:
    st.markdown(f'<p class="cq-section-title">{icon} {html.escape(text)}</p>', unsafe_allow_html=True)


def callout(text: str) -> None:
    st.markdown(f'<div class="cq-callout">{text}</div>', unsafe_allow_html=True)


def render_footer(text: str) -> None:
    st.markdown(f'<div class="cq-footer">{html.escape(text)}</div>', unsafe_allow_html=True)
