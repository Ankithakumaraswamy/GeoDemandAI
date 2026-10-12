"""Helpers shared by every view: asset loading and HTML escaping."""
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def asset(rel_path):
    """Read a file from /assets (HTML, CSS, JS)."""
    return (ASSETS / rel_path).read_text(encoding="utf-8")


def inject_css(rel_path):
    st.markdown(f"<style>\n{asset(rel_path)}</style>", unsafe_allow_html=True)


def escape(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))
