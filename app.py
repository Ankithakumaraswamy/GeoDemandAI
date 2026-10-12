"""GeoDemand AI — entry point.  Run with:  streamlit run app.py

Project layout
--------------
core/backend.py     model + data (frozen, copied byte-for-byte from the original app)
core/accounts.py    users.json storage (hashing, sessions)
core/session.py     session state, navigation, sign in / out
views/*.py          one file per page
assets/             HTML / CSS / JS used by the pages
"""
import streamlit as st
import pandas as pd
import pickle
import time
import folium
from streamlit_folium import st_folium
import plotly.express as px

# Must run before anything else draws on the page (the backend's cached loaders included).
st.set_page_config(
    layout="wide",
    page_title="GeoDemand AI",
    page_icon="📍",
    initial_sidebar_state="collapsed",
)

from core.session import init_session_state, restore_session_from_url  # noqa: E402
from views.theme import inject_global_css                               # noqa: E402
from views.landing import render_landing                                # noqa: E402
from views.login import render_auth                                     # noqa: E402
from views.onboarding import render_onboarding                          # noqa: E402
from views.loading import render_loading                                # noqa: E402
from views.dashboard import render_dashboard                            # noqa: E402

PAGES = {
    "landing": render_landing,
    "auth": render_auth,
    "onboarding": render_onboarding,
    "loading": render_loading,
    "dashboard": render_dashboard,
}

inject_global_css()
init_session_state()
restore_session_from_url()
PAGES.get(st.session_state["page"], render_landing)()
