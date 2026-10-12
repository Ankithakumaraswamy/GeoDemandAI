"""Landing page: full-width Three.js scroll story, How it works, features and CTA.

The 3D story lives in assets/landing/story.html (marketing only - no model output).
"""
import streamlit as st
import streamlit.components.v1 as components

from core.session import go_to, open_auth
from views.common import asset, inject_css

LANDING_STORY_HEIGHT = 920

HOW_IT_WORKS = [
    ("01", "Choose your business",
     "Pick one of 15 business categories and a reference location anywhere in Bengaluru."),
    ("02", "We analyse the area",
     "Competition is counted within 500 m and demand within 1 km, then scored by a Random Forest model."),
    ("03", "Get your score & best spots",
     "See your success probability, a clear verdict, and the 3 strongest alternative locations."),
]

FEATURES = [
    ("Interactive map",
     "Your location and the recommended alternatives, pinned on a live city map.",
     '<svg viewBox="0 0 24 24"><path d="M9 4 3 6v14l6-2 6 2 6-2V4l-6 2-6-2z"/><path d="M9 4v14M15 6v14"/></svg>'),
    ("AI prediction",
     "A machine-learning success probability for your business type at your location.",
     '<svg viewBox="0 0 24 24"><circle cx="12" cy="5" r="2"/><circle cx="6" cy="17" r="2"/><circle cx="18" cy="17" r="2"/><path d="M12 7v4M12 11l-5 4.5M12 11l5 4.5"/></svg>'),
    ("3 recommendations",
     "The three best-scoring alternative locations in the city for your category.",
     '<svg viewBox="0 0 24 24"><path d="M12 21s-6-5.3-6-10a6 6 0 1 1 12 0c0 4.7-6 10-6 10z"/><circle cx="12" cy="11" r="2.2"/></svg>'),
    ("Visual insights",
     "Category mix, probability distribution and the top-ranked locations at a glance.",
     '<svg viewBox="0 0 24 24"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>'),
]


def render_landing():
    inject_css("landing/landing.css")

    # ---- Top bar ----
    with st.container(key="gd_nav"):
        nav_l, nav_r = st.columns([4, 1], vertical_alignment="center")
        nav_l.markdown('<div class="gd-nav"><span class="gd-brand-dot"></span>'
                       '<span class="gd-brand">GeoDemand AI</span></div>', unsafe_allow_html=True)
        if nav_r.button("Sign in", use_container_width=True, key="nav_signin"):
            open_auth("Sign In")

    # ---- Scroll story (full width) ----
    components.html(asset("landing/story.html"), height=LANDING_STORY_HEIGHT, scrolling=True)

    with st.container(key="gd_body"):
        render_landing_sections()


def render_landing_sections():
    # ---- How it works ----
    st.markdown('<div class="gd-section-title">How it works</div>', unsafe_allow_html=True)
    for col, (num, title, body) in zip(st.columns(3), HOW_IT_WORKS):
        col.markdown(f'<div class="gd-card"><div class="gd-step-num">{num}</div>'
                     f'<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)

    # ---- Features ----
    st.markdown('<div class="gd-section-title">What you get</div>', unsafe_allow_html=True)
    for col, (title, body, icon) in zip(st.columns(4), FEATURES):
        col.markdown(f'<div class="gd-card"><div class="gd-icon">{icon}</div>'
                     f'<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)

    # ---- Final CTA ----
    st.markdown('<div class="gd-cta"><div class="gd-eyebrow">Ready when you are</div>'
                '<h2>Find the right place to open.</h2>'
                '<p>Sign in, tell us what you are planning, and get a data-backed answer in seconds.</p></div>',
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1.4, 1, 1.4])
    if mid.button("Find My Location", type="primary", use_container_width=True, key="cta_find"):
        open_auth("Create Account")

    st.markdown('<div class="gd-footer">GeoDemand AI · Bengaluru business location intelligence · '
                'Data © OpenStreetMap contributors</div>', unsafe_allow_html=True)
