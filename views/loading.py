"""Loading — a ~5 second, real analysis sequence (not a spinner).

The animation shows the user's actual spot on a real map, the real businesses within
1 km and the real competitors within 500 m, with live counts. While it plays, the
prediction runs (core.features: same formulas + unchanged model) and the result is
stored in st.session_state["last_result"] for the dashboard.
"""
import json
import time
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

from core.backend import df, model
from core.features import (COMPETITION_RADIUS_M, DEMAND_RADIUS_M, best_alternatives,
                           distances_m, predict_at_point)
from core.accounts import save_search
from core.geo import reverse_area, reverse_geocode
from core.session import go_to
from views.common import asset, escape, inject_css

ANIMATION_SECONDS = 5.2          # matches the timeline in assets/loading/analysis.html


def pretty(biz_type):
    return biz_type.replace("_", " ").title()


def verdict_for(probability):
    # Same thresholds as the original app.
    if probability > 0.6:
        return "strong"
    if probability > 0.3:
        return "moderate"
    return "risk"


def name_alternatives(alternatives):
    """Real area names for the recommended spots (OpenStreetMap reverse lookup, cached).
    Uncached lookups are spaced ~1 s apart to respect Nominatim's usage policy."""
    for i, alt in enumerate(alternatives):
        key = (round(alt["latitude"], 6), round(alt["longitude"], 6))
        if i and not st.session_state.setdefault("_geo_seen", set()).issuperset({key}):
            time.sleep(1.0)
        found = reverse_geocode(*key)
        st.session_state.setdefault("_geo_seen", set()).add(key)
        alt["area"] = reverse_area(*key) or (area_from(found[1]) if found and found[1] else None)
    return alternatives


def area_from(full_address):
    """Neighbourhood part of an OSM address, e.g. 'Jayanagar'."""
    parts = [p.strip() for p in full_address.split(",")]
    skip = ("Bengaluru", "Bangalore", "Karnataka", "India", "Corporation", "Urban", "North", "South", "East", "West")
    for p in parts[1:]:
        if not any(word in p for word in skip) and not p.isdigit() and len(p) > 2:
            return p
    return None


def run_analysis(point, business_type):
    """Everything the dashboard needs, computed once."""
    score = predict_at_point(point["lat"], point["lon"], business_type)
    alternatives = name_alternatives(best_alternatives(business_type, point["lat"], point["lon"], k=3))
    if st.session_state.get("user"):
        save_search(st.session_state["user"], business_type, point)
    return {
        "business_type": business_type,
        "custom_business": st.session_state.get("custom_business"),
        "point": point,
        **score,
        "verdict": verdict_for(score["probability"]),
        "alternatives": alternatives,
        "model": {"trees": int(model.n_estimators), "max_depth": model.max_depth,
                  "features": ["competition_score", "demand_score", "business_type_encoded"]},
        "computed_at": datetime.now().isoformat(timespec="seconds"),
    }


def scene_payload(point, business_type):
    """Real data for the animation: the pin and every business within 1 km."""
    d = distances_m(point["lat"], point["lon"])
    near = df[d <= DEMAND_RADIUS_M]
    near_d = d[d <= DEMAND_RADIUS_M]
    same = (near['business_type'] == business_type).to_numpy() & (near_d <= COMPETITION_RADIUS_M)
    dots = [[round(a, 6), round(b, 6), int(c)] for a, b, c in
            zip(near['latitude'], near['longitude'], same)]
    custom = st.session_state.get("custom_business")
    return {
        "lat": point["lat"], "lon": point["lon"], "label": point["label"],
        "type": (custom or pretty(business_type)), "typeScored": pretty(business_type).lower(),
        "dots": dots, "demand": int(len(near)), "competition": int(same.sum()),
        "trees": int(model.n_estimators), "seconds": ANIMATION_SECONDS,
    }


def render_error(message):
    st.markdown(f"""
<div class="ld-error">
  <div class="gd-eyebrow">Something interrupted the analysis</div>
  <h2>We couldn't finish your report.</h2>
  <p>{escape(message)}</p>
</div>""", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Try again", type="primary", use_container_width=True, key="ld_retry"):
        st.rerun()
    if c2.button("Edit my plan", use_container_width=True, key="ld_edit"):
        st.session_state["ob_step"] = 2
        go_to("onboarding")


def render_loading():
    inject_css("loading/loading.css")
    point = st.session_state.get("location_point")
    business_type = st.session_state.get("business_type")
    if not point or not business_type:
        st.session_state["ob_step"] = 1
        go_to("onboarding")

    stage = st.empty()
    started = time.time()
    try:
        payload = scene_payload(point, business_type)
        html = asset("loading/analysis.html").replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
        with stage.container():
            components.html(html, height=760, scrolling=False)
        st.session_state["last_result"] = run_analysis(point, business_type)
    except Exception:
        stage.empty()
        render_error("The analysis hit an unexpected problem. Your plan is saved — please try again in a moment.")
        return

    # Let the sequence finish (the computation itself takes well under a second).
    time.sleep(max(0.0, ANIMATION_SECONDS - (time.time() - started)))
    go_to("dashboard")
