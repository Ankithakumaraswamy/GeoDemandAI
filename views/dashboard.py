"""Dashboard — "Location Intelligence Report".

Every number on this page comes from st.session_state["last_result"] (computed by
views.loading.run_analysis → core.features: same formulas + unchanged model), the real
dataset, or the trained model's own attributes. Nothing is typed in or simulated.
"""
import json
import time
from datetime import datetime

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from folium.plugins import Fullscreen, HeatMap
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

from core.backend import le
from core.features import COMPETITION_RADIUS_M, DEMAND_RADIUS_M, RECOMMEND_RADIUS_M, in_coverage
from core.geo import (ATTR_ESRI_SAT, ATTR_ESRI_STREET, TILE_SATELLITE, TILE_STREET,
                      reverse_geocode, search_places)
from core.insights import (STRONG_AT, MODERATE_AT, city_distribution, competition_line,
                           competitor_points, demand_line, feature_importances, nearby_points,
                           nearest_competitors, neighbourhood_mix, opportunity_points, percentile,
                           plural, pretty, score_context, summary_text, verdict, analysis_points)
from core.features import rank_locations
from core.session import go_to, sign_out
from views.common import asset, escape, inject_css
from views.loading import run_analysis
from views.onboarding import GEO_ERRORS

TILE_LIGHT = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
ATTR_LIGHT = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors"
GOLD, CHAMP, CREAM, SAGE, AMBER, TERRA, CHARCOAL, MUTED = (
    "#B8963E", "#E8D9B5", "#F3EDE2", "#6B8F71", "#C9A227", "#B5654A", "#2B2B2B", "#6B6B6B")
VERDICT = {"strong": ("Strong", "good"), "moderate": ("Moderate", "moderate"), "risk": ("Risky", "risk")}
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
ICON_STORE = ('<svg class="dash-ico" viewBox="0 0 24 24"><path d="M4 9h16l-1.5-5h-13L4 9z"/><path d="M5 9v11h14V9"/>'
              '<path d="M10 20v-6h4v6"/></svg>')
ICON_PEOPLE = ('<svg class="dash-ico" viewBox="0 0 24 24"><circle cx="9" cy="8" r="3"/><path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6"/>'
               '<circle cx="17" cy="9" r="2.4"/><path d="M15.5 14.2c3 .2 5.5 2.6 5.5 5.8"/></svg>')
ICON_RANK = ('<svg class="dash-ico" viewBox="0 0 24 24"><path d="M4 20V13M10 20V8M16 20v-5M22 20H2"/></svg>')
ICON_UP = ('<svg class="dash-ico" viewBox="0 0 24 24"><path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/></svg>')
HISTORY_SIZE = 5


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------
def business_label(result):
    custom = result.get("custom_business")
    return custom if custom else pretty(result["business_type"])


def tip(text):
    return f'<span class="dash-tip" tabindex="0" data-tip="{escape(text)}">i</span>'


def alt_title(alt):
    return f"Near {alt['name']}"


def alt_point(alt):
    label = f"Near {alt['name']}" + (f", {alt['area']}" if alt.get("area") else "")
    return {"lat": float(alt["latitude"]), "lon": float(alt["longitude"]), "label": label,
            "full": None, "source": "recommendation", "accuracy": None}


def fmt_time(iso):
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %I:%M %p")
    except (TypeError, ValueError):
        return ""


def chart_layout(fig, height):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, Arial, sans-serif", color=CHARCOAL, size=12),
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=CHAMP, font=dict(family="Inter", color=CHARCOAL)))
    return fig


def remember(result):
    """Keep the last few analyses in this session (newest first, no duplicates)."""
    key = (result["business_type"], round(result["point"]["lat"], 5), round(result["point"]["lon"], 5))
    hist = [h for h in st.session_state.get("history", [])
            if (h["business_type"], round(h["point"]["lat"], 5), round(h["point"]["lon"], 5)) != key]
    st.session_state["history"] = [result] + hist[:HISTORY_SIZE - 1]


def request_analysis(business_type, point, custom=None):
    st.session_state["dash_run"] = {"business_type": business_type, "point": point, "custom": custom}
    st.session_state["map_focus"] = None
    st.rerun()


# ---------------------------------------------------------------------
# 0) top navigation
# ---------------------------------------------------------------------
def top_nav(result):
    with st.container(key="dash_nav"):
        c_brand, c_crumb, c_user = st.columns([1.1, 2.4, 1.9], vertical_alignment="center")
        c_brand.markdown('<div class="dash-brand"><span class="gd-brand-dot"></span>GeoDemand AI</div>',
                         unsafe_allow_html=True)
        crumb = (f'<span>{escape(business_label(result))}</span><i></i>{escape(result["point"]["label"])}' if result
                 else "Location Intelligence")
        c_crumb.markdown(f'<div class="dash-crumb">{crumb}</div>', unsafe_allow_html=True)
        with c_user:
            name = (st.session_state.get("user_name") or "").split(" ")[0]
            u1, u2, u3 = st.columns([1.2, 1.35, 0.95], vertical_alignment="center")
            initials = "".join(w[0] for w in (st.session_state.get("user_name") or "G").split()[:2]).upper()
            u1.markdown(f'<div class="dash-user"><span>{escape(initials)}</span>{escape(name) or "Guest"}</div>',
                        unsafe_allow_html=True)
            if u2.button("New analysis", icon=":material/add:", key="nav_new", use_container_width=True):
                st.session_state["ob_step"] = 1
                go_to("onboarding")
            if u3.button("Logout", key="nav_logout", use_container_width=True):
                sign_out()


def command_bar(result):
    """Search controls in one slim row (replaces the old side panel)."""
    types = sorted(le.classes_)
    current_type = (result or {}).get("business_type") or st.session_state.get("business_type") or types[0]
    pending = st.session_state.get("dash_point")
    target = pending or (result or {}).get("point")
    covered = bool(target) and in_coverage(target["lat"], target["lon"])

    with st.container(key="dash_cmd"):
        st.markdown('<div id="your-search"></div>', unsafe_allow_html=True)
        c_type, c_search, c_gps, c_go = st.columns([1.15, 2.6, 0.62, 1.05], vertical_alignment="bottom", gap="small")
        biz = c_type.selectbox("Business", types, index=types.index(current_type), format_func=pretty, key="dash_type")
        with c_search:
            with st.form("dash_search", border=False):
                f1, f2 = st.columns([4, 1], vertical_alignment="bottom", gap="small")
                q = f1.text_input("Location", placeholder="Search a street, area or landmark in Bengaluru", key="dash_q")
                go_search = f2.form_submit_button("Find", use_container_width=True)
        if c_gps.button("", icon=":material/my_location:", key="dash_gps", help="Use my current location",
                        use_container_width=True):
            st.session_state["dash_geo"] = st.session_state.get("dash_geo", 0) + 1
            st.session_state["dash_geo_pending"] = True
        custom = result.get("custom_business") if result and biz == result["business_type"] else None
        if c_go.button("Analyse", type="primary", icon=":material/insights:", key="dash_analyse",
                       use_container_width=True, disabled=not covered):
            st.session_state["dash_point"] = None
            request_analysis(biz, target, custom)

        # status line: what will be analysed
        if target:
            changed = bool(pending) or (bool(result) and biz != result["business_type"])
            state = ("New location, not analysed yet" if pending else
                     "New business type, not analysed yet" if changed else "Current report")
            st.markdown(f'<div class="cmd-status {"pending" if changed else ""}"><i></i><b>{state}</b>'
                        f'<span>{escape(custom or pretty(biz))} · {escape(target["label"])}</span>'
                        f'<em>{target["lat"]:.5f}° N, {target["lon"]:.5f}° E</em></div>', unsafe_allow_html=True)
        if target and not covered:
            st.markdown('<div class="gd-alert">That point is outside the area our Bengaluru data covers.</div>',
                        unsafe_allow_html=True)

        if go_search and q.strip():
            items, err = search_places(q.strip())
            st.session_state["dash_results"] = {"query": q.strip(), "items": items, "error": err}
        res = st.session_state.get("dash_results")
        if res:
            if res["error"]:
                st.markdown(f'<div class="gd-alert">{escape(res["error"])}</div>', unsafe_allow_html=True)
            elif not res["items"]:
                st.markdown(f'<p class="dash-note">No places found in Bengaluru for “{escape(res["query"])}”.</p>',
                            unsafe_allow_html=True)
            else:
                with st.container(key="dash_hits"):
                    for i, it in enumerate(res["items"][:5]):
                        if st.button(it["label"], key=f"dash_hit_{i}", icon=":material/location_on:",
                                     use_container_width=True):
                            st.session_state["dash_point"] = {"lat": it["lat"], "lon": it["lon"], "label": it["label"],
                                                              "full": it["full"], "source": "search", "accuracy": None}
                            st.session_state["dash_results"] = None
                            st.rerun()

        if st.session_state.get("dash_geo_pending"):
            loc = get_geolocation(component_key=f"dash_geo_{st.session_state['dash_geo']}")
            if loc is not None:
                st.session_state["dash_geo_pending"] = False
                if "coords" in loc:
                    lat, lon = loc["coords"]["latitude"], loc["coords"]["longitude"]
                    found = reverse_geocode(round(lat, 6), round(lon, 6))
                    label, full = found if found else (f"{lat:.5f}° N, {lon:.5f}° E", None)
                    st.session_state["dash_point"] = {"lat": lat, "lon": lon, "label": label, "full": full,
                                                      "source": "gps", "accuracy": loc["coords"].get("accuracy")}
                    st.rerun()
                st.markdown(f'<div class="gd-alert">{escape(GEO_ERRORS.get((loc.get("error") or {}).get("code"), "Could not read your location."))}</div>',
                            unsafe_allow_html=True)

        def hkey(h):
            return (h["business_type"], round(h["point"]["lat"], 5), round(h["point"]["lon"], 5))
        seen, hist = {hkey(result)} if result else set(), []
        for h in st.session_state.get("history", []):
            if hkey(h) not in seen:
                seen.add(hkey(h)); hist.append(h)
        hist = hist[:HISTORY_SIZE - 1]
        if hist:
            with st.container(key="dash_recent"):
                cols = st.columns([0.55] + [1] * len(hist) + [max(0.01, 4 - len(hist))], vertical_alignment="center")
                cols[0].markdown('<div class="recent-label">Recent</div>', unsafe_allow_html=True)
                for i, h in enumerate(hist):
                    label = f"{business_label(h)} · {h['point']['label'].split(',')[0]}"
                    if cols[i + 1].button(label, key=f"dash_recent_{i}", use_container_width=True,
                                          help=f"{h['point']['label']} · {h['probability'] * 100:.1f}%"):
                        st.session_state["last_result"] = h
                        st.session_state["business_type"] = h["business_type"]
                        st.session_state["location_point"] = h["point"]
                        st.session_state["map_focus"] = None
                        remember(h)
                        st.rerun()


def ring(prob):
    """Gold-foil success ring (270° arc) with the 30% / 60% band marks."""
    import math
    r, cx, cy, sweep = 86, 110, 110, 270
    circ = 2 * math.pi * r
    arc = circ * sweep / 360

    def mark(t):
        a = math.radians(135 + sweep * t)
        x1, y1 = cx + (r - 13) * math.cos(a), cy + (r - 13) * math.sin(a)
        x2, y2 = cx + (r + 13) * math.cos(a), cy + (r + 13) * math.sin(a)
        lx, ly = cx + (r + 25) * math.cos(a), cy + (r + 25) * math.sin(a)
        return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#2B2B2B" stroke-width="1.2" opacity=".35"/>'
                f'<text x="{lx:.1f}" y="{ly + 3:.1f}" text-anchor="middle" font-size="9.5" fill="#8A847A">{int(t * 100)}</text>')

    return f"""
<svg class="hero-ring" viewBox="0 0 220 220" aria-label="Success probability {prob * 100:.1f} percent">
  <defs>
    <linearGradient id="foil" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#8C6D24"/><stop offset=".35" stop-color="#C9A24A"/>
      <stop offset=".55" stop-color="#F1DC9C"/><stop offset=".78" stop-color="#C49A3E"/><stop offset="1" stop-color="#8C6D24"/>
    </linearGradient>
  </defs>
  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#F1EADB" stroke-width="12" stroke-linecap="round"
          stroke-dasharray="{arc:.1f} {circ:.1f}" transform="rotate(135 {cx} {cy})"/>
  <circle class="hero-ring-val" cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="url(#foil)" stroke-width="12" stroke-linecap="round"
          stroke-dasharray="{arc * max(prob, 0.004):.1f} {circ:.1f}" transform="rotate(135 {cx} {cy})"
          style="--arc:{arc:.1f}"/>
  {mark(MODERATE_AT)}{mark(STRONG_AT)}
</svg>"""


def hero(result, ctx):
    label, cls = VERDICT[result["verdict"]]
    p = result["point"]
    left, right = st.columns([1, 1.32], gap="medium")
    with left:
        st.markdown(f"""
<div class="hero">
  <div class="hero-top">
    <span class="hero-eyebrow">Location intelligence report</span>
    <span class="hero-verdict hero-verdict-{cls}"><i></i>{label}</span>
  </div>
  <h1 class="hero-title">{escape(business_label(result))}</h1>
  <div class="hero-place">at {escape(p["label"])}</div>
  <div class="hero-score">
    <div class="hero-dial">
      {ring(result["probability"])}
      <div class="hero-num"><b>{result["probability"] * 100:.1f}<small>%</small></b><span>success</span></div>
    </div>
    <div class="hero-side">
      <div class="hero-side-label">Success probability {tip("How likely a business like yours is to succeed at this exact spot, predicted by our machine-learning model (a Random Forest trained on 13,672 Bengaluru businesses).")}</div>
      <div class="hero-bands">
        <span class="{'on' if result['verdict'] == 'risk' else ''}"><i style="background:#B5654A"></i>Risky<em>≤ 30%</em></span>
        <span class="{'on' if result['verdict'] == 'moderate' else ''}"><i style="background:#C9A227"></i>Moderate<em>30–60%</em></span>
        <span class="{'on' if result['verdict'] == 'strong' else ''}"><i style="background:#6B8F71"></i>Strong<em>&gt; 60%</em></span>
      </div>
    </div>
  </div>
  <p class="hero-summary">{escape(summary_text(result, ctx))}</p>
  <div class="hero-meta"><span>{p["lat"]:.5f}° N · {p["lon"]:.5f}° E</span><span>{fmt_time(result.get("computed_at"))}</span></div>
</div>""", unsafe_allow_html=True)
    with right:
        with st.container(key="hero_3d"):
            components.html(asset("dashboard/terrain.html").replace("__DATA__", terrain_payload(result)), height=520)


def terrain_payload(result):
    p = result["point"]
    pts = [[round(a, 5), round(b, 5)] for a, b in nearby_points(p["lat"], p["lon"], 2200)]
    comps = [[round(a, 6), round(b, 6), str(n), round(float(d))] for a, b, n, d in
             competitor_points(p["lat"], p["lon"], result["business_type"])]
    return json.dumps({"lat": p["lat"], "lon": p["lon"], "label": p["label"], "points": pts,
                       "competitors": comps}).replace("</", "<\\/")


def meter(pct, good_when_low):
    pos = max(1, min(99, pct))
    return (f'<div class="m-bar {"lowgood" if good_when_low else "highgood"}"><i style="left:{pos:.0f}%"></i></div>'
            f'<div class="m-ends"><span>Low</span><span>High</span></div>')


def metric_strip(result, ctx):
    best = max(result["alternatives"], key=lambda a: a["probability"], default=None)
    gain = (best["probability"] - result["probability"]) * 100 if best else 0
    comp_cls = "good" if ctx["competition_pct"] <= 40 else "mid" if ctx["competition_pct"] <= 75 else "bad"
    dem_cls = "good" if ctx["demand_pct"] >= 66 else "mid" if ctx["demand_pct"] >= 33 else "bad"
    dist = best.get("distance_m") if best else None
    best_html = (f'<b>+{gain:.1f}<small> pts</small></b><span class="m-unit">possible with {escape(alt_title(best))}'
                 f'{f", {dist:,.0f} m away" if dist is not None else ""}</span>'
                 f'<div class="m-line good">Best site within 1 km (see below)</div>' if best and gain > 0.05 else
                 '<b>—</b><span class="m-unit">No higher-scoring site within 1 km</span>'
                 '<div class="m-line good">Your spot is the best in its area</div>')
    st.markdown(f"""
<div class="mstrip">
  <div class="m">
    <div class="m-label">{ICON_STORE}Competition {tip("How many businesses of the same category are already within 500 m. Fewer is better: you share customers with fewer rivals.")}</div>
    <b>{result["competition_score"]:,}</b><span class="m-unit">similar shops within 500 m</span>
    {meter(ctx["competition_pct"], True)}
    <div class="m-line {comp_cls}">{competition_line(result, ctx)}</div>
  </div>
  <div class="m">
    <div class="m-label">{ICON_PEOPLE}Demand {tip("How many businesses of any kind are within 1 km. More activity around a spot usually means more people passing by — a footfall signal, not a headcount.")}</div>
    <b>{result["demand_score"]:,}</b><span class="m-unit">businesses within 1 km</span>
    {meter(ctx["demand_pct"], False)}
    <div class="m-line {dem_cls}">{demand_line(result, ctx)}</div>
  </div>
  <div class="m">
    <div class="m-label">{ICON_RANK}City standing {tip("Where this spot's success probability ranks among all 13,672 mapped locations in Bengaluru, for the same business category.")}</div>
    <b>{ctx["probability_below"]:.0f}<small>%</small></b><span class="m-unit">of Bengaluru spots score lower</span>
    {meter(ctx["probability_below"], False)}
    <div class="m-line">{'Top-tier spot' if ctx["probability_below"] >= 80 else 'Middle of the pack' if ctx["probability_below"] >= 40 else 'Below most locations'}</div>
  </div>
  <div class="m">
    <div class="m-label">{ICON_UP}Upside {tip("How many percentage points of success probability the best site within 1 km of your spot adds over this one.")}</div>
    {best_html}
  </div>
</div>""", unsafe_allow_html=True)


def score_summary(result, ctx):
    """What the numbers mean, in 4–5 lines, right under the score cards."""
    rows = "".join(f'<li><b>{escape(k)}</b><span>{escape(v)}</span></li>' for k, v in analysis_points(result, ctx))
    st.markdown(f'<div class="ssum"><div class="ssum-title">What these numbers mean for you</div>'
                f'<ul>{rows}</ul></div>', unsafe_allow_html=True)


def skeleton():
    st.markdown("""
<div class="dash-skel">
  <div class="sk sk-title"></div><div class="sk sk-sub"></div>
  <div class="sk-row"><div class="sk sk-card"></div><div class="sk sk-card"></div><div class="sk sk-card"></div></div>
  <div class="sk sk-banner"></div>
  <div class="sk-row"><div class="sk sk-map"></div><div class="sk sk-chart"></div></div>
</div>""", unsafe_allow_html=True)

def empty_state():
    st.markdown("""
<div class="dash-empty">
  <div class="dash-empty-arrow">←</div><br>
  <div class="gd-eyebrow">No report yet</div>
  <h2>Choose a business and location to see your report</h2>
  <p>Pick a category and find your spot in the search bar above, then press <b>Analyse</b>.</p>
</div>""", unsafe_allow_html=True)

def error_state(message):
    st.markdown(f"""
<div class="dash-error">
  <div class="gd-eyebrow">We couldn't finish that analysis</div>
  <h2>Something went wrong on our side.</h2>
  <p>{escape(message)}</p>
</div>""", unsafe_allow_html=True)
    if st.button("Try again", type="primary", key="dash_retry"):
        st.session_state.pop("dash_error", None)
        if st.session_state.get("dash_last_run"):
            st.session_state["dash_run"] = st.session_state["dash_last_run"]
        st.rerun()


def section(title, sub=None, num=None):
    n = f'<span class="sec-num">{num}</span>' if num else ""
    s = f'<p class="sec-sub">{sub}</p>' if sub else ""
    st.markdown(f'<div class="sec">{n}<div><h2>{title}</h2>{s}</div></div>', unsafe_allow_html=True)


def recommendations(result):
    alts = result["alternatives"]
    radius = f"{RECOMMEND_RADIUS_M / 1000:g} km"
    better = sum(1 for a in alts if a["probability"] - result["probability"] > 0.0005)
    if not alts:
        note = (f"There are no other mapped business sites within {radius} of your spot to compare against, "
                "so your pinned location is the only option the model can score here.")
    elif better == 0:
        note = (f"Your spot already scores at least as well as every mapped site within {radius}. "
                f"Shown for comparison are the {len(alts)} strongest nearby sites.")
    else:
        note = (f"The {len(alts)} highest-scoring sites within {radius} of your spot "
                f"({better} of them beat it). Ties go to more footfall, then fewer rivals, then shorter distance.")
    section(f"Best spots within {radius}",
            f"{note} Each is an existing business site, scored as if you opened there.", "03")
    if not alts:
        return
    cols = st.columns(3, gap="medium")
    for i, (col, a) in enumerate(zip(cols, alts)):
        gain = (a["probability"] - result["probability"]) * 100
        gain_html = (f'<span class="rec-gain">+{gain:.1f} pts vs your spot</span>' if gain > 0.05 else
                     f'<span class="rec-gain neg">{gain:.1f} pts vs your spot</span>' if gain < -0.05 else "")
        dist = a.get("distance_m")
        dist_txt = f" · {dist:,.0f} m from your spot" if dist is not None else ""
        with col:
            with st.container(key=f"rec_{i}"):
                st.markdown(f"""
<div class="rec-head"><span class="rec-ord">{i + 1:02d}</span>{gain_html}</div>
<div class="rec-name">{escape(alt_title(a))}</div>
<div class="rec-area">{escape(a.get("area") or "Bengaluru")}{dist_txt} · {escape(pretty(a["existing_type"]))} on site today</div>
<div class="rec-prob">{a["probability"] * 100:.1f}<small>%</small></div>
<div class="rec-bar"><i style="width:{a["probability"] * 100:.1f}%"></i></div>
<div class="rec-stats">
  <div><span>Demand</span><b>{a["demand_score"]:,}</b><em>within 1 km</em></div>
  <div><span>Competition</span><b>{a["competition_score"]:,}</b><em>within 500 m</em></div>
</div>""", unsafe_allow_html=True)
                b1, b2 = st.columns(2, gap="small")
                if b1.button("Show on map", key=f"rec_view_{i}", use_container_width=True):
                    st.session_state["map_focus"] = i
                    st.rerun()
                if b2.button("Analyse", key=f"rec_run_{i}", type="primary", use_container_width=True):
                    request_analysis(result["business_type"], alt_point(a), result.get("custom_business"))




# ---------------------------------------------------------------------
# 2.3 map + comparison chart
# ---------------------------------------------------------------------
def numbered_icon(n, focused):
    size = 40 if focused else 32
    return folium.DivIcon(icon_size=(size, size), icon_anchor=(size // 2, size // 2), html=(
        f'<div style="width:{size}px;height:{size}px;border-radius:50%;background:{"#B8963E" if n == 1 else "#E8D9B5" if n == 2 else "#F3EDE2"};'
        f'border:2px solid {"#9A7B2F" if focused else "#FFFFFF"};box-shadow:0 4px 12px rgba(0,0,0,.25);display:flex;align-items:center;'
        f'justify-content:center;font:700 {15 if focused else 13}px Georgia,serif;color:{"#FFFFFF" if n == 1 else "#2B2B2B"}">{n}</div>'))


def popup(title, rows):
    body = "".join(f'<tr><td style="color:#6B6B6B;padding:2px 10px 2px 0">{k}</td><td style="font-weight:600">{v}</td></tr>'
                   for k, v in rows)
    return folium.Popup(f'<div style="font-family:Inter,Arial;min-width:190px"><div style="font:600 14px Georgia,serif;'
                        f'margin-bottom:6px">{escape(title)}</div><table style="font-size:12px">{body}</table></div>',
                        max_width=280)


def build_map(result, focus):
    p, alts, biz = result["point"], result["alternatives"], result["business_type"]
    m = folium.Map(location=[p["lat"], p["lon"]], zoom_start=14, tiles=None, control_scale=True)
    folium.TileLayer(TILE_LIGHT, attr=ATTR_LIGHT, name="Light", max_zoom=19).add_to(m)
    folium.TileLayer(TILE_STREET, attr=ATTR_ESRI_STREET, name="Street", max_zoom=19, show=False).add_to(m)
    folium.TileLayer(TILE_SATELLITE, attr=ATTR_ESRI_SAT, name="Satellite", max_zoom=19, show=False).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)
    Fullscreen(position="topleft").add_to(m)

    radius = folium.FeatureGroup(name="Analysis radius", show=True).add_to(m)
    folium.Circle([p["lat"], p["lon"]], radius=DEMAND_RADIUS_M, color=GOLD, weight=1.5, fill=True,
                  fill_color=CHAMP, fill_opacity=0.18, tooltip="1 km demand radius").add_to(radius)
    folium.Circle([p["lat"], p["lon"]], radius=COMPETITION_RADIUS_M, color=TERRA, weight=1.4, dash_array="5 6",
                  fill=False, tooltip="500 m competition radius").add_to(radius)

    comp = folium.FeatureGroup(name=f"Existing {plural(biz)} (competitors)", show=True).add_to(m)
    for lat, lon, name, dist in competitor_points(p["lat"], p["lon"], biz):
        folium.CircleMarker([lat, lon], radius=5, weight=1.5, color="#FFFFFF", fill=True, fill_color=TERRA,
                            fill_opacity=0.95, tooltip=f"{escape(name)} · {dist:.0f} m away").add_to(comp)

    density = folium.FeatureGroup(name="Business density (demand)", show=False).add_to(m)
    HeatMap(nearby_points(p["lat"], p["lon"], 2500), radius=14, blur=18, min_opacity=0.25,
            gradient={0.2: "#F3EDE2", 0.5: "#E8D9B5", 0.8: "#B8963E", 1: "#9A7B2F"}).add_to(density)
    opp = folium.FeatureGroup(name=f"Where a {pretty(biz).lower()} scores well (city-wide)", show=False).add_to(m)
    HeatMap(opportunity_points(biz), radius=12, blur=16, min_opacity=0.2,
            gradient={0.3: "#E8D9B5", 0.7: "#6B8F71", 1: "#3F6B48"}).add_to(opp)

    recs = folium.FeatureGroup(name="Top recommendations (within 1 km)", show=True).add_to(m)
    for i, a in enumerate(alts, start=1):
        dist = a.get("distance_m")
        dist_txt = f"{dist:,.0f} m" if dist is not None else "—"
        folium.Marker([a["latitude"], a["longitude"]], icon=numbered_icon(i, focus == i - 1),
                      tooltip=f"#{i} {escape(alt_title(a))} · {dist_txt} from your spot",
                      popup=popup(f"#{i} {alt_title(a)}", [("Area", escape(a.get("area") or "—")),
                                                          ("Distance", dist_txt),
                                                          ("Success", f"{a['probability'] * 100:.1f}%"),
                                                          ("Demand", f"{a['demand_score']:,}"),
                                                          ("Competition", f"{a['competition_score']:,}")])
                      ).add_to(recs)

    pin = ('<svg width="36" height="48" viewBox="0 0 34 46"><path d="M17 45C17 45 32 28.5 32 17A15 15 0 0 0 2 17'
           'C2 28.5 17 45 17 45Z" fill="#B8963E" stroke="#fff" stroke-width="2"/><circle cx="17" cy="17" r="6" fill="#fff"/></svg>')
    folium.Marker([p["lat"], p["lon"]], icon=folium.DivIcon(html=pin, icon_size=(36, 48), icon_anchor=(18, 47)),
                  tooltip=f"Your location · {escape(p['label'])}", z_index_offset=1000,
                  popup=popup(p["label"], [("Success", f"{result['probability'] * 100:.1f}%"),
                                           ("Demand", f"{result['demand_score']:,}"),
                                           ("Competition", f"{result['competition_score']:,}")])).add_to(m)

    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    m.get_root().header.add_child(folium.Element(
        "<style>.leaflet-container{font-family:Inter,Arial,sans-serif;background:#FAF7F0}"
        ".leaflet-control-attribution{font-size:9px}"
        ".leaflet-control-layers{border-radius:10px!important;border:1px solid #E8D9B5!important;font-size:12px}"
        ".leaflet-control-layers-selector{accent-color:#B8963E}"
        ".gd-legend{position:absolute;right:12px;bottom:24px;z-index:999;background:rgba(255,255,255,.95);"
        "border:1px solid #E8D9B5;border-radius:12px;padding:10px 12px;font:12px Inter,Arial;color:#2B2B2B;"
        "box-shadow:0 8px 24px rgba(0,0,0,.08)}.gd-legend div{display:flex;align-items:center;gap:8px;margin:3px 0}"
        ".gd-legend i{display:inline-block;width:12px;height:12px;border-radius:50%}</style>"))
    m.get_root().html.add_child(folium.Element(
        f'<div class="gd-legend"><div><i style="background:{GOLD}"></i>Your location</div>'
        f'<div><i style="background:{CHAMP};border:1px solid {GOLD}"></i>Top recommendations ①②③</div>'
        f'<div><i style="background:{TERRA}"></i>Competitors within 500 m</div>'
        f'<div><i style="border:1.5px solid {GOLD};background:rgba(232,217,181,.4)"></i>1 km analysis radius</div>'
        f'<div style="color:#6B6B6B">More layers: ☰ top-right</div></div>'))

    if focus is not None and focus < len(alts):
        a = alts[focus]
        m.location = [a["latitude"], a["longitude"]]
        m.options["zoom"] = 16
    else:
        # Frame the whole 1 km analysis circle (every recommendation lies inside it).
        import math
        dlat = DEMAND_RADIUS_M / 111_320
        dlon = DEMAND_RADIUS_M / (111_320 * max(0.2, math.cos(math.radians(p["lat"]))))
        pts = ([[p["lat"] - dlat, p["lon"] - dlon], [p["lat"] + dlat, p["lon"] + dlon]]
               + [[a["latitude"], a["longitude"]] for a in alts])
        m.fit_bounds([[min(x[0] for x in pts), min(x[1] for x in pts)],
                      [max(x[0] for x in pts), max(x[1] for x in pts)]], padding=(20, 20))
    return m


def option_scores(result):
    """Selected spot + recommendations on 0–100 axes, from real values."""
    ranked = rank_locations(result["business_type"])
    rows = [("Your location", result["demand_score"], result["competition_score"], result["probability"])]
    rows += [(f"#{i} {alt_title(a)}", a["demand_score"], a["competition_score"], a["probability"])
             for i, a in enumerate(result["alternatives"], start=1)]
    out = []
    for name, dem, comp, prob in rows:
        out.append({"name": name, "Demand": percentile(ranked['demand_score'], dem),
                    "Low competition": 100 - percentile(ranked['competition_score'], comp),
                    "Success probability": prob * 100, "demand": dem, "competition": comp, "prob": prob})
    return out


def compare_chart(result, mode):
    opts = option_scores(result)
    if mode == "Radar":
        axes = ["Demand", "Low competition", "Success probability"]
        fig = go.Figure()
        colors = [GOLD, SAGE, "#C9A227", "#9C9C9C"]
        for i, o in enumerate(opts):
            vals = [o[a] for a in axes] + [o[axes[0]]]
            hover = (f"<b>{escape(o['name'])}</b><br>Demand {o['demand']:,} (busier than {o['Demand']:.0f}%)"
                     f"<br>Competition {o['competition']:,}<br>Success {o['prob'] * 100:.1f}%<extra></extra>")
            fig.add_trace(go.Scatterpolar(
                r=vals, theta=axes + [axes[0]], name=o["name"], hovertemplate=hover,
                fill="toself" if i == 0 else "none",
                fillcolor="rgba(184,150,62,.28)" if i == 0 else None,
                line=dict(color=colors[i], width=3 if i == 0 else 1.6, dash=None if i == 0 else "dot")))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                     radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor=CREAM, linecolor=CREAM),
                                     angularaxis=dict(gridcolor=CHAMP, linecolor=CHAMP, tickfont=dict(size=12))),
                          showlegend=True, legend=dict(orientation="h", y=-0.12, font=dict(size=11)))
        return chart_layout(fig, 360)
    opts = sorted(opts, key=lambda o: o["prob"])
    fig = go.Figure(go.Bar(
        x=[o["prob"] * 100 for o in opts], y=[o["name"] for o in opts], orientation="h",
        marker=dict(color=[GOLD if o["name"] == "Your location" else CHAMP for o in opts],
                    line=dict(color=[ "#9A7B2F" if o["name"] == "Your location" else GOLD for o in opts], width=1)),
        text=[f"{o['prob'] * 100:.1f}%" for o in opts], textposition="outside",
        hovertemplate="<b>%{y}</b><br>Success %{x:.1f}%<extra></extra>"))
    fig.update_layout(xaxis=dict(range=[0, 110], showgrid=False, visible=False),
                      yaxis=dict(showgrid=False, tickfont=dict(size=12)), bargap=0.45)
    return chart_layout(fig, 360)


def map_and_chart(result):
    section("On the map", "Your spot, its real competitors and the best-scoring sites within 1 km.", "02")
    left, right = st.columns([1.3, 1], gap="medium")
    with left:
        with st.container(key="card_map"):
            st.markdown('<div class="card-title">Location map</div>', unsafe_allow_html=True)
            st_folium(build_map(result, st.session_state.get("map_focus")), height=460, use_container_width=True,
                      returned_objects=[], key=f"dash_map_{st.session_state.get('map_focus')}")
    with right:
        with st.container(key="card_chart"):
            st.markdown('<div class="card-title">How your location compares</div>', unsafe_allow_html=True)
            mode = st.segmented_control("Chart", ["Radar", "Bar Compare"], default="Radar", key="chart_mode",
                                        label_visibility="collapsed") or "Radar"
            st.plotly_chart(compare_chart(result, mode), use_container_width=True, config=PLOTLY_CONFIG,
                            key=f"cmp_{mode}")
            cap = ("Each corner is a strength on a 0–100 scale against every location in Bengaluru for this category. "
                   "A bigger gold shape means a stronger spot." if mode == "Radar"
                   else "Predicted success for your location (gold) and the recommended sites within 1 km.")
            st.markdown(f'<p class="card-cap">{cap}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
# 2.4 recommendations
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# 2.5 deeper insights
# ---------------------------------------------------------------------
def deeper_insights(result):
    section("Deeper insights", "What the model weighs, what surrounds your spot, and who you'd compete with.", "04")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(key="ins_drivers"):
            st.markdown(f'<div class="card-title">What drives the score {tip("How much the trained Random Forest relies on each input overall (its built-in feature importances). The model has exactly these three inputs.")}</div>',
                        unsafe_allow_html=True)
            imps = feature_importances()[::-1]
            fig = go.Figure(go.Bar(x=[v * 100 for _, v in imps], y=[n.split(" (")[0] for n, _ in imps], orientation="h",
                                   marker=dict(color=[CHAMP, CHAMP, GOLD][-len(imps):]),
                                   text=[f"{v * 100:.0f}%" for _, v in imps], textposition="outside",
                                   customdata=[n for n, _ in imps],
                                   hovertemplate="%{customdata}<br>%{x:.1f}% of the model's decisions<extra></extra>"))
            fig.update_layout(xaxis=dict(visible=False, range=[0, 75]), yaxis=dict(showgrid=False), bargap=0.4)
            st.plotly_chart(chart_layout(fig, 200), use_container_width=True, config=PLOTLY_CONFIG, key="ins_imp")
            st.markdown('<p class="card-cap">Demand matters most to the model, then competition.</p>',
                        unsafe_allow_html=True)
    with c2:
        with st.container(key="ins_mix"):
            st.markdown(f'<div class="card-title">Neighbourhood mix {tip("Categories of the businesses within 1 km of your location, counted from the dataset.")}</div>',
                        unsafe_allow_html=True)
            mix = neighbourhood_mix(result["point"]["lat"], result["point"]["lon"])[::-1]
            me = pretty(result["business_type"])
            fig = go.Figure(go.Bar(x=[n for _, n in mix], y=[t for t, _ in mix], orientation="h",
                                   marker=dict(color=[TERRA if t == me else CHAMP for t, _ in mix]),
                                   text=[f"{n:,}" for _, n in mix], textposition="outside",
                                   hovertemplate="%{y}: %{x:,} within 1 km<extra></extra>"))
            fig.update_layout(xaxis=dict(visible=False, range=[0, max([n for _, n in mix] + [1]) * 1.25]),
                              yaxis=dict(showgrid=False, tickfont=dict(size=11)), bargap=0.35)
            st.plotly_chart(chart_layout(fig, 250), use_container_width=True, config=PLOTLY_CONFIG, key="ins_mix_chart")
    with c3:
        with st.container(key="ins_near"):
            st.markdown(f'<div class="card-title">Nearest competitors {tip("The closest businesses of your category within 500 m, by straight-line distance.")}</div>',
                        unsafe_allow_html=True)
            near = nearest_competitors(result["point"]["lat"], result["point"]["lon"], result["business_type"])
            if near:
                rows = "".join(f'<div class="near-row"><span>{escape(n["name"])}</span><b>{n["distance_m"]:.0f} m</b></div>'
                               for n in near)
                st.markdown(f'<div class="near-list">{rows}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<p class="card-cap">No businesses of this category within 500 m.</p>', unsafe_allow_html=True)
            dist = city_distribution()
            st.markdown(f'<p class="card-cap">Across all 13,672 mapped spots the model rates {dist["strong"]:.0f}% strong, '
                        f'{dist["moderate"]:.0f}% moderate and {dist["risk"]:.0f}% risky.</p>', unsafe_allow_html=True)

    with st.expander("Score breakdown (raw values)"):
        st.dataframe(breakdown_table(result), hide_index=True, use_container_width=True)


def breakdown_table(result):
    ctx = score_context(result)
    p = result["point"]
    rows = [("Business (scored as)", pretty(result["business_type"])),
            ("Your description", result.get("custom_business") or "—"),
            ("Location", p["label"]), ("Latitude", f"{p['lat']:.6f}"), ("Longitude", f"{p['lon']:.6f}"),
            ("Success probability", f"{result['probability'] * 100:.2f}%"),
            ("Competition score (same category ≤ 500 m)", f"{result['competition_score']:,}"),
            ("Demand score (all businesses ≤ 1 km)", f"{result['demand_score']:,}"),
            ("Verdict", VERDICT[result["verdict"]][0]),
            ("Competition percentile", f"{ctx['competition_pct']:.1f}"),
            ("Demand percentile", f"{ctx['demand_pct']:.1f}"),
            ("Model", f"Random Forest · {result['model']['trees']} trees · max depth {result['model']['max_depth']}"),
            ("Computed at", fmt_time(result.get("computed_at")))]
    return pd.DataFrame(rows, columns=["Field", "Value"])


# ---------------------------------------------------------------------
# 2.6 downloads
# ---------------------------------------------------------------------
def report_csv(result):
    p = result["point"]
    rows = [{"option": "Your location", "name": p["label"], "area": "", "latitude": p["lat"], "longitude": p["lon"],
             "distance_from_your_spot_m": 0,
             "success_probability_pct": round(result["probability"] * 100, 2),
             "competition_score": result["competition_score"], "demand_score": result["demand_score"],
             "verdict": VERDICT[result["verdict"]][0]}]
    for i, a in enumerate(result["alternatives"], start=1):
        dist = a.get("distance_m")
        rows.append({"option": f"Recommendation #{i}", "name": alt_title(a), "area": a.get("area") or "",
                     "latitude": a["latitude"], "longitude": a["longitude"],
                     "distance_from_your_spot_m": round(dist) if dist is not None else "",
                     "success_probability_pct": round(a["probability"] * 100, 2),
                     "competition_score": a["competition_score"], "demand_score": a["demand_score"],
                     "verdict": VERDICT[verdict(a["probability"])][0]})
    df_out = pd.DataFrame(rows)
    df_out.insert(0, "business", business_label(result))
    return df_out.to_csv(index=False).encode("utf-8")


def report_html(result, ctx):
    def dist_cell(a):
        return f"{a['distance_m']:,.0f} m" if a.get("distance_m") is not None else "—"
    alts = "".join(
        f"<tr><td>#{i}</td><td>{escape(alt_title(a))}<br><small>{escape(a.get('area') or '')}</small></td>"
        f"<td>{dist_cell(a)}</td>"
        f"<td>{a['probability'] * 100:.1f}%</td><td>{a['demand_score']:,}</td><td>{a['competition_score']:,}</td></tr>"
        for i, a in enumerate(result["alternatives"], start=1)) or (
        '<tr><td colspan="6">No other mapped business sites within 1 km of this spot.</td></tr>')
    label, cls = VERDICT[result["verdict"]]
    return (asset("dashboard/report.html")
            .replace("{{business}}", escape(business_label(result)))
            .replace("{{location}}", escape(result["point"]["label"]))
            .replace("{{coords}}", f'{result["point"]["lat"]:.5f}° N · {result["point"]["lon"]:.5f}° E')
            .replace("{{generated}}", fmt_time(result.get("computed_at")))
            .replace("{{prob}}", f"{result['probability'] * 100:.1f}%")
            .replace("{{verdict}}", label).replace("{{verdict_cls}}", cls)
            .replace("{{competition}}", f"{result['competition_score']:,}")
            .replace("{{competition_line}}", competition_line(result, ctx))
            .replace("{{demand}}", f"{result['demand_score']:,}")
            .replace("{{demand_line}}", demand_line(result, ctx))
            .replace("{{summary}}", escape(summary_text(result, ctx)))
            .replace("{{analysis}}", "".join(f"<li><b>{escape(k)}:</b> {escape(v)}</li>"
                                             for k, v in analysis_points(result, ctx)))
            .replace("{{alternatives}}", alts)
            .replace("{{trees}}", str(result["model"]["trees"])))


def action_bar(result, ctx):
    st.markdown('<div class="dash-actions"><h3>Take this report with you</h3>'
                '<p>Export exactly what is shown on this page.</p></div>', unsafe_allow_html=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.download_button("Download report (CSV)", report_csv(result), file_name=f"geodemand-report-{stamp}.csv",
                       mime="text/csv", icon=":material/download:", use_container_width=True, key="dl_csv")
    c2.download_button("Download printable report (PDF-ready)", report_html(result, ctx).encode("utf-8"),
                       file_name=f"geodemand-report-{stamp}.html", mime="text/html",
                       icon=":material/picture_as_pdf:", use_container_width=True, key="dl_html")
    c3.markdown('<a class="dash-anchor-btn" href="#your-search">＋ Try another location</a>', unsafe_allow_html=True)
    st.markdown('<p class="card-cap" style="text-align:center">The printable report opens in your browser — use '
                '<b>Print → Save as PDF</b> for a PDF copy.</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
# page
# ---------------------------------------------------------------------
def render_dashboard():
    inject_css("dashboard/dashboard.css")
    st.session_state.setdefault("history", [])
    result = st.session_state.get("last_result")

    # Returning user: recompute their saved search (same function the loading step uses).
    if not result and st.session_state.get("location_point") and st.session_state.get("business_type") \
            and not st.session_state.get("dash_run") and not st.session_state.get("dash_error"):
        st.session_state["dash_run"] = {"business_type": st.session_state["business_type"],
                                        "point": st.session_state["location_point"],
                                        "custom": st.session_state.get("custom_business")}
    if result and (not st.session_state["history"] or st.session_state["history"][0] is not result):
        remember(result)

    top_nav(result)
    command_bar(result)
    with st.container(key="dash_main"):
        job = st.session_state.get("dash_run")
        if job:
            holder = st.empty()
            with holder.container():
                skeleton()
            started = time.time()
            st.session_state["dash_last_run"] = job
            try:
                st.session_state["custom_business"] = job.get("custom")
                new = run_analysis(job["point"], job["business_type"])
            except Exception:
                st.session_state["dash_error"] = ("The analysis service hit an unexpected problem. "
                                                  "Your previous report is still saved.")
                new = None
            time.sleep(max(0.0, 0.8 - (time.time() - started)))     # let the shimmer read as feedback
            st.session_state.pop("dash_run", None)
            if new:
                st.session_state["last_result"] = new
                st.session_state["business_type"] = new["business_type"]
                st.session_state["location_point"] = new["point"]
                remember(new)
            st.rerun()

        if st.session_state.get("dash_error"):
            error_state(st.session_state["dash_error"])
        elif not result:
            empty_state()
        else:
            ctx = score_context(result)
            hero(result, ctx)
            section("The numbers", "The three values behind the score, ranked against every mapped spot in Bengaluru.", "01")
            metric_strip(result, ctx)
            score_summary(result, ctx)
            map_and_chart(result)
            recommendations(result)
            deeper_insights(result)
            action_bar(result, ctx)
