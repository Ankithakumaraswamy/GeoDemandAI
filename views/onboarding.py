"""Onboarding — a 3-step guided wizard for new users.

Step 1  business type   tiles generated from the model's own label encoder, plus "Other"
                        (the user's own idea, scored as the closest category the model knows)
Step 2  location        real map: address search, current location (browser GPS), or click to drop
                        a pin. Scores are computed at that exact point (core.features).
Step 3  about you       UI-only context: stored and shown back, never sent to the model
"""
import folium
import streamlit as st
from folium.plugins import Fullscreen
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

from core.backend import df, le
from core.accounts import save_onboarding
from core.features import (COMPETITION_RADIUS_M, DEMAND_RADIUS_M, distances_m,
                           in_coverage, point_features)
from core.geo import (ATTR_ESRI_SAT, ATTR_ESRI_STREET, BENGALURU_CENTER, TILE_LABELS,
                      TILE_SATELLITE, TILE_STREET, reverse_geocode, search_places)
from core.insights import plural
from core.session import go_to
from views.common import escape, inject_css

# Icons are decoration only. The list of types comes from the backend (le.classes_);
# any type without an entry here simply gets the generic storefront icon.
TYPE_ICONS = {
    "bakery": "bakery_dining", "bank": "account_balance", "cafe": "local_cafe",
    "clinic": "medical_services", "clothes": "checkroom", "electronics": "devices",
    "fuel": "local_gas_station", "hardware": "hardware", "hospital": "local_hospital",
    "mobile_phone": "smartphone", "pharmacy": "local_pharmacy", "restaurant": "restaurant",
    "salon": "content_cut", "school": "school", "supermarket": "local_grocery_store",
}

# "Other": words in the user's idea -> the closest category the model can score.
# Only a suggestion; the user confirms or changes it.
CLOSEST_HINTS = {
    "coffee": "cafe", "tea": "cafe", "chai": "cafe", "juice": "cafe", "dessert": "cafe", "ice cream": "cafe",
    "bistro": "restaurant", "food": "restaurant", "dhaba": "restaurant", "biryani": "restaurant",
    "pizza": "restaurant", "bar": "restaurant", "pub": "restaurant", "kitchen": "restaurant", "mess": "restaurant",
    "cake": "bakery", "sweet": "bakery", "bread": "bakery", "patisserie": "bakery",
    "medical": "pharmacy", "chemist": "pharmacy", "medicine": "pharmacy",
    "doctor": "clinic", "dental": "clinic", "dentist": "clinic", "diagnostic": "clinic", "physio": "clinic", "lab": "clinic",
    "nursing": "hospital", "maternity": "hospital",
    "spa": "salon", "beauty": "salon", "parlour": "salon", "parlor": "salon", "barber": "salon", "nail": "salon",
    "grocery": "supermarket", "kirana": "supermarket", "mart": "supermarket", "organic": "supermarket", "provision": "supermarket",
    "boutique": "clothes", "fashion": "clothes", "tailor": "clothes", "garment": "clothes", "saree": "clothes", "shoe": "clothes",
    "mobile": "mobile_phone", "phone": "mobile_phone", "sim": "mobile_phone",
    "laptop": "electronics", "computer": "electronics", "appliance": "electronics", "gadget": "electronics",
    "tuition": "school", "coaching": "school", "academy": "school", "preschool": "school", "playschool": "school", "training": "school",
    "petrol": "fuel", "diesel": "fuel", "charging": "fuel",
    "paint": "hardware", "tools": "hardware", "plumbing": "hardware", "electrical": "hardware", "sanitary": "hardware",
    "atm": "bank", "finance": "bank", "loan": "bank",
}

BUDGETS = ["Under ₹5 L", "₹5 – 15 L", "₹15 – 50 L", "₹50 L – 1 Cr", "Above ₹1 Cr"]
CUSTOMERS = ["Students", "Office workers", "Families", "Tourists"]
TIMELINES = ["Within 3 months", "3 – 6 months", "6 – 12 months", "Just exploring"]
STEPS = ["Business", "Location", "About you"]
GEO_ERRORS = {1: "Location permission was blocked. Allow location for this site in your browser, then try again.",
              2: "Your device couldn't determine its location. Try searching for your area instead.",
              3: "Finding your location took too long. Try again, or search for your area."}


def pretty(biz_type):
    return biz_type.replace("_", " ").title()


@st.cache_data
def business_types():
    """Every type the model knows, with its real count in the dataset."""
    counts = df['business_type'].value_counts()
    return [(t, int(counts.get(t, 0))) for t in sorted(le.classes_)]


def suggest_category(idea):
    text = idea.lower()
    for word, cat in CLOSEST_HINTS.items():
        if word in text:
            return cat
    for t in le.classes_:                       # "cafe", "salon" ... typed directly
        if pretty(t).lower() in text:
            return t
    return None


def business_display():
    """What the user is opening, as they described it."""
    custom = st.session_state.get("custom_business")
    biz = st.session_state.get("ob_type")
    if custom and biz:
        return f"{custom} (scored as {pretty(biz)})"
    return pretty(biz) if biz else "—"


# ---------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------
def progress_header(step):
    first = (st.session_state.get("user_name") or "").split(" ")[0]
    greet = f"Welcome, {escape(first)}" if first else "Welcome"
    segs = "".join(
        f'<div class="ob-seg {"done" if i < step else ""} {"now" if i == step else ""}">'
        f'<i></i><span>{i}. {label}</span></div>'
        for i, label in enumerate(STEPS, start=1))
    st.markdown(f"""
<div class="ob-head">
  <div class="gd-eyebrow">{greet} · Step {step} of {len(STEPS)}</div>
  <div class="ob-progress">{segs}</div>
</div>""", unsafe_allow_html=True)


def step_title(title, sub):
    st.markdown(f'<div class="ob-title">{title}</div><p class="ob-sub">{sub}</p>', unsafe_allow_html=True)


def nav(back=True, next_label="Continue", next_disabled=False, primary_key="ob_next"):
    st.write("")
    c_back, _, c_next = st.columns([1, 2, 1.3])
    went_back = back and c_back.button("← Back", use_container_width=True, key=f"{primary_key}_back")
    went_next = c_next.button(next_label, type="primary", use_container_width=True,
                              disabled=next_disabled, key=primary_key)
    return went_back, went_next


def highlight_tile(key):
    st.markdown(f"<style>.st-key-{key} button {{ border-color: var(--gd-gold) !important;"
                f" background: linear-gradient(180deg,#FFFFFF,rgba(232,217,181,.45)) !important;"
                f" box-shadow: 0 10px 26px rgba(154,123,47,.18), inset 0 0 0 1px var(--gd-gold) !important; }}"
                f" .st-key-{key} button [data-testid='stIconMaterial'] {{ color: var(--gd-gold-deep) !important; }}"
                f"</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Step 1 — business
# ---------------------------------------------------------------------
def step_business():
    step_title("What would you like to open?",
               "Choose a category our model was trained on — or pick <b>Other</b> and describe your own idea.")
    other = st.session_state.get("ob_other", False)
    chosen = st.session_state.get("ob_type")
    highlight_tile("tile_other" if other else f"tile_{chosen}" if chosen else "none")

    tiles = business_types() + [("__other__", None)]
    per_row = 4
    with st.container(key="ob_tiles"):
        for start in range(0, len(tiles), per_row):
            cols = st.columns(per_row)
            for col, (t, n) in zip(cols, tiles[start:start + per_row]):
                if t == "__other__":
                    if col.button("**Other**  \nDescribe your idea", key="tile_other",
                                  icon=":material/edit_note:", use_container_width=True):
                        st.session_state["ob_other"] = True
                        st.session_state["ob_type"] = None
                        st.rerun()
                    continue
                if col.button(f"**{pretty(t)}**  \n{n:,} mapped", key=f"tile_{t}",
                              icon=f":material/{TYPE_ICONS.get(t, 'storefront')}:", use_container_width=True):
                    st.session_state["ob_other"] = False
                    st.session_state["custom_business"] = None
                    st.session_state["ob_type"] = t
                    st.rerun()

    if other:
        with st.container(key="ob_other_card"):
            st.markdown('<div class="ob-other-title">Tell us about your idea</div>', unsafe_allow_html=True)
            c1, c2 = st.columns([1.2, 1], gap="medium")
            with c1:
                idea = st.text_input("What do you want to open?", key="ob_custom_name",
                                     value=st.session_state.get("custom_business") or "",
                                     placeholder="e.g. Gym, Bookstore café, Pet grooming studio")
            suggestion = suggest_category(idea) if idea.strip() else None
            options = sorted(le.classes_)
            with c2:
                cat = st.selectbox("Closest category we can score", options, format_func=pretty,
                                   index=options.index(suggestion) if suggestion else None,
                                   placeholder="Choose the closest match",
                                   key=f"ob_other_cat_{suggestion or 'none'}")
            st.markdown('<p class="ob-note">Our model was trained on these 15 categories, so your idea is '
                        'scored using the closest one. Your own description is kept and shown in your report.'
                        + (f' Suggested from your description: <b>{pretty(suggestion)}</b>.' if suggestion else '')
                        + '</p>', unsafe_allow_html=True)
            st.session_state["custom_business"] = idea.strip() or None
            st.session_state["ob_type"] = cat if idea.strip() else None
        ready = bool(idea.strip() and cat)
    else:
        ready = bool(chosen)
        if chosen:
            st.markdown(f'<div class="ob-picked"><span class="gd-badge gd-badge-gold">Selected</span>'
                        f'&nbsp; {pretty(chosen)}</div>', unsafe_allow_html=True)

    _, go = nav(back=False, next_disabled=not ready, primary_key="ob_next1")
    if go:
        st.session_state["ob_step"] = 2
        st.rerun()


# ---------------------------------------------------------------------
# Step 2 — location on a real map
# ---------------------------------------------------------------------
def set_point(lat, lon, source, label=None, full=None, accuracy=None):
    if label is None:
        found = reverse_geocode(round(lat, 6), round(lon, 6))
        label, full = found if found else (f"{lat:.5f}° N, {lon:.5f}° E", None)
    st.session_state["location_point"] = {"lat": float(lat), "lon": float(lon), "label": label,
                                          "full": full, "source": source, "accuracy": accuracy}
    st.session_state["location"] = label


def location_controls():
    # --- search ---
    with st.form("ob_search_form", border=False):
        c_q, c_b = st.columns([2, 1], vertical_alignment="bottom")
        query = c_q.text_input("Search a place in Bengaluru", key="ob_query",
                               placeholder="Street, area or landmark — e.g. 100 Feet Road, Indiranagar")
        searched = c_b.form_submit_button("Search", icon=":material/search:", use_container_width=True)
    if searched and query.strip():
        results, err = search_places(query.strip())
        st.session_state["ob_results"] = {"query": query.strip(), "items": results, "error": err}

    res = st.session_state.get("ob_results")
    if res:
        if res["error"]:
            st.markdown(f'<div class="gd-alert">{escape(res["error"])}</div>', unsafe_allow_html=True)
        elif not res["items"]:
            st.markdown(f'<p class="ob-note">No places found in Bengaluru for “{escape(res["query"])}”. '
                        'Try a nearby landmark, road or area name.</p>', unsafe_allow_html=True)
        else:
            with st.container(key="ob_results"):
                for i, item in enumerate(res["items"]):
                    kind = item["kind"].replace("_", " ").title()
                    if st.button(f"**{item['label']}**  \n{kind}", key=f"ob_res_{i}",
                                 icon=":material/location_on:", use_container_width=True):
                        set_point(item["lat"], item["lon"], "search", item["label"], item["full"])
                        st.session_state["ob_results"] = None
                        st.rerun()

    st.markdown('<div class="ob-or"><span>or</span></div>', unsafe_allow_html=True)

    # --- current location (browser GPS) ---
    if st.button("Use my current location", key="ob_geo_btn", icon=":material/my_location:",
                 use_container_width=True):
        st.session_state["ob_geo_pending"] = True
        st.session_state["ob_geo_nonce"] = st.session_state.get("ob_geo_nonce", 0) + 1
    if st.session_state.get("ob_geo_pending"):
        loc = get_geolocation(component_key=f"ob_geo_{st.session_state['ob_geo_nonce']}")
        if loc is None:
            st.markdown('<p class="ob-note">Waiting for your browser… allow location access when asked.</p>',
                        unsafe_allow_html=True)
        else:
            st.session_state["ob_geo_pending"] = False
            if "coords" in loc:
                c = loc["coords"]
                set_point(c["latitude"], c["longitude"], "gps", accuracy=c.get("accuracy"))
                st.rerun()
            else:
                code = (loc.get("error") or {}).get("code")
                st.session_state["ob_geo_error"] = GEO_ERRORS.get(code, "Couldn't read your location. Try searching instead.")
    if st.session_state.get("ob_geo_error") and not st.session_state.get("ob_geo_pending"):
        st.markdown(f'<div class="gd-alert">{escape(st.session_state["ob_geo_error"])}</div>', unsafe_allow_html=True)

    st.markdown('<p class="ob-hint">…or click anywhere on the map to drop your pin.</p>', unsafe_allow_html=True)


def location_card(point, biz):
    source = {"search": "From search", "gps": "Your current location", "map": "Pinned on the map",
              "recommendation": "Recommended spot"}.get(point.get("source"), "Saved location")
    acc = f" · accurate to ~{point['accuracy']:.0f} m" if point.get("accuracy") else ""
    full = f'<div class="ob-loc-meta ob-loc-full">{escape(point["full"])}</div>' if point.get("full") else ""
    covered = in_coverage(point["lat"], point["lon"])
    stats = ""
    if covered:
        comp, demand = point_features(point["lat"], point["lon"], biz)
        stats = (f'<div class="ob-stats"><div><b>{demand:,}</b><span>businesses within 1 km</span></div>'
                 f'<div><b>{comp:,}</b><span>existing {escape(plural(biz))} within 500 m</span></div></div>')
    st.markdown(f"""
<div class="ob-loc">
  <div class="ob-loc-src"><span class="gd-badge gd-badge-gold">{source}</span></div>
  <div class="ob-loc-name">{escape(point["label"])}</div>
  {full}
  <div class="ob-loc-meta">{point["lat"]:.5f}° N · {point["lon"]:.5f}° E{acc}</div>
  {stats}
</div>""", unsafe_allow_html=True)
    if not covered:
        st.markdown('<div class="gd-alert">This point is outside the area our Bengaluru dataset covers, '
                    'so the model can\'t score it reliably. Pick a location inside the city.</div>',
                    unsafe_allow_html=True)
    return covered


def build_map(point, biz):
    center = [point["lat"], point["lon"]] if point else list(BENGALURU_CENTER)
    m = folium.Map(location=center, zoom_start=16 if point else 12, tiles=None,
                   control_scale=True, scrollWheelZoom=True)
    folium.TileLayer(TILE_STREET, attr=ATTR_ESRI_STREET, name="Street", max_zoom=19).add_to(m)
    folium.TileLayer(TILE_SATELLITE, attr=ATTR_ESRI_SAT, name="Satellite", max_zoom=19, show=False).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)
    folium.TileLayer(TILE_LABELS, attr="Esri", name="Place labels", overlay=True, show=False).add_to(m)
    Fullscreen(position="topleft").add_to(m)
    m.get_root().header.add_child(folium.Element(
        "<style>.leaflet-container{font-family:Inter,Arial,sans-serif}"
        ".leaflet-control-attribution{font-size:9px}"
        ".leaflet-control-layers{border-radius:10px!important;border:1px solid #E8D9B5!important;"
        "box-shadow:0 8px 24px rgba(0,0,0,.08)!important;font-size:12px;padding:4px 8px!important}"
        ".leaflet-control-layers-selector{accent-color:#B8963E}</style>"))
    if point:
        lat, lon = point["lat"], point["lon"]
        folium.Circle([lat, lon], radius=DEMAND_RADIUS_M, color="#B8963E", weight=2, fill=True,
                      fill_color="#E8D9B5", fill_opacity=0.10, dash_array="6 6",
                      tooltip="1 km demand radius").add_to(m)
        folium.Circle([lat, lon], radius=COMPETITION_RADIUS_M, color="#B5654A", weight=1.6, fill=False,
                      dash_array="4 6", tooltip="500 m competition radius").add_to(m)
        d = distances_m(lat, lon)
        near = df[d <= DEMAND_RADIUS_M]
        for r in near.itertuples():
            same = r.business_type == biz
            folium.CircleMarker([r.latitude, r.longitude], radius=5 if same else 3.2, weight=1,
                                color="#FFFFFF", fill=True, fill_color="#B5654A" if same else "#B8963E",
                                fill_opacity=0.95 if same else 0.75,
                                tooltip=f"{r.name} · {pretty(r.business_type)}").add_to(m)
        pin = ('<svg width="34" height="46" viewBox="0 0 34 46" xmlns="http://www.w3.org/2000/svg">'
               '<path d="M17 45C17 45 32 28.5 32 17A15 15 0 0 0 2 17C2 28.5 17 45 17 45Z" '
               'fill="#B8963E" stroke="#FFFFFF" stroke-width="2"/><circle cx="17" cy="17" r="6" fill="#FFFFFF"/></svg>')
        folium.Marker([lat, lon], tooltip=point["label"],
                      icon=folium.DivIcon(html=pin, icon_size=(34, 46), icon_anchor=(17, 45))).add_to(m)
    folium.LayerControl(position="topright", collapsed=False).add_to(m)
    return m


def step_location():
    biz = st.session_state["ob_type"]
    step_title("Where are you planning?",
               f"Find the exact spot on the real map. We'll score a {escape(business_display().lower())} "
               "using the competition and demand at that point.")
    point = st.session_state.get("location_point")

    left, right = st.columns([1, 1.45], gap="large")
    with left:
        location_controls()
        covered = location_card(point, biz) if point else False
        if point:
            st.markdown(f"""
<div class="ob-legend">
  <span><i class="ring gold"></i>{DEMAND_RADIUS_M // 1000} km demand radius</span>
  <span><i class="ring terra"></i>{COMPETITION_RADIUS_M} m competition radius</span>
  <span><i class="dot gold"></i>Businesses nearby</span>
  <span><i class="dot terra"></i>Existing {escape(plural(biz))}</span>
</div>""", unsafe_allow_html=True)

    with right:
        with st.container(key="ob_map"):
            out = st_folium(build_map(point, biz), height=520, use_container_width=True,
                            returned_objects=["last_clicked"], key="ob_map_widget")
        clicked = (out or {}).get("last_clicked")
        if clicked:
            click = (round(clicked["lat"], 6), round(clicked["lng"], 6))
            if click != st.session_state.get("ob_last_click"):
                st.session_state["ob_last_click"] = click
                set_point(click[0], click[1], "map")
                st.rerun()

    back, go = nav(primary_key="ob_next2", next_disabled=not (point and covered))
    if back:
        st.session_state["ob_step"] = 1
        st.rerun()
    if go:
        st.session_state["ob_step"] = 3
        st.rerun()


# ---------------------------------------------------------------------
# Step 3 — about you
# ---------------------------------------------------------------------
def step_about():
    step_title("A little more about you",
               "Optional details that personalise your report.")
    st.markdown('<div class="ob-info">These answers are saved with your plan and shown in your report. '
                'The prediction model only uses business type, competition and demand, '
                'so they <b>do not change your success score</b>.</div>', unsafe_allow_html=True)

    left, right = st.columns([1.4, 1], gap="large")
    with left:
        budget = st.select_slider("Budget range", BUDGETS,
                                  value=st.session_state.get("budget") or BUDGETS[1], key="ob_budget")
        customers = st.pills("Target customers", CUSTOMERS, selection_mode="multi",
                             default=st.session_state.get("target_customers") or None, key="ob_customers")
        timeline = st.segmented_control("When do you plan to open?", TIMELINES,
                                        default=st.session_state.get("timeline"), key="ob_timeline")
    # Keep answers outside the widget keys: Streamlit drops a widget's state when the user
    # goes Back (the widget isn't drawn), and these are what re-fill it on return.
    st.session_state["budget"] = budget
    st.session_state["target_customers"] = list(customers or [])
    st.session_state["timeline"] = timeline
    with right:
        rows = [("Business", business_display()),
                ("Location", st.session_state["location_point"]["label"]),
                ("Budget", budget),
                ("Customers", ", ".join(customers) if customers else "—"),
                ("Timeline", timeline or "—")]
        items = "".join(f'<div class="ob-sum-row"><span>{k}</span><b>{escape(v)}</b></div>' for k, v in rows)
        st.markdown(f'<div class="ob-summary"><div class="gd-eyebrow">Your plan</div>{items}</div>',
                    unsafe_allow_html=True)

    back, go = nav(next_label="Generate My Analysis", primary_key="ob_finish")
    if back:
        st.session_state["ob_step"] = 2
        st.rerun()
    if go:
        point = st.session_state["location_point"]
        st.session_state["business_type"] = st.session_state["ob_type"]
        st.session_state["location"] = point["label"]
        st.session_state["last_result"] = None
        if st.session_state.get("user"):
            save_onboarding(
                st.session_state["user"], st.session_state["business_type"], point,
                {"budget": budget, "target_customers": list(customers or []), "timeline": timeline,
                 "custom_business": st.session_state.get("custom_business")})
        st.session_state["is_new_user"] = False
        go_to("loading")


# ---------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------
def render_onboarding():
    inject_css("onboarding/onboarding.css")
    if (st.session_state.get("ob_type") is None and not st.session_state.get("ob_other")
            and not st.session_state.get("is_new_user")):
        # Returning users re-running onboarding start from their current search.
        st.session_state["ob_type"] = st.session_state.get("business_type")
    step = st.session_state.get("ob_step", 1)
    if step > 1 and not st.session_state.get("ob_type"):
        step = st.session_state["ob_step"] = 1
    if step > 2 and not st.session_state.get("location_point"):
        step = st.session_state["ob_step"] = 2

    with st.container(key="ob_card"):
        progress_header(step)
        {1: step_business, 2: step_location, 3: step_about}[step]()
