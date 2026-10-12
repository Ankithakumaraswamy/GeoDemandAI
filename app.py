import streamlit as st
import pandas as pd
import pickle
import time
import folium
from streamlit_folium import st_folium
import plotly.express as px

st.set_page_config(page_title="GeoDemand AI", page_icon="📍", layout="wide")

# ---------------- DEMO credentials ----------------
# NOTE: This is a UI-level demo gate for presentation purposes only —
# credentials are hardcoded and checked in memory. A real deployed app
# would need hashed passwords stored in a proper user database.
DEMO_USERNAME = "admin"
DEMO_PASSWORD = "geodemand123"

# ---------------- Plain, classic light styling ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, p, span, label, li {
    font-family: 'Inter', Arial, sans-serif !important;
    color: #1F2937 !important;
}
h1, h2, h3, h4 { color: #111827 !important; font-weight: 600 !important; }

.stApp { background: #FFFFFF; }

.main-title {
    font-size: 2.3rem; font-weight: 700 !important;
    color: #111827 !important;
    margin-bottom: 0px;
}
.subtitle { color: #6B7280 !important; font-size: 1rem; margin-top: 2px; }

.metric-card {
    background: #F9FAFB; border-radius: 10px; padding: 18px; text-align: center;
    border: 1px solid #E5E7EB;
}
.metric-value { font-size: 1.8rem; font-weight: 700 !important; color: #2563EB !important; }
.metric-label { color: #6B7280 !important; font-size: 0.82rem; letter-spacing: 0.3px; text-transform: uppercase; }

.verdict-box { padding: 14px 18px; border-radius: 8px; font-weight: 600 !important; font-size: 1.02rem; margin-top: 10px; border: 1px solid; }
.verdict-good { background: #D1FAE5; color: #065F46 !important; border-color: #A7F3D0; }
.verdict-mid  { background: #FEF3C7; color: #92400E !important; border-color: #FDE68A; }
.verdict-bad  { background: #FEE2E2; color: #991B1B !important; border-color: #FCA5A5; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #F3F4F6;
    border-right: 1px solid #E5E7EB;
}
section[data-testid="stSidebar"] * { color: #1F2937 !important; }

/* Bordered containers (login/setup cards) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF; border-radius: 10px !important; border: 1px solid #E5E7EB !important;
    padding: 8px;
}

/* Buttons */
.stButton > button {
    background: #2563EB !important;
    color: #FFFFFF !important; font-weight: 600 !important; border: none !important;
    border-radius: 8px !important; padding: 0.55rem 1rem !important;
}
.stButton > button:hover { background: #1D4ED8 !important; }

/* Dropdowns & text inputs */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #D1D5DB !important;
    color: #1F2937 !important;
    border-radius: 8px !important;
}
ul[data-baseweb="menu"] { background-color: #FFFFFF !important; border: 1px solid #D1D5DB !important; }
ul[data-baseweb="menu"] li { color: #1F2937 !important; }
ul[data-baseweb="menu"] li:hover { background-color: #F3F4F6 !important; }

/* Tabs */
.stTabs [data-baseweb="tab"] { color: #6B7280 !important; font-weight: 500 !important; }
.stTabs [aria-selected="true"] { color: #2563EB !important; }

/* Dataframe/table */
[data-testid="stDataFrame"] { border: 1px solid #E5E7EB !important; border-radius: 8px; }
[data-testid="stDataFrame"] * { color: #1F2937 !important; }
</style>
""", unsafe_allow_html=True)

# ---------------- Load data & model (cached) ----------------
@st.cache_data
def load_data():
    return pd.read_csv("bengaluru_features.csv")

@st.cache_resource
def load_model():
    with open("geodemand_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return model, le

# Compute success_probability for the WHOLE dataset only once, not on every click
@st.cache_data
def compute_all_probabilities(df, _model, _le):
    df = df.copy()
    X_all = df[['competition_score', 'demand_score']].copy()
    X_all['business_type_encoded'] = _le.transform(df['business_type'])
    df['success_probability'] = _model.predict_proba(
        X_all[['competition_score', 'demand_score', 'business_type_encoded']]
    )[:, 1]
    return df

# For a CHOSEN business type, score EVERY location in the city as if that
# business type were opened there — regardless of what's actually there today.
# This is what powers the "top alternative locations" recommendation.
@st.cache_data
def compute_probability_for_type(df, _model, _le, biz_type):
    df = df.copy()
    encoded = _le.transform([biz_type])[0]
    X = df[['competition_score', 'demand_score']].copy()
    X['business_type_encoded'] = encoded
    df['type_probability'] = _model.predict_proba(
        X[['competition_score', 'demand_score', 'business_type_encoded']]
    )[:, 1]
    return df

df = load_data()
model, le = load_model()
df = compute_all_probabilities(df, model, le)

# ---------------- Session state setup ----------------
if "stage" not in st.session_state:
    st.session_state.stage = "login"       # login -> setup -> dashboard
if "business_type" not in st.session_state:
    st.session_state.business_type = sorted(df['business_type'].unique())[0]
if "selected_name" not in st.session_state:
    st.session_state.selected_name = df['name'].iloc[0]


# =====================================================================
# STAGE 1 — LOGIN
# =====================================================================
if st.session_state.stage == "login":
    st.write("")
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.markdown('<p class="main-title" style="text-align:center;">📍 GeoDemand AI</p>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle" style="text-align:center;">Sign in to find your next business location</p>', unsafe_allow_html=True)
        st.write("")
        with st.container(border=True):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.button("Login", use_container_width=True):
                if username == DEMO_USERNAME and password == DEMO_PASSWORD:
                    st.session_state.stage = "setup"
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
            st.caption(f"Demo credentials — Username: `{DEMO_USERNAME}`  Password: `{DEMO_PASSWORD}`")
    st.stop()


# =====================================================================
# STAGE 2 — SETUP (business type + location search)
# =====================================================================
if st.session_state.stage == "setup":
    st.write("")
    col1, col2, col3 = st.columns([1, 1.3, 1])
    with col2:
        st.markdown('<p class="main-title" style="text-align:center;">Let\'s Find Your Best Location</p>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle" style="text-align:center;">Tell us what you\'re planning to open</p>', unsafe_allow_html=True)
        st.write("")
        with st.container(border=True):
            biz_type = st.selectbox("What type of business?", sorted(df['business_type'].unique()))

            location_name = st.selectbox(
                "Choose a reference location (type to search)",
                sorted(df['name'].unique())
            )

            if st.button("🚀 Find My Best Location", use_container_width=True):
                st.session_state.business_type = biz_type
                st.session_state.selected_name = location_name
                with st.spinner("🔍 Analyzing the best possible outcomes for your business..."):
                    time.sleep(2.5)
                st.session_state.stage = "dashboard"
                st.rerun()

            if st.button("← Log out", use_container_width=True):
                st.session_state.stage = "login"
                st.rerun()
    st.stop()


# =====================================================================
# STAGE 3 — DASHBOARD
# =====================================================================

# ---------------- Header ----------------
st.markdown('<p class="main-title">📍 GeoDemand AI</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Smart business location recommender for Bengaluru — powered by Machine Learning</p>', unsafe_allow_html=True)
st.write("")

# ---------------- Sidebar: refine search + log out ----------------
st.sidebar.markdown("### 🔎 Refine Your Search")

type_options = sorted(df['business_type'].unique())
business_type = st.sidebar.selectbox(
    "Business type to test", type_options,
    index=type_options.index(st.session_state.business_type)
)

all_location_names = sorted(df['name'].unique())
default_idx = all_location_names.index(st.session_state.selected_name) if st.session_state.selected_name in all_location_names else 0
selected_name = st.sidebar.selectbox(
    "Reference location (type to search)", all_location_names, index=default_idx
)

st.session_state.business_type = business_type
st.session_state.selected_name = selected_name

st.sidebar.caption("We test your chosen business type against this location's real competition & demand scores.")
st.sidebar.write("")
if st.sidebar.button("← Log out", use_container_width=True):
    st.session_state.stage = "login"
    st.rerun()

selected_row = df[df['name'] == selected_name].iloc[0]

# ---------------- Prediction ----------------
input_encoded = le.transform([business_type])[0]
comp_score = selected_row['competition_score']
demand_score = selected_row['demand_score']

X_input = pd.DataFrame([[comp_score, demand_score, input_encoded]],
                        columns=['competition_score', 'demand_score', 'business_type_encoded'])
probability = model.predict_proba(X_input)[0][1]

st.markdown("### Prediction Result")
c1, c2, c3 = st.columns(3)
for col, label, value in zip(
    [c1, c2, c3],
    ["Success Probability", "Competition Score", "Demand Score"],
    [f"{probability:.1%}", f"{comp_score:.0f}", f"{demand_score:.0f}"]
):
    col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
    """, unsafe_allow_html=True)

st.write("")
if probability > 0.6:
    st.markdown('<div class="verdict-box verdict-good">✅ Strong location — low competition, high demand.</div>', unsafe_allow_html=True)
elif probability > 0.3:
    st.markdown('<div class="verdict-box verdict-mid">⚠️ Moderate potential — worth more research.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="verdict-box verdict-bad">❌ High risk — competition too high or demand too low here.</div>', unsafe_allow_html=True)

# ---------------- Top 3 alternative locations for this business type ----------------
type_df = compute_probability_for_type(df, model, le, business_type)
top_alts = type_df[type_df['name'] != selected_name].sort_values(
    'type_probability', ascending=False
).drop_duplicates(subset=['latitude', 'longitude']).head(3)

st.write("")
st.markdown(f"### 🌟 Top 3 Alternative Locations for {business_type.title()}")
st.caption(f"Other spots in the city where a {business_type} is predicted to do well, ranked by success probability.")
alt_cols = st.columns(3)
for col, (_, alt_row) in zip(alt_cols, top_alts.iterrows()):
    col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{alt_row['type_probability']:.1%}</div>
            <div class="metric-label">{alt_row['name']}</div>
        </div>
    """, unsafe_allow_html=True)

# ---------------- Map ----------------
st.markdown("### 🗺️ Map View")
icon_color = "green" if probability > 0.6 else "orange" if probability > 0.3 else "red"
m = folium.Map(location=[selected_row['latitude'], selected_row['longitude']],
                zoom_start=14, tiles="OpenStreetMap")
folium.Marker(
    [selected_row['latitude'], selected_row['longitude']],
    popup=f"{selected_name}<br>Success chance: {probability:.1%}",
    tooltip=selected_name,
    icon=folium.Icon(color=icon_color, icon="star")
).add_to(m)

# Mark the top 3 alternative locations for this business type in gold
for _, alt_row in top_alts.iterrows():
    folium.Marker(
        [alt_row['latitude'], alt_row['longitude']],
        popup=f"Alternative: {alt_row['name']}<br>{business_type.title()} success chance: {alt_row['type_probability']:.1%}",
        tooltip=f"Alt: {alt_row['name']}",
        icon=folium.Icon(color="beige", icon="ok-sign")
    ).add_to(m)

st_folium(m, width=1000, height=450)

# ---------------- Insights (tabs) ----------------
st.markdown("### 📊 Dataset Insights")
tab1, tab2, tab3 = st.tabs(["Business Types", "Success Distribution", "Top Locations"])

# Plain professional blue-toned palette, cycled
accent_colors = ["#2563EB", "#0EA5E9", "#14B8A6", "#6366F1", "#0D9488", "#3B82F6"] * 3

light_layout = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_color="#1F2937",
    xaxis=dict(gridcolor="#E5E7EB"),
    yaxis=dict(gridcolor="#E5E7EB"),
)

with tab1:
    counts = df['business_type'].value_counts().reset_index()
    counts.columns = ['business_type', 'count']
    fig = px.bar(counts, x='business_type', y='count', color='business_type',
                 color_discrete_sequence=accent_colors)
    fig.update_layout(showlegend=False, **light_layout)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = px.histogram(df, x='success_probability', nbins=30,
                         color_discrete_sequence=["#2563EB"])
    fig2.update_layout(xaxis_title="Success Probability", yaxis_title="Number of Locations", **light_layout)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Most locations cluster at lower probabilities — genuinely strong spots are rare, which matches real-world risk.")

with tab3:
    top10 = df.sort_values('success_probability', ascending=False).head(10)[
        ['name', 'business_type', 'success_probability']
    ].copy()
    top10['success_probability'] = (top10['success_probability'] * 100).round(1).astype(str) + '%'
    st.dataframe(top10, use_container_width=True, hide_index=True)