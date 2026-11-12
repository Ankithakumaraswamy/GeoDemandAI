"""Session state, navigation and the sign-in / sign-out flow."""
import streamlit as st

from core.backend import df
from core.accounts import resolve_session, revoke_session, get_user


def init_session_state():
    defaults = {
        "page": "landing",        # landing | auth | onboarding | loading | dashboard
        "user": None,             # logged-in user's email (key in users.json)
        "user_name": None,        # logged-in user's full name
        "auth_token": None,       # "remember me" session token (only its hash is stored)
        "is_new_user": False,     # True right after registering -> goes to onboarding
        "auth_mode": "Sign In",   # Sign In | Create Account (switch on the auth page)
        "business_type": sorted(df['business_type'].unique())[0],
        "location": df['name'].iloc[0],   # reference location name (same default as original app)
        # NOTE: the model has no budget / customer / timeline inputs — these are only
        # stored and shown back to the user; they cannot change any prediction.
        "budget": None,
        "target_customers": [],
        "timeline": None,
        "ob_step": 1,             # onboarding wizard step (1-3)
        "ob_type": None,          # business type picked on onboarding step 1 (what the model scores)
        "ob_other": False,        # True when the user chose "Other" and described their own idea
        "custom_business": None,  # the user's own description when they chose "Other"
        "location_point": None,   # {lat, lon, label, full, source, accuracy} — exact point to score
        "last_result": None,      # dict built from predict_for()/top_alternatives() output
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to(page):
    st.session_state["page"] = page
    st.rerun()


def open_auth(mode):
    st.session_state["auth_mode"] = mode
    go_to("auth")


def sign_in(user, token=None):
    """Put a verified user into the session and route them onward."""
    st.session_state["user"] = user["email"]
    st.session_state["user_name"] = user["name"]
    st.session_state["auth_token"] = token
    if token:
        st.query_params["session"] = token
    elif "session" in st.query_params:
        del st.query_params["session"]
    last = user.get("last_search")
    if (last and last.get("business_type") in set(df['business_type'])
            and last.get("lat") is not None and last.get("lon") is not None):
        st.session_state["business_type"] = last["business_type"]
        st.session_state["ob_type"] = last["business_type"]
        st.session_state["location"] = last["location"]
        st.session_state["location_point"] = {
            "lat": last["lat"], "lon": last["lon"], "label": last["location"],
            "full": last.get("address"), "source": last.get("source", "map"), "accuracy": None}
        st.session_state["is_new_user"] = False
        profile = user.get("profile") or {}
        st.session_state["custom_business"] = profile.get("custom_business")
        st.session_state["ob_other"] = bool(profile.get("custom_business"))
        st.session_state["budget"] = profile.get("budget")
        st.session_state["target_customers"] = profile.get("target_customers", [])
        st.session_state["timeline"] = profile.get("timeline")
        return "dashboard"
    st.session_state["ob_step"] = 1
    return "onboarding"


def sign_out():
    if st.session_state.get("auth_token"):
        revoke_session(st.session_state["auth_token"])
    if "session" in st.query_params:
        del st.query_params["session"]
    for key in ["user", "user_name", "auth_token", "last_result", "budget", "timeline", "ob_type",
                "custom_business", "location_point", "ob_results", "ob_last_click", "ob_geo_error"]:
        st.session_state[key] = None
    # Per-user dashboard state: the next person to sign in on this browser must not see it.
    for key in ["history", "dash_point", "dash_results", "dash_run", "dash_last_run", "dash_error",
                "map_focus", "dash_geo_pending", "ob_geo_pending"]:
        st.session_state.pop(key, None)
    st.session_state["ob_other"] = False
    st.session_state["target_customers"] = []
    st.session_state["ob_step"] = 1
    st.session_state["is_new_user"] = False
    go_to("landing")


def restore_session_from_url():
    """'Remember me': a valid ?session= token signs the user back in after a refresh."""
    if st.session_state.get("user"):
        return
    token = st.query_params.get("session")
    if not token:
        return
    email = resolve_session(token)
    user = get_user(email) if email else None
    if not user:
        del st.query_params["session"]
        return
    next_page = sign_in(user, token)
    if st.session_state["page"] in ("landing", "auth"):
        st.session_state["page"] = next_page
