"""Sign In / Create Account - "The Bengaluru Dossier".

Left: every business in the dataset drawn as a gold point (assets/login/dossier.html).
Right: member card with a live membership preview. Accounts live in users.json only.
"""
import json
import math
import re
import hashlib
from datetime import datetime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core.backend import df
from core.accounts import EMAIL_RE, create_user, email_taken, verify_login, issue_session
from core.session import go_to, sign_in
from views.common import asset, escape, inject_css

AUTH_PANEL_HEIGHT = 720


@st.cache_data
def constellation_payload():
    """Project the dataset's real coordinates into a unit square (read-only use of df)."""
    lat, lon = df['latitude'], df['longitude']
    lat0, lat1, lon0, lon1 = lat.min(), lat.max(), lon.min(), lon.max()
    k = math.cos(math.radians((lat0 + lat1) / 2))       # equirectangular correction
    w, h = (lon1 - lon0) * k, (lat1 - lat0)
    span = max(w, h)
    x = ((lon - lon0) * k + (span - w) / 2) / span
    y = ((lat1 - lat) + (span - h) / 2) / span
    pts = pd.concat([x, y], axis=1).round(4).to_numpy().ravel().tolist()

    sample = df[['name', 'business_type', 'latitude', 'longitude']].sample(400, random_state=7)
    pulses = [[round(((r.longitude - lon0) * k + (span - w) / 2) / span, 4),
               round(((lat1 - r.latitude) + (span - h) / 2) / span, 4),
               str(r.name), str(r.business_type).replace('_', ' ')]
              for r in sample.itertuples()]

    def gy(v): return round(((lat1 - v) + (span - h) / 2) / span, 4)
    def gx(v): return round(((v - lon0) * k + (span - w) / 2) / span, 4)
    grid = {"lat": [[gy(v), f"{v:.2f}°N"] for v in (12.85, 12.90, 12.95, 13.00, 13.05, 13.10)],
            "lon": [[gx(v), f"{v:.2f}°E"] for v in (77.50, 77.55, 77.60, 77.65, 77.70, 77.75)]}
    payload = {"pts": pts, "pulses": pulses, "grid": grid,
               "count": len(df), "types": int(df['business_type'].nunique())}
    return json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")


def field_msg(text, ok=False):
    cls = "gd-msg-ok" if ok else "gd-msg-err"
    icon = "✓" if ok else "!"
    return f'<div class="gd-msg {cls}"><b>{icon}</b><span>{text}</span></div>'


def password_strength(pw):
    score = 0
    if len(pw) >= 8: score += 1
    if len(pw) >= 12: score += 1
    if re.search(r"[a-z]", pw) and re.search(r"[A-Z]", pw): score += 1
    if re.search(r"\d", pw) and re.search(r"[^A-Za-z0-9]", pw): score += 1
    labels = ["Too short", "Fair", "Good", "Strong", "Excellent"]
    return score, labels[score]


def member_card_html(name, email):
    initials = "".join(part[0] for part in name.split()[:2]).upper() if name.strip() else "—"
    email_ok = bool(EMAIL_RE.match(email.strip())) if email else False
    member_id = ("GD-" + hashlib.sha1(email.strip().lower().encode()).hexdigest()[:6].upper()) if email_ok else "GD-······"
    name_html = escape(name.strip()) if name.strip() else '<span class="gd-placeholder">Your name</span>'
    sub_html = escape(email.strip()) if email.strip() else '<span class="gd-placeholder">your@email.com</span>'
    since = datetime.now().strftime("%b %Y")
    return f"""
<div class="gd-member">
  <div class="gd-member-top"><span class="gd-member-label">GeoDemand member · Bengaluru</span><span class="gd-member-chip"></span></div>
  <div class="gd-member-body">
    <div class="gd-member-mono">{escape(initials)}</div>
    <div><div class="gd-member-name">{name_html}</div><div class="gd-member-role">{sub_html}</div></div>
  </div>
  <div class="gd-member-meta"><div>Member ID<b>{member_id}</b></div><div>Member since<b>{since}</b></div></div>
</div>"""


def _switch_auth(mode):
    st.session_state["auth_mode"] = mode


def _go_sign_in_with(email):
    st.session_state["auth_mode"] = "Sign In"
    st.session_state["login_email"] = email.strip()


def _keep_auth_mode():
    # Clicking the active segment would deselect it; keep one option always selected.
    if st.session_state.get("auth_mode") is None:
        st.session_state["auth_mode"] = st.session_state.get("_auth_mode_last", "Sign In")
    st.session_state["_auth_mode_last"] = st.session_state["auth_mode"]


def render_login():
    st.markdown('<p class="gd-auth-lead">Welcome back. Pick up exactly where you left off.</p>', unsafe_allow_html=True)
    with st.form("gd_login", border=False):
        email = st.text_input("Email", placeholder="you@example.com", key="login_email")
        email_msg = st.empty()
        password = st.text_input("Password", type="password", placeholder="Your password", key="login_pw")
        pw_msg = st.empty()
        remember = st.checkbox("Remember me on this device for 30 days", key="login_remember")
        submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        form_msg = st.empty()

    if submitted:
        valid = True
        if not email.strip():
            email_msg.markdown(field_msg("Enter the email you registered with."), unsafe_allow_html=True); valid = False
        elif not EMAIL_RE.match(email.strip()):
            email_msg.markdown(field_msg("That doesn't look like a valid email address."), unsafe_allow_html=True); valid = False
        if not password:
            pw_msg.markdown(field_msg("Enter your password."), unsafe_allow_html=True); valid = False
        if valid:
            user = verify_login(email, password)
            if user is None:
                form_msg.markdown('<div class="gd-alert">That email and password don\'t match our records. '
                                  'Check them, or create an account.</div>', unsafe_allow_html=True)
            else:
                token = issue_session(user["email"]) if remember else None
                st.session_state["is_new_user"] = False
                st.session_state.pop("login_pw", None)
                go_to(sign_in(user, token))

    st.button("New to GeoDemand AI? Create an account →", key="to_register",
              on_click=_switch_auth, args=("Create Account",))


def render_register():
    preview = st.empty()
    tried = st.session_state.get("reg_tried", False)

    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Full name", placeholder="Ananya Rao", key="reg_name")
        name_slot = st.empty()
    with c2:
        email = st.text_input("Email", placeholder="you@example.com", key="reg_email")
        email_slot = st.empty()
    phone = st.text_input("Phone (optional)", placeholder="+91 98765 43210", key="reg_phone")
    phone_slot = st.empty()
    c3, c4 = st.columns(2)
    with c3:
        pw = st.text_input("Password", type="password", placeholder="At least 8 characters", key="reg_pw")
        pw_slot = st.empty()
    with c4:
        pw2 = st.text_input("Confirm password", type="password", placeholder="Repeat password", key="reg_pw2")
        pw2_slot = st.empty()

    preview.markdown(member_card_html(name, email), unsafe_allow_html=True)

    # ---- validation (shown once a field has a value, or after "Create my account" is clicked) ----
    errors = {}
    if len(name.strip()) < 2:
        errors["name"] = "Please enter your full name."
    if not email.strip():
        errors["email"] = "An email is needed to sign in later."
    elif not EMAIL_RE.match(email.strip()):
        errors["email"] = "That doesn't look like a valid email address."
    elif email_taken(email):
        errors["email"] = "This email already has an account."
    digits = re.sub(r"[\s\-()+]", "", phone)
    if phone.strip() and (not digits.isdigit() or not 7 <= len(digits) <= 15):
        errors["phone"] = "Use digits only, e.g. +91 98765 43210."
    if len(pw) < 8:
        errors["pw"] = "Use at least 8 characters."
    if pw2 != pw or not pw2:
        errors["pw2"] = "Passwords don't match yet." if pw2 else "Please repeat your password."

    def show(slot, key, value):
        if key in errors and (tried or value):
            slot.markdown(field_msg(errors[key]), unsafe_allow_html=True)

    show(name_slot, "name", name)
    show(email_slot, "email", email)
    show(phone_slot, "phone", phone)
    if pw:
        score, label = password_strength(pw)
        bars = "".join(f'<i class="{"on" if i < score else ""}"></i>' for i in range(4))
        pw_slot.markdown(f'<div class="gd-strength"><div class="gd-strength-bars">{bars}</div><span>{label}</span></div>',
                         unsafe_allow_html=True)
    elif tried:
        pw_slot.markdown(field_msg(errors["pw"]), unsafe_allow_html=True)
    show(pw2_slot, "pw2", pw2)
    if "pw2" not in errors and pw2:
        pw2_slot.markdown(field_msg("Passwords match", ok=True), unsafe_allow_html=True)

    if st.button("Create my account", type="primary", use_container_width=True, key="reg_submit"):
        if errors:
            st.session_state["reg_tried"] = True
            st.rerun()
        user = create_user(name, email, phone, pw, "")
        for k in ["reg_pw", "reg_pw2", "reg_tried"]:
            st.session_state.pop(k, None)
        sign_in(user)
        st.session_state["is_new_user"] = True
        go_to("onboarding")

    # After a failed attempt, say exactly what is missing right where the user is looking.
    if tried and errors:
        labels = {"name": "full name", "email": "email", "phone": "phone number",
                  "pw": "password", "pw2": "confirm password"}
        missing = ", ".join(labels[k] for k in errors)
        st.markdown(f'<div class="gd-alert">Almost there — please check your {missing}.</div>',
                    unsafe_allow_html=True)
    if errors.get("email") == "This email already has an account.":
        st.button("This is my email — sign in instead →", key="to_signin_email",
                  on_click=_go_sign_in_with, args=(email,))

    st.button("Already a member? Sign in →", key="to_signin", on_click=_switch_auth, args=("Sign In",))


def render_auth():
    inject_css("login/login.css")
    if st.button("← Back to home", key="auth_back"):
        go_to("landing")

    left, right = st.columns([1.08, 1], gap="large")
    with left:
        with st.container(key="gd_auth_left"):
            components.html(asset("login/dossier.html").replace("__DATA__", constellation_payload()),
                            height=AUTH_PANEL_HEIGHT)
    with right:
        with st.container(key="gd_auth_card"):
            st.markdown(asset("login/seal.html"), unsafe_allow_html=True)
            mode = st.segmented_control("Access", ["Sign In", "Create Account"], key="auth_mode",
                                        label_visibility="collapsed", on_change=_keep_auth_mode)
            if mode == "Create Account":
                render_register()
            else:
                render_login()
