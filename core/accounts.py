"""User accounts - stored ONLY in users.json next to app.py.

Never touches the project's datasets, model files or backend code.
Passwords: salted PBKDF2-SHA256 (hashlib). "Remember me" tokens: only their SHA-256 is stored.
"""
import json
import os
import re
import hmac
import hashlib
import secrets
from datetime import datetime, timedelta
from pathlib import Path

USERS_FILE = Path(__file__).resolve().parent.parent / "users.json"   # project root, next to app.py
PBKDF2_ROUNDS = 200_000
SESSION_DAYS = 30
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
ROLES = ["Aspiring entrepreneur", "Existing business owner", "Investor", "Student/Researcher"]


def _blank_store():
    return {"users": {}, "sessions": {}}


def load_store():
    if not USERS_FILE.exists():
        store = _blank_store()
        save_store(store)
        return store
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            store = json.load(f)
        if not isinstance(store, dict):
            raise ValueError("users.json is not an object")
    except (json.JSONDecodeError, ValueError):
        # Keep the unreadable file for inspection instead of silently wiping accounts.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        USERS_FILE.replace(USERS_FILE.with_name(f"users.corrupt-{stamp}.json"))
        store = _blank_store()
        save_store(store)
        return store
    store.setdefault("users", {})
    store.setdefault("sessions", {})
    return store


def save_store(store):
    tmp = USERS_FILE.with_name(USERS_FILE.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)
    os.replace(tmp, USERS_FILE)          # atomic: never leaves a half-written file


def hash_password(password, salt_hex):
    # Salted SHA-256 via PBKDF2 (hashlib), many rounds so leaked hashes are slow to crack.
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                               bytes.fromhex(salt_hex), PBKDF2_ROUNDS).hex()


def create_user(name, email, phone, password, role):
    store = load_store()
    key = email.strip().lower()
    salt = secrets.token_hex(16)
    store["users"][key] = {
        "name": name.strip(),
        "email": key,
        "phone": phone.strip(),
        "role": role,
        "salt": salt,
        "pw_hash": hash_password(password, salt),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "last_search": None,
    }
    save_store(store)
    return store["users"][key]


def email_taken(email):
    return email.strip().lower() in load_store()["users"]


def verify_login(email, password):
    user = load_store()["users"].get(email.strip().lower())
    if not user:
        return None
    candidate = hash_password(password, user["salt"])
    return user if hmac.compare_digest(candidate, user["pw_hash"]) else None


def get_user(email):
    return load_store()["users"].get(email)


def _token_key(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def issue_session(email):
    token = secrets.token_urlsafe(24)
    store = load_store()
    now = datetime.now()
    # drop expired sessions while we're here
    store["sessions"] = {k: v for k, v in store["sessions"].items()
                         if datetime.fromisoformat(v["expires"]) > now}
    store["sessions"][_token_key(token)] = {
        "email": email, "expires": (now + timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")}
    save_store(store)
    return token


def resolve_session(token):
    entry = load_store()["sessions"].get(_token_key(token))
    if entry and datetime.fromisoformat(entry["expires"]) > datetime.now():
        return entry["email"]
    return None


def revoke_session(token):
    store = load_store()
    if store["sessions"].pop(_token_key(token), None) is not None:
        save_store(store)


def save_last_search(email, business_type, location):
    store = load_store()
    if email in store["users"]:
        store["users"][email]["last_search"] = {
            "business_type": business_type, "location": location,
            "saved_at": datetime.now().isoformat(timespec="seconds")}
        save_store(store)


def save_onboarding(email, business_type, point, profile):
    """Store the onboarding answers: the search (type + exact map point) and the UI-only profile."""
    store = load_store()
    if email in store["users"]:
        now = datetime.now().isoformat(timespec="seconds")
        store["users"][email]["last_search"] = {
            "business_type": business_type,
            "location": point["label"], "lat": point["lat"], "lon": point["lon"],
            "address": point.get("full"), "source": point["source"], "saved_at": now}
        store["users"][email]["profile"] = dict(profile, saved_at=now)
        store["users"][email]["onboarded"] = True
        save_store(store)


def save_search(email, business_type, point):
    """Remember the latest analysed search so returning users land on it."""
    store = load_store()
    if email in store["users"]:
        store["users"][email]["last_search"] = {
            "business_type": business_type,
            "location": point["label"], "lat": point["lat"], "lon": point["lon"],
            "address": point.get("full"), "source": point.get("source", "map"),
            "saved_at": datetime.now().isoformat(timespec="seconds")}
        save_store(store)
