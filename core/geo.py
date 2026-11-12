"""Real-world places: address search + reverse geocoding (OpenStreetMap Nominatim, no API key).

Nominatim's usage policy: identify the app in the User-Agent, max ~1 request/second,
cache results. Search only runs when the user submits, and every answer is cached for a day.
"""
import requests
import streamlit as st

NOMINATIM = "https://nominatim.openstreetmap.org"
HEADERS = {"User-Agent": "GeoDemandAI/1.0 (Bengaluru business location study; Streamlit)"}
BENGALURU_VIEWBOX = "77.35,13.25,77.90,12.70"     # lon_min,lat_max,lon_max,lat_min
BENGALURU_CENTER = (12.9716, 77.5946)

# Map layers (Esri tiles need no key; attribution is required and shown on the map).
TILE_STREET = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}"
TILE_SATELLITE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
TILE_LABELS = ("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/"
               "World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}")
ATTR_ESRI_STREET = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, USGS, &copy; OpenStreetMap contributors"
ATTR_ESRI_SAT = "Imagery &copy; Esri &mdash; Maxar, Earthstar Geographics, and the GIS User Community"


def short_label(display_name, parts=3):
    bits = [b.strip() for b in display_name.split(",") if b.strip()]
    return ", ".join(bits[:parts]) if bits else display_name


# Only successful answers are cached (for a day). A failed request raises inside the
# cached function, so the failure is NOT cached and the next try asks the service again.
@st.cache_data(ttl=86400, show_spinner=False)
def _search_places_cached(query):
    r = requests.get(f"{NOMINATIM}/search", headers=HEADERS, timeout=10, params={
        "q": query, "format": "jsonv2", "limit": 6, "countrycodes": "in",
        "viewbox": BENGALURU_VIEWBOX, "bounded": 1})
    r.raise_for_status()
    return [{"label": short_label(x["display_name"]), "full": x["display_name"],
             "lat": float(x["lat"]), "lon": float(x["lon"]), "kind": x.get("type", "")}
            for x in r.json()]


def search_places(query):
    """Places in/around Bengaluru matching the query. Returns (results, error_message)."""
    try:
        return _search_places_cached(query), None
    except (requests.RequestException, ValueError, KeyError):
        return [], "The map search service didn't respond. Check your internet connection and try again."


@st.cache_data(ttl=86400, show_spinner=False)
def _reverse_geocode_cached(lat, lon):
    r = requests.get(f"{NOMINATIM}/reverse", headers=HEADERS, timeout=10, params={
        "lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "format": "jsonv2", "zoom": 18, "addressdetails": 1})
    r.raise_for_status()
    data = r.json()
    return {"display_name": data.get("display_name"), "address": data.get("address") or {}}


def reverse_geocode(lat, lon):
    """Human-readable address for a point, or None if the service is unavailable."""
    try:
        name = _reverse_geocode_cached(lat, lon)["display_name"]
    except (requests.RequestException, ValueError):
        return None
    return (short_label(name), name) if name else None


AREA_KEYS = ("neighbourhood", "suburb", "quarter", "residential", "city_district", "village", "town")


def reverse_area(lat, lon):
    """Neighbourhood name for a point (e.g. 'Indiranagar'), or None."""
    try:
        address = _reverse_geocode_cached(lat, lon)["address"]
    except (requests.RequestException, ValueError):
        return None
    for key in AREA_KEYS:
        if address.get(key):
            return address[key]
    return None
