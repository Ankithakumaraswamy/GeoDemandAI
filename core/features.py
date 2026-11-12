"""Score ANY real point in Bengaluru.

Uses the SAME feature definitions that built the training data (phase3_features.ipynb):
  competition_score = number of same-type businesses within 500 m   (haversine, R = 6,371,000 m)
  demand_score      = number of businesses of any type within 1 km
and the UNCHANGED trained model + label encoder from core.backend.

For a row that already exists in the dataset, passing its index as `exclude_index`
(the business itself is not counted) reproduces the stored scores exactly.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from core.backend import df, model, le

EARTH_RADIUS_M = 6371000
COMPETITION_RADIUS_M = 500
DEMAND_RADIUS_M = 1000

_LAT = np.radians(df['latitude'].to_numpy())
_LON = np.radians(df['longitude'].to_numpy())
_TYPES = df['business_type'].to_numpy()

# Area the dataset covers: predictions outside it would be extrapolation.
COVERAGE = {
    "lat_min": float(df['latitude'].min()), "lat_max": float(df['latitude'].max()),
    "lon_min": float(df['longitude'].min()), "lon_max": float(df['longitude'].max()),
}


def distances_m(lat, lon):
    """Haversine distance (metres) from one point to every business — same formula as phase 3."""
    lat1, lon1 = np.radians(lat), np.radians(lon)
    dlat, dlon = _LAT - lat1, _LON - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(_LAT) * np.sin(dlon / 2) ** 2
    return EARTH_RADIUS_M * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def point_features(lat, lon, business_type, exclude_index=None):
    """(competition_score, demand_score) at a point for a given business type."""
    d = distances_m(lat, lon)
    competitors = (_TYPES == business_type) & (d <= COMPETITION_RADIUS_M)
    nearby = d <= DEMAND_RADIUS_M
    if exclude_index is not None:
        competitors[exclude_index] = False
        nearby[exclude_index] = False
    return int(competitors.sum()), int(nearby.sum())


def in_coverage(lat, lon):
    return (COVERAGE["lat_min"] <= lat <= COVERAGE["lat_max"]
            and COVERAGE["lon_min"] <= lon <= COVERAGE["lon_max"])


@lru_cache(maxsize=32)
def rank_locations(business_type):
    """Score opening `business_type` at every location in the dataset, the same way as
    predict_at_point (all same-type businesses within 500 m and all businesses within
    1 km of that spot count). Returns a DataFrame sorted best-first. Cached per type."""
    coords = np.column_stack([_LAT, _LON])
    same = _TYPES == business_type
    competition = BallTree(coords[same], metric='haversine').query_radius(
        coords, r=COMPETITION_RADIUS_M / EARTH_RADIUS_M, count_only=True)
    demand = BallTree(coords, metric='haversine').query_radius(
        coords, r=DEMAND_RADIUS_M / EARTH_RADIUS_M, count_only=True)
    X = pd.DataFrame({'competition_score': competition, 'demand_score': demand,
                      'business_type_encoded': le.transform([business_type])[0]})
    probability = model.predict_proba(X[['competition_score', 'demand_score', 'business_type_encoded']])[:, 1]
    ranked = pd.DataFrame({
        'name': df['name'].to_numpy(), 'existing_type': _TYPES,
        'latitude': df['latitude'].to_numpy(), 'longitude': df['longitude'].to_numpy(),
        'competition_score': competition, 'demand_score': demand, 'probability': probability})
    # Ties are common at the top: prefer more demand, then less competition.
    return ranked.sort_values(['probability', 'demand_score', 'competition_score'],
                              ascending=[False, False, True]).reset_index(drop=True)


RECOMMEND_RADIUS_M = DEMAND_RADIUS_M   # recommendations stay inside the analysed 1 km area
SAME_SPOT_M = 30                       # closer than this to the pin is the pin itself
MIN_GAP_M = 150                        # keep the recommended spots visibly distinct


def best_alternatives(business_type, lat, lon, k=3, radius_m=RECOMMEND_RADIUS_M,
                      min_gap_m=MIN_GAP_M, same_spot_m=SAME_SPOT_M):
    """Top-k alternative spots WITHIN `radius_m` of the user's pin (the analysed 1 km area).

    Candidates are the dataset's real sites around the pin, each scored for `business_type`
    exactly like predict_at_point. Ties (common, the model saturates) are broken by more
    demand, then less competition, then shorter distance from the pin. Picks are kept at
    least `min_gap_m` apart; if that leaves fewer than k, the gap rule is relaxed so the
    user still gets k distinct sites when the area has them. Each pick carries `distance_m`.
    """
    ranked = rank_locations(business_type).drop_duplicates(subset=['latitude', 'longitude'])
    lat_r, lon_r = np.radians(ranked['latitude'].to_numpy()), np.radians(ranked['longitude'].to_numpy())
    lat0, lon0 = np.radians(lat), np.radians(lon)
    a = (np.sin((lat_r - lat0) / 2) ** 2
         + np.cos(lat0) * np.cos(lat_r) * np.sin((lon_r - lon0) / 2) ** 2)
    dist = EARTH_RADIUS_M * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    near = ranked.assign(distance_m=dist)
    near = near[(near['distance_m'] <= radius_m) & (near['distance_m'] >= same_spot_m)]
    near = near.sort_values(['probability', 'demand_score', 'competition_score', 'distance_m'],
                            ascending=[False, False, True, True])
    rows = [r._asdict() for r in near.itertuples(index=False)]

    picks = []
    for gap in (min_gap_m, 0):
        for row in rows:
            if len(picks) == k:
                break
            if any(p is row for p in picks):
                continue
            if any(_haversine_m(p['latitude'], p['longitude'], row['latitude'], row['longitude']) < gap
                   for p in picks):
                continue
            picks.append(row)
        if len(picks) == k:
            break
    for p in picks:
        p['distance_m'] = float(p['distance_m'])
    picks.sort(key=lambda p: (-p['probability'], -p['demand_score'], p['competition_score'], p['distance_m']))
    return picks


def _haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(EARTH_RADIUS_M * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def predict_at_point(lat, lon, business_type):
    """Success probability at a point — same model call and column order as the original app."""
    comp_score, demand_score = point_features(lat, lon, business_type)
    input_encoded = le.transform([business_type])[0]
    X_input = pd.DataFrame([[comp_score, demand_score, input_encoded]],
                           columns=['competition_score', 'demand_score', 'business_type_encoded'])
    probability = model.predict_proba(X_input)[0][1]
    return {"competition_score": comp_score, "demand_score": demand_score, "probability": float(probability)}
