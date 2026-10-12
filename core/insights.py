"""Read-only insights for the dashboard.

Nothing here changes how a score is produced. Everything is derived from:
  - the result of core.features (same formulas + unchanged model), and
  - the real dataset (core.backend.df) and the trained model's own attributes.
"""
import numpy as np

from core.backend import df, model
from core.features import COMPETITION_RADIUS_M, DEMAND_RADIUS_M, distances_m, rank_locations

# Same thresholds as the original app (probability > 0.6 strong, > 0.3 moderate).
STRONG_AT, MODERATE_AT = 0.60, 0.30

FEATURE_LABELS = {
    "competition_score": "Competition (same-category shops within 500 m)",
    "demand_score": "Demand (all businesses within 1 km)",
    "business_type_encoded": "Business category",
}


def pretty(biz_type):
    return biz_type.replace("_", " ").title()


def verdict(probability):
    if probability > STRONG_AT:
        return "strong"
    if probability > MODERATE_AT:
        return "moderate"
    return "risk"


def percentile(values, x):
    """Share (0–100) of values that are <= x."""
    values = np.asarray(values)
    return float((values <= x).mean() * 100)


def score_context(result):
    """Where this location's scores sit among every location in Bengaluru, for this category."""
    ranked = rank_locations(result["business_type"])
    comp_pct = percentile(ranked['competition_score'], result["competition_score"])
    demand_pct = percentile(ranked['demand_score'], result["demand_score"])
    prob_pct = percentile(ranked['probability'], result["probability"])
    below = lambda col, x: float((ranked[col].to_numpy() < x).mean() * 100)
    return {
        "competition_below": below('competition_score', result["competition_score"]),  # strictly fewer rivals
        "demand_below": below('demand_score', result["demand_score"]),
        "probability_below": below('probability', result["probability"]),
        "competition_pct": comp_pct,                 # higher = more crowded than most places
        "demand_pct": demand_pct,                    # higher = busier than most places
        "probability_pct": prob_pct,
        "competition_max": int(ranked['competition_score'].max()),
        "demand_max": int(ranked['demand_score'].max()),
        "n_locations": int(len(ranked)),
    }


def competition_line(result, ctx):
    # Higher competition is worse (training label: success needs competition below the median).
    if result["competition_score"] == 0:
        return "No similar shops within 500 m"
    if ctx["competition_pct"] <= 40:
        return "Few similar shops nearby"
    if ctx["competition_pct"] <= 75:
        return "Moderate competition nearby"
    return "Crowded market for this category"


def demand_line(result, ctx):
    if ctx["demand_pct"] >= 66:
        return "High business activity around this spot"
    if ctx["demand_pct"] >= 33:
        return "Moderate business activity around this spot"
    return "Quiet area — few businesses nearby"


def summary_text(result, ctx):
    """Rule-based 1–2 sentence summary built only from the real values."""
    d, c = ctx["demand_pct"], ctx["competition_pct"]
    demand_word = "strong" if d >= 66 else "moderate" if d >= 33 else "low"
    comp_word = "low" if c <= 40 else "moderate" if c <= 75 else "high"
    joiner = "and" if (demand_word == "strong") == (comp_word == "low") else "but"
    first = f"Demand here is {demand_word} {joiner} competition is {comp_word}."
    v = result["verdict"]
    best_alt = max((a["probability"] for a in result["alternatives"]), default=None)
    if v == "strong":
        second = "This is one of the stronger locations for your business in Bengaluru."
    elif v == "moderate":
        second = "This location is a reasonable option, but worth comparing."
    else:
        second = "The model rates this location as risky for your business."
    if best_alt is not None and best_alt - result["probability"] >= 0.05:
        second += (f" The recommendations below score up to "
                   f"{(best_alt - result['probability']) * 100:.1f} points higher.")
    return f"{first} {second}"


def neighbourhood_mix(lat, lon, top=8):
    """Business categories within 1 km (real counts)."""
    near = df[distances_m(lat, lon) <= DEMAND_RADIUS_M]
    counts = near['business_type'].value_counts()
    return [(pretty(t), int(n)) for t, n in counts.head(top).items()]


def nearest_competitors(lat, lon, business_type, k=5):
    """Closest same-category businesses (real names and straight-line distances)."""
    d = distances_m(lat, lon)
    mask = (df['business_type'] == business_type).to_numpy() & (d <= COMPETITION_RADIUS_M)
    sub = df[mask].assign(distance_m=d[mask]).sort_values('distance_m').head(k)
    return [{"name": r.name, "distance_m": float(r.distance_m)} for r in sub.itertuples()]


def competitor_points(lat, lon, business_type):
    d = distances_m(lat, lon)
    mask = (df['business_type'] == business_type).to_numpy() & (d <= COMPETITION_RADIUS_M)
    sub = df[mask]
    return list(zip(sub['latitude'], sub['longitude'], sub['name'], d[mask]))


def nearby_points(lat, lon, radius_m=DEMAND_RADIUS_M):
    d = distances_m(lat, lon)
    sub = df[d <= radius_m]
    return list(zip(sub['latitude'], sub['longitude']))


def opportunity_points(business_type, min_probability=0.5):
    """Every dataset location where this category scores >= min_probability (weight = probability)."""
    ranked = rank_locations(business_type)
    good = ranked[ranked['probability'] >= min_probability]
    return [[round(a, 5), round(b, 5), round(float(p), 3)]
            for a, b, p in zip(good['latitude'], good['longitude'], good['probability'])]


def top_ties(business_type):
    """How many locations share the model's single best score for this category."""
    ranked = rank_locations(business_type)
    return int((ranked['probability'] == ranked['probability'].max()).sum())


def feature_importances():
    """The trained Random Forest's own importances (read-only)."""
    names = list(model.feature_names_in_)
    return sorted(((FEATURE_LABELS.get(n, n), float(v)) for n, v in zip(names, model.feature_importances_)),
                  key=lambda x: x[1], reverse=True)


def city_distribution():
    """Share of locations in each verdict band, from the model's own scores on the dataset."""
    p = df['success_probability'].to_numpy()
    return {"strong": float((p > STRONG_AT).mean() * 100),
            "moderate": float(((p > MODERATE_AT) & (p <= STRONG_AT)).mean() * 100),
            "risk": float((p <= MODERATE_AT).mean() * 100)}
