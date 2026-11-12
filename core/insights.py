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
        second += (f" A site within 1 km scores up to "
                   f"{(best_alt - result['probability']) * 100:.1f} points higher (see recommendations).")
    return f"{first} {second}"


PLURALS = {"bakery": "bakeries", "pharmacy": "pharmacies", "clothes": "clothing stores",
           "electronics": "electronics stores", "fuel": "fuel stations", "hardware": "hardware stores",
           "mobile_phone": "mobile phone shops", "supermarket": "supermarkets"}
SINGULARS = {"clothes": "clothing store", "electronics": "electronics store", "fuel": "fuel station",
             "hardware": "hardware store", "mobile_phone": "mobile phone shop"}


def plural(biz_type):
    """'cafe' -> 'cafes', 'pharmacy' -> 'pharmacies', 'clothes' -> 'clothing stores'."""
    return PLURALS.get(biz_type, pretty(biz_type).lower() + "s")


def with_article(biz_type):
    """'cafe' -> 'a cafe', 'electronics' -> 'an electronics store'."""
    noun = SINGULARS.get(biz_type, pretty(biz_type).lower())
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def analysis_points(result, ctx):
    """4–5 plain-language lines that read the scores like an advisor would.
    Every figure comes from the result, the dataset or the model — nothing is invented."""
    biz, p = result["business_type"], result["point"]
    rivals, many = plural(biz), result["competition_score"]
    prob = result["probability"] * 100
    band = {"strong": "a strong", "moderate": "a moderate", "risk": "a risky"}[result["verdict"]]
    lines = []

    # 1) the headline score in context
    lines.append(("Score",
                  f"The model gives {with_article(biz)} here a {prob:.1f}% chance of success — {band} result, "
                  + (f"higher than {ctx['probability_below']:.0f}% of the {ctx['n_locations']:,} mapped spots in "
                     f"Bengaluru for this category." if ctx['probability_below'] >= 1 else
                     f"below almost every one of the {ctx['n_locations']:,} mapped spots in Bengaluru "
                     f"for this category.")))

    # 2) demand / footfall
    d = ctx["demand_pct"]
    demand_read = ("a busy commercial pocket with steady footfall" if d >= 66 else
                   "a moderately active area — footfall exists but isn't guaranteed" if d >= 33 else
                   "a quiet area, so customers will mostly need a reason to come to you")
    if result["demand_score"] == 0:
        lines.append(("Demand", "No mapped businesses operate within 1 km, so there is no existing footfall to "
                                "borrow — customers would have to come specifically for you."))
    else:
        lines.append(("Demand",
                      f"{result['demand_score']:,} businesses operate within 1 km, busier than "
                      f"{ctx['demand_below']:.0f}% of locations: {demand_read}."))

    # 3) competition, with the nearest real rival
    near = nearest_competitors(p["lat"], p["lon"], biz, k=1)
    if many == 0:
        comp = (f"No other {rivals} are within 500 m — you would be the only option nearby, "
                f"though it's worth checking why no one has opened here yet.")
    else:
        c = ctx["competition_pct"]
        phrase, share = (("light competition", "lightly") if c <= 40 else
                         ("moderate competition", "noticeably") if c <= 75 else
                         ("a crowded market", "heavily"))
        noun = SINGULARS.get(biz, pretty(biz).lower()) if many == 1 else rivals
        verb = "operates" if many == 1 else "operate"
        closest = f" The closest, {near[0]['name']}, is {near[0]['distance_m']:,.0f} m away." if near else ""
        comp = (f"{many:,} {noun} already {verb} within 500 m — {phrase} by city standards, "
                f"so you'd share customers {share}.{closest}")
    lines.append(("Competition", comp))

    # 4) what the area is made of
    counts = df[distances_m(p["lat"], p["lon"]) <= DEMAND_RADIUS_M]['business_type'].value_counts().head(3)
    if len(counts):
        parts = ", ".join(f"{plural(t)} ({int(n)})" for t, n in counts.items())
        lines.append(("Neighbourhood", f"The surrounding 1 km is led by {parts} — the kind of crowd these "
                                        f"businesses draw is the crowd that will walk past your door."))

    # 5) what to do next
    alts = result["alternatives"]
    best = max(alts, key=lambda a: a["probability"], default=None)
    gain = (best["probability"] - result["probability"]) * 100 if best else 0
    if best and gain >= 5:
        where = f"{best['distance_m']:,.0f} m away" if best.get("distance_m") is not None else "nearby"
        action = (f"Before committing, compare the site near {best['name']} ({where}): it scores "
                  f"{best['probability'] * 100:.1f}%, {gain:.1f} points higher, within the same 1 km area.")
    elif result["verdict"] == "strong":
        action = ("This spot already leads its area — the next step is checking rent, visibility and "
                  "peak-hour footfall on site.")
    elif result["verdict"] == "moderate":
        action = ("Workable but not a standout — a clear point of difference (price, niche or hours) and a "
                  "site visit at peak time should decide it.")
    else:
        action = ("High risk as it stands — only go ahead with a strong differentiator, or look beyond this "
                  "1 km area for a better-scoring spot.")
    lines.append(("Next step", action))
    return lines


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
