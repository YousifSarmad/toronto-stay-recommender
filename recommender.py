"""Toronto stay recommender: hard filters, then weighted preference matching.

A profile is a dict:
    budget        max nightly price (CAD)
    guests        number of guests
    nights        length of stay
    room_type     required room type, or None for any
    prefs         {feature: weight}, weight 1 = nice to have, 2 = important, 3 = essential.
                  Features are amenity keys from AMENITIES, or "nbhd:<neighbourhood name>".
"""
import json
import re

import pandas as pd

# Traveller-facing amenities -> regex over Inside Airbnb's free-text amenity names.
# Variants are merged, e.g. "Washer" and "Free washer – In unit" both count as washer.
# Paid variants count for washer and crib (the item is there); parking must be free.
AMENITIES = {
    "kitchen": r"^kitchen(?:ette)?\b",  # not brand names like "KitchenAid ..."
    "air_conditioning": r"air conditioning",
    "washer": r"(?<!dish)washer",
    "free_parking": r"free.*parking",
    "workspace": r"workspace",
    "self_check_in": r"self check-in",
    "pets_allowed": r"pets allowed",
    "private_entrance": r"private entrance",
    "patio_balcony": r"patio or balcony",
    "dishwasher": r"dishwasher",
    "gym": r"\bgym\b|exercise equipment",
    "pool": r"\bpool\b(?!\s*(?:table|view))",  # not "pool table" / "pool view"
    "hot_tub": r"hot tub",
    "elevator": r"elevator",
    "crib": r"\bcrib\b",
}
LABELS = {k: k.replace("_", " ") for k in AMENITIES} | {"self_check_in": "self check-in", "patio_balcony": "patio/balcony"}


def load(path="data/listings.csv.gz"):
    """Load the snapshot, parse price and amenities. Listings with no price are dropped:
    we never guess a price."""
    raw = pd.read_csv(path)
    df = raw[["id", "name", "listing_url", "neighbourhood_cleansed", "room_type",
              "accommodates", "minimum_nights", "maximum_nights",
              "review_scores_rating", "number_of_reviews", "amenities", "price"]].copy()
    df = df.rename(columns={"neighbourhood_cleansed": "neighbourhood"})
    df["price"] = pd.to_numeric(df["price"].str.replace(r"[$,]", "", regex=True), errors="coerce")
    names = df.pop("amenities").map(lambda s: [a.lower() for a in json.loads(s)])
    for key, pattern in AMENITIES.items():
        rx = re.compile(pattern)
        df[key] = names.map(lambda lst: any(rx.search(a) for a in lst))
    required = ["price", "accommodates", "minimum_nights", "maximum_nights", "room_type", "neighbourhood"]
    return raw, df.dropna(subset=required).reset_index(drop=True)


def eligible(df, profile):
    """Hard constraints: never relaxed silently."""
    m = (df.price <= profile["budget"]) \
        & (df.accommodates >= profile["guests"]) \
        & (df.minimum_nights <= profile["nights"]) \
        & (df.maximum_nights >= profile["nights"])
    if profile.get("room_type"):
        m &= df.room_type == profile["room_type"]
    return df[m]


def match_score(df, prefs):
    """Weighted share of the traveller's preferences a listing meets: sum(w * has) / sum(w).
    0 = none met, 1 = all met. A ranking score, not a probability.
    Neighbourhood choices are alternatives with one shared weight (as in the demo): a listing in
    ANY chosen area meets the location preference once. If areas carry different weights, the
    highest is used."""
    amen = {f: w for f, w in prefs.items() if not f.startswith("nbhd:")}
    areas = {f[5:]: w for f, w in prefs.items() if f.startswith("nbhd:")}
    total = sum(amen.values()) + (max(areas.values()) if areas else 0)
    if total == 0:
        return pd.Series(0.0, index=df.index)
    got = sum(df[f].astype(float) * w for f, w in amen.items())
    if areas:
        got = got + df.neighbourhood.isin(areas).astype(float) * max(areas.values())
    return got / total


def meets_essentials(df, prefs):
    """True where every essential (weight 3) preference is met."""
    ok = pd.Series(True, index=df.index)
    areas = [f[5:] for f, w in prefs.items() if f.startswith("nbhd:") and w == 3]
    for f, w in prefs.items():
        if w == 3 and not f.startswith("nbhd:"):
            ok &= df[f]
    if areas:
        ok &= df.neighbourhood.isin(areas)
    return ok


def is_suitable(df, prefs):
    """Evaluation checklist: meets every essential (weight 3) preference and at least half
    of the total preference weight. With no preferences, any eligible listing is suitable."""
    if not prefs:
        return pd.Series(True, index=df.index)
    return meets_essentials(df, prefs) & (match_score(df, prefs) >= 0.5)


def price_sorted(df, profile, k=5):
    """Baseline: the k cheapest eligible listings."""
    return eligible(df, profile).sort_values(["price", "id"]).head(k)


def recommend(df, profile, k=5):
    """Top k eligible listings: those meeting every essential preference first, then by match
    score, then cheapest. With no preferences this equals the price-sorted baseline."""
    prefs = profile.get("prefs", {})
    pool = eligible(df, profile).copy()
    pool["essentials"] = meets_essentials(pool, prefs)
    pool["match"] = match_score(pool, prefs)
    return pool.sort_values(["essentials", "match", "price", "id"],
                            ascending=[False, False, True, True]).head(k)


def reason(row, profile):
    """Short factual explanation for one recommended listing."""
    prefs = profile.get("prefs", {})
    met = [LABELS.get(f, f[5:]) for f in prefs if f.startswith("nbhd:") and row.neighbourhood == f[5:]]
    met += [LABELS[f] for f in prefs if not f.startswith("nbhd:") and row[f]]
    missing = [LABELS[f] for f in prefs if not f.startswith("nbhd:") and not row[f]]
    if any(f.startswith("nbhd:") for f in prefs) and not any(row.neighbourhood == f[5:] for f in prefs):
        missing.append("preferred area")
    text = f"${row.price:,.0f}/night (budget ${profile['budget']:,.0f})"
    if met:
        text += "; has " + ", ".join(met)
    if missing:
        text += "; missing " + ", ".join(missing)
    return text


def explain_empty(df, profile):
    """When nothing fits, say which constraint removed the most options instead of relaxing it."""
    checks = {
        f"budget ${profile['budget']:,.0f}": df.price <= profile["budget"],
        f"{profile['guests']} guests": df.accommodates >= profile["guests"],
        f"{profile['nights']}-night stay": (df.minimum_nights <= profile["nights"]) & (df.maximum_nights >= profile["nights"]),
    }
    if profile.get("room_type"):
        checks[profile["room_type"]] = df.room_type == profile["room_type"]
    counts = {k: int(v.sum()) for k, v in checks.items()}
    tightest = min(counts, key=counts.get)
    return (f"No listing meets all requirements. The tightest one is {tightest} "
            f"({counts[tightest]:,} of {len(df):,} priced listings pass it alone). "
            "Change an input to see more options.")


if __name__ == "__main__":
    raw, df = load()
    p = {"budget": 200, "guests": 2, "nights": 3, "room_type": None,
         "prefs": {"kitchen": 3, "washer": 2, "nbhd:Annex": 2, "workspace": 1}}
    recs, base = recommend(df, p), price_sorted(df, p)
    # Hard constraints are never violated.
    for out in (recs, base):
        assert (out.price <= 200).all() and (out.accommodates >= 2).all()
        assert ((out.minimum_nights <= 3) & (out.maximum_nights >= 3)).all()
    # Essentials outrank non-essentials: two "important" (2+2) must not beat one "essential" (3).
    e = {"pool": 3, "workspace": 2, "self_check_in": 2}
    pe = p | {"budget": 300, "prefs": e}
    has_any = eligible(df, pe).pool.any()
    assert not has_any or recommend(df, pe).pool.iloc[0]
    assert recs.kitchen.all()
    # Pool tables are not pools.
    assert not re.search(AMENITIES["pool"], "pool table") and re.search(AMENITIES["pool"], "shared outdoor pool")
    # No preferences -> identical to price sorting.
    q = p | {"prefs": {}}
    assert list(recommend(df, q).id) == list(price_sorted(df, q).id)
    # Score bounds and the any-area rule (areas share one weight).
    s = match_score(df, {"nbhd:Annex": 2, "nbhd:Niagara": 2, "kitchen": 2})
    assert s.between(0, 1).all() and s[(df.neighbourhood == "Annex") & df.kitchen].eq(1).all()
    # Impossible request -> explanation, not silent relaxation.
    assert recommend(df, p | {"budget": 1}).empty and "budget" in explain_empty(df, p | {"budget": 1})
    for _, r in recs.iterrows():
        print(reason(r, p))
    print("self-check passed:", len(raw), "rows,", len(df), "priced")
