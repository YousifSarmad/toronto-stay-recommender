"""Offline comparison of the recommender against price sorting on synthetic traveller profiles.

No real users are involved: profiles are sampled to cover a realistic spread of budgets, group
sizes, stay lengths and preference sets. Suitability uses the same checklist as the planned
user test (recommender.is_suitable), so the recommender is favoured by construction on that
measure; the useful outputs are HOW MUCH it helps, at WHAT price, and for WHOM.
"""
import numpy as np
import pandas as pd

from recommender import AMENITIES, eligible, is_suitable, price_sorted, recommend

K = 5


def sample_profiles(df, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    nbhd_share = df.neighbourhood.value_counts(normalize=True)
    amen = list(AMENITIES)
    out = []
    for _ in range(n):
        n_prefs = int(rng.choice([0, 1, 2, 3, 4]))
        prefs = {}
        if n_prefs and rng.random() < 0.4:  # some travellers care about location
            w = int(rng.integers(1, 4))  # one weight for the set of preferred areas, as in the demo
            for a in rng.choice(nbhd_share.index, size=rng.integers(1, 4), replace=False, p=nbhd_share.values):
                prefs["nbhd:" + a] = w
            n_prefs -= 1
        for a in rng.choice(amen, size=n_prefs, replace=False):
            prefs[str(a)] = int(rng.integers(1, 4))
        out.append({
            "budget": int(rng.choice([75, 100, 150, 200, 300, 500])),
            "guests": int(rng.choice([1, 2, 3, 4, 6], p=[.25, .4, .1, .2, .05])),
            "nights": int(rng.choice([2, 3, 5, 7, 30], p=[.2, .3, .15, .2, .15])),
            "room_type": rng.choice([None, "Entire home/apt", "Private room"], p=[.7, .25, .05]),
            "prefs": prefs,
        })
    return out


def evaluate(df, profiles):
    rows = []
    for i, p in enumerate(profiles):
        pool = eligible(df, p)
        rec, base = recommend(df, p, K), price_sorted(df, p, K)
        prefs = p["prefs"]
        # Search effort: how far down the full price-sorted list a traveller must scroll
        # to see K suitable options (NaN if the pool has fewer than K).
        ranked = pool.sort_values(["price", "id"])
        hits = np.flatnonzero(is_suitable(ranked, prefs).to_numpy())
        rows.append({
            "profile": i,
            "budget": p["budget"], "guests": p["guests"], "nights": p["nights"],
            "room_type": p["room_type"] or "Any",
            "n_prefs": sum(1 for f in prefs if not f.startswith("nbhd:")) + any(f.startswith("nbhd:") for f in prefs),
            "location_pref": any(f.startswith("nbhd:") for f in prefs),
            "pool": len(pool),
            "suitable_share": is_suitable(pool, prefs).mean() if len(pool) else np.nan,
            "n_results": len(rec),
            "suitable_pers": int(is_suitable(rec, prefs).sum()),
            "suitable_price": int(is_suitable(base, prefs).sum()),
            "overlap": len(set(rec.id) & set(base.id)),
            "median_price_pers": rec.price.median(),
            "median_price_base": base.price.median(),
            "scan_to_k_suitable": hits[K - 1] + 1 if len(hits) >= K else np.nan,
            "violations": int(((rec.price > p["budget"]) | (rec.accommodates < p["guests"])
                               | (rec.minimum_nights > p["nights"]) | (rec.maximum_nights < p["nights"])
                               | ((rec.room_type != p["room_type"]) if p["room_type"] else False)).sum()),
        })
    r = pd.DataFrame(rows)
    r["gain"] = r.suitable_pers - r.suitable_price
    r["premium"] = r.median_price_pers - r.median_price_base
    r["premium_pct"] = r.premium / r.median_price_base
    r["pref_group"] = pd.cut(r.n_prefs, [-1, 0, 1, 2, 9], labels=["0 (price only)", "1", "2", "3-4"])
    r["share_bin"] = pd.cut(r.suitable_share, [0, .1, .25, .5, .75, 1.0001],
                            labels=["<10%", "10-25%", "25-50%", "50-75%", "75%+"], right=False)
    r["stay"] = np.where(r.nights >= 28, "28+ nights", "under 28 nights")
    return r


if __name__ == "__main__":
    from recommender import load
    _, df = load()
    r = evaluate(df, sample_profiles(df))
    assert r.violations.sum() == 0
    assert (r.loc[r.n_prefs == 0, "overlap"] == r.loc[r.n_prefs == 0, "n_results"]).all()
    ok = r[r.n_results > 0]
    print(len(r), "profiles;", (r.n_results == 0).mean().round(3), "empty;", (r.n_results < K).mean().round(3), "<5")
    print(ok.groupby("pref_group", observed=True)[["suitable_pers", "suitable_price", "gain", "overlap", "premium", "premium_pct", "scan_to_k_suitable"]].median())
    print(ok.groupby("pref_group", observed=True)[["suitable_pers", "suitable_price", "gain", "overlap"]].mean().round(2))
    print(ok.groupby(["location_pref"])[["gain", "overlap", "scan_to_k_suitable"]].mean().round(2))
    print(ok.groupby("share_bin", observed=True)[["suitable_pers", "suitable_price", "gain", "overlap", "premium_pct"]].mean().round(2).assign(n=ok.share_bin.value_counts()))
    print(ok.groupby("stay")[["pool", "gain"]].median())
