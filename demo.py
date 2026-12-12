"""Interactive demo: a small stay-search screen. Use in Jupyter: `from demo import app; app()`."""
import html

import ipywidgets as W
import pandas as pd
from IPython.display import HTML, display

from recommender import AMENITIES, LABELS, explain_empty, load, price_sorted, reason, recommend

K = 5


def _card(r, profile):
    rating = "not rated" if pd.isna(r.review_scores_rating) else f"★ {r.review_scores_rating:.2f}"
    return (f"<div style='border:1px solid #ddd;border-radius:6px;padding:8px 10px;margin:6px 0'>"
            f"<a href='{html.escape(r.listing_url)}' target='_blank'><b>{html.escape(str(r['name']))}</b></a>"
            f"<div style='color:#666'>{html.escape(r.neighbourhood)} · {html.escape(r.room_type)} · {rating}</div>"
            f"<div>{html.escape(reason(r, profile))}</div></div>")


def _column(title, colour, rows, profile):
    cards = "".join(_card(r, profile) for _, r in rows.iterrows())
    return (f"<div style='flex:1;min-width:320px'><h4 style='color:{colour};margin:4px 0'>{title}</h4>{cards}</div>")


def app(df=None):
    if df is None:
        _, df = load()
    amen_w = {k: W.Dropdown(options=[("-", 0), ("nice", 1), ("important", 2), ("essential", 3)], value=0,
                            description=LABELS[k], style={"description_width": "110px"}, layout=W.Layout(width="230px"))
              for k in AMENITIES}
    areas = W.SelectMultiple(options=sorted(df.neighbourhood.unique()), rows=6, description="Areas")
    area_w = W.Dropdown(options=[("nice", 1), ("important", 2), ("essential", 3)], value=2, description="Area weight")
    budget = W.IntSlider(150, 30, 800, 10, description="Budget $")
    guests = W.IntSlider(2, 1, 10, description="Guests")
    nights = W.IntSlider(3, 1, 60, description="Nights")
    room = W.Dropdown(options=[("Any", None), ("Entire home/apt", "Entire home/apt"), ("Private room", "Private room")],
                      description="Room type")
    compare = W.Checkbox(False, description="Compare with price sorting")
    out = W.Output()

    def run(_=None):
        prefs = {k: w.value for k, w in amen_w.items() if w.value} | {"nbhd:" + a: area_w.value for a in areas.value}
        p = {"budget": budget.value, "guests": guests.value, "nights": nights.value, "room_type": room.value, "prefs": prefs}
        out.clear_output()
        with out:
            rec = recommend(df, p, K)
            if rec.empty:
                display(HTML(f"<p><b>{html.escape(explain_empty(df, p))}</b></p>"))
                return
            note = f"<p>Only {len(rec)} listing(s) meet your requirements.</p>" if len(rec) < K else ""
            cols = _column("Recommended for you", "#f47230", rec, p)
            if compare.value:
                cols += _column("5 cheapest (price sort)", "#257de0", price_sorted(df, p, K), p)
            display(HTML(f"{note}<div style='display:flex;gap:16px;flex-wrap:wrap'>{cols}</div>"
                         "<p style='color:#666'>Snapshot from September 2026: verify price and availability before booking.</p>"))

    for w in [*amen_w.values(), areas, area_w, budget, guests, nights, room, compare]:
        w.observe(run, "value")
    display(W.VBox([
        W.HTML("<h3 style='margin:0'>Toronto stay finder</h3>"
               "<p style='color:#666;margin:2px 0'>Hard requirements on the left; rate only what matters to you.</p>"),
        W.HBox([W.VBox([budget, guests, nights, room, compare]), W.VBox([areas, area_w])]),
        W.GridBox(list(amen_w.values()), layout=W.Layout(grid_template_columns="repeat(3, 240px)")),
        out]))
    run()
