"""
Week 7, Task B — the static spine: four charts, four different questions.

  partB_1.png  TREND        monthly punctuality by mode (ratio of summed counts)
  partB_2.png  COMPOSITION  fare journey shares by mode, Apr 2025 vs Aug 2026
  partB_3.png  COMPARISON   map: boardings per 1,000 residents by district
  partB_4.png  RELATIONSHIP route punctuality vs crowding, by mode

Reads only clean/ files from partA_process.py. Boardings and journeys are
never on one axis and never added: B1/B3/B4 count boardings-world quantities
(daily returns, register, routes), B2 counts journeys (fare table).
Run: python3 partA_process.py && python3 partB_charts.py
Student: Muhammad Junaid, 109, BSAI 7B.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geolib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "clean")
vizlib.style_defaults()

MODE_COLOURS = {"Metro": "#0072B2", "BRT": "#D55E00",
                "Bus": "#009E73", "Ferry": "#CC79A7"}
MODE_MARKERS = {"Metro": "o", "BRT": "s", "Bus": "^", "Ferry": "D"}
for _a, _b in zip(MODE_COLOURS.values(),
                  vizlib.simulate_cvd(list(MODE_COLOURS.values()), "deutan")):
    print(f"cvd_report: {_a} -> {_b}")
_worst = vizlib.worst_pair(list(MODE_COLOURS.values()), kind="deutan")
print(f"worst simulated pair: {_worst} (Delta-E {_worst[4]:.2f} >= 6, with "
      f"direct labels/marker shapes as the second channel)")
assert _worst[4] >= 6

day = pd.read_csv(os.path.join(CLEAN, "ridership_daily_clean.csv"),
                  parse_dates=["date"])
fare = pd.read_csv(os.path.join(CLEAN, "fare_revenue_clean.csv"))
dist = pd.read_csv(os.path.join(CLEAN, "district_transit_clean.csv"))
routes = pd.read_csv(os.path.join(CLEAN, "routes_clean.csv"))

# ---------------------------------------------------------------- B1 trend
# Monthly punctuality = sum(trips_on_time) / sum(trips_operated) per mode-month
# over complete months. Rows whose trips_on_time was set missing in Task A
# (7 impossible returns) are excluded from BOTH sums.
d1 = day[day["trips_on_time"].notna() & (day["date"] >= "2025-04-01")
         & (day["date"] <= "2026-08-01")].copy()
d1["month"] = d1["date"].dt.to_period("M").dt.to_timestamp()
monthly_rate = (d1.groupby(["month", "mode"])[["trips_on_time", "trips_operated"]]
                  .sum().assign(rate=lambda x: x["trips_on_time"] / x["trips_operated"] * 100)
                  .reset_index())
fig, ax = plt.subplots(figsize=(10.5, 5.2))
for mode in ["Metro", "BRT", "Bus", "Ferry"]:
    g = monthly_rate[monthly_rate["mode"] == mode].sort_values("month")
    ax.plot(g["month"], g["rate"], color=MODE_COLOURS[mode],
            marker=MODE_MARKERS[mode], ms=4.5, lw=2.0, label=mode)
ax.set_title("No mode's punctuality is improving: every mode ends Aug 2026 at or "
             "below where\nit began Apr 2025, while Metro carries a rising share "
             "of departures",
             loc="left", fontsize=12, fontweight="bold")
ax.set_xlabel("month (complete months Apr 2025 - Aug 2026 only)")
ax.set_ylabel("on-time departures (%)\n= summed trips_on_time / summed trips_operated")
ax.set_ylim(65, 100)
ax.legend(title="mode", frameon=False, fontsize=9, ncol=4,
          loc="upper left", bbox_to_anchor=(0, -0.15))
fig.text(0.07, 0.07,
         "Decision supported: service-improvement funding follows the modes, not the "
         "network headline.\n"
         "Rate = ratio of summed counts per month (never a mean of daily %). "
         "7 impossible returns excluded from punctuality only. Feb 2026 Metro: "
         "14 unfiled days — the month is its 14 filed days. Sep 2026 excluded "
         "(partial: Bus/Ferry stopped filing 21 Sep). Unit: departures.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.26, top=0.86)
out1 = vizlib.save_fig(fig, os.path.join(HERE, "partB_1.png"),
                       note="Source: ridership_daily.csv via partA_process.py "
                            "(clean/ridership_daily_clean.csv). Synthetic CDB601220 Week 7 data.")
plt.close(fig)
print(f"B1 trend: wrote {os.path.basename(out1)} ({len(monthly_rate)} mode-months)")

# ---------------------------------------------------------- B2 composition
months2 = ["2025-04", "2026-08"]
share = (fare[fare["month"].isin(months2)].groupby(["month", "mode"])["trips"].sum()
         .unstack(fill_value=0))
share_pct = share.div(share.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(8.8, 5.2))
x = np.arange(len(months2))
bottom = np.zeros(len(months2))
for mode in ["Metro", "BRT", "Bus", "Ferry"]:
    vals = share_pct[mode].values
    ax.bar(x, vals, bottom=bottom, color=MODE_COLOURS[mode], edgecolor="white",
           width=0.52, label=mode)
    for xi, (v, b) in enumerate(zip(vals, bottom)):
        ax.text(xi, b + v / 2, f"{mode}\n{v:.1f}%", ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")
    bottom += vals
ax.set_xticks(x, ["Apr 2025", "Aug 2026"])
ax.set_ylim(0, 100)
ax.set_ylabel("share of journeys that month (%)\n(parts only: Daily + Monthly + Single)")
ax.set_title("Metro took half of all journeys by Aug 2026 (27.8% -> 49.4%) as Bus\n"
             "fell from 43.3% to 23.5% — journeys +12.1% overall, revenue +26.9%",
             loc="left", fontsize=12, fontweight="bold")
ax.legend(title="mode (journeys, fare table)", frameon=False, fontsize=9,
          loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.text(0.08, 0.07,
         "Decision supported: the finance director quotes the JOURNEY share drawn here; "
         "the revenue share (Metro 58.8% in Aug 2026) is a different picture because a\n"
         "Metro journey earns 49.2 PKR against a Bus journey's 26.1 PKR. "
         "Unit: journeys (trips), never boardings. Complete months only; "
         "'All tickets' summary rows excluded (parts sum to the total exactly).",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.24, top=0.84, right=0.76)
out2 = vizlib.save_fig(fig, os.path.join(HERE, "partB_2.png"),
                       note="Source: fare_revenue.csv via partA_process.py "
                            "(clean/fare_revenue_clean.csv). Synthetic CDB601220 Week 7 data.")
plt.close(fig)
print(f"B2 composition: wrote {os.path.basename(out2)}; shares Aug26 "
      f"{share_pct.loc['2026-08'].round(1).to_dict()}")

# ---------------------------------------------------------------- B3 map
feats = geolib.read_geojson(os.path.join(DATA := os.path.join(HERE, "data"),
                                         "regions.geojson"))
rates = dict(zip(dist["code"], dist["boardings_per_1000_residents"]))
pooled = dist["boardings_annual"].sum() / dist["population"].sum() * 1000
top_rate = dist.nlargest(3, "boardings_per_1000_residents")["code"].tolist()
fig, ax = plt.subplots(figsize=(7.6, 6.6))
edges = geolib.choropleth(
    ax, feats, rates, scheme="natural", k=5, cmap="Blues", projection="equal_area",
    legend_title="boardings per 1,000 residents\n(12 months to 2026-08-31)",
    fmt="{:,.0f}", legend_loc="upper left", legend_anchor=(1.01, 1.0))
# label the top-3 districts on the map itself
_lat_ts = float(np.mean([lat for f in feats for _lon, lat in f["ring"]]))
_feat_by_code = {f["code"]: f for f in feats}
for _code in top_rate:
    _lon, _lat = geolib.representative_point(_feat_by_code[_code]["ring"])
    _x, _y = geolib.equal_area_xy([_lon], [_lat], lat_ts=_lat_ts)
    ax.text(float(_x[0]), float(_y[0]), _code, ha="center", va="center",
            fontsize=10, fontweight="bold", color="#10243E",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.2))
_leg = ax.get_legend()
if _leg is not None:
    _leg.set_frame_on(False)
ax.set_title("Boardings concentrate far beyond population: D12, D21 and D09 top\n"
             f"the rate (pooled {pooled:,.0f} per 1,000 residents)",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.08, 0.045,
         "Decision supported: shortlist corridors by boardings per 1,000 residents, "
         "not by raw boardings (raw-count top 3: D17, D09, D13 — see partE_note.md).\n"
         "Register after Task A repairs (D00 row excluded; three boardings totals "
         "x1,000). Equal-area projection, 5 Jenks classes, breaks in legend.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.16, top=0.86, left=0.06, right=0.68)
out3 = vizlib.save_fig(fig, os.path.join(HERE, "partB_3.png"),
                       note="Source: district_transit.csv via partA_process.py "
                            "(clean/district_transit_clean.csv); boundaries "
                            "data/regions.geojson. Synthetic CDB601220 Week 7 data.")
plt.close(fig)
print(f"B3 map: wrote {os.path.basename(out3)}; Jenks edges "
      f"{[round(float(e)) for e in edges]}; top rate {top_rate}")

# ---------------------------------------------------------- B4 relationship
r_df = routes.dropna(subset=["punctuality_pct"]).copy()
r_corr = r_df["punctuality_pct"].corr(r_df["crowding_index"])
fig, ax = plt.subplots(figsize=(10.0, 5.2))
for mode in ["Metro", "BRT", "Bus", "Ferry"]:
    g = r_df[r_df["mode"] == mode]
    ax.scatter(g["punctuality_pct"], g["crowding_index"], s=110,
               color=MODE_COLOURS[mode], marker=MODE_MARKERS[mode],
               edgecolor="white", lw=0.8, label=mode, zorder=3)
worst_p = r_df.loc[r_df["punctuality_pct"].idxmin()]
ax.annotate(f"{worst_p['route_id']} least punctual\n({worst_p['punctuality_pct']:.1f}%)",
            xy=(worst_p["punctuality_pct"], worst_p["crowding_index"]),
            xytext=(18, 16), textcoords="offset points", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5),
            arrowprops=dict(arrowstyle="->", color=vizlib.PALETTE["ink_soft"]))
ax.axhline(1.0, color=vizlib.PALETTE["ink_soft"], ls="--", lw=1.2)
ax.text(58.5, 1.02, "at capacity (crowding index = 1.0)", ha="left", va="bottom",
        fontsize=9, color=vizlib.PALETTE["ink_soft"],
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))
ax.set_title(f"The modes occupy different ground (overall r = {r_corr:+.2f}, n = 33): "
             f"Metro/BRT run\ncrowded and on time; Bus runs late with room to spare — "
             f"the overall slope is mode difference, not a route effect",
             loc="left", fontsize=12, fontweight="bold")
ax.set_xlabel("route punctuality (%) — AVL share of departures on time (999 codes removed)")
ax.set_ylabel("crowding index (peak passengers / capacity)\n1.0 = exactly at capacity")
ax.legend(title="mode (colour + marker, redundant)", frameon=False, fontsize=9)
ax.set_xlim(left=58)
fig.text(0.07, 0.065,
         "Decision supported: punctuality and crowding need separate programmes — "
         "adding capacity to Bus routes does not address lateness. Overall r is positive "
         "because on-time modes are also the crowded ones; within Bus (n=21) r = +0.10, "
         "i.e. essentially none.\n"
         "n = 33 of 36 routes (R003, R025, R033 punctuality is the 999 code, read as "
         "missing). Route boardings are never attributed to districts here: a route "
         "serving several districts is counted once, on its route (overlap factor 3.096x).",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.22, top=0.86)
out4 = vizlib.save_fig(fig, os.path.join(HERE, "partB_4.png"),
                       note="Source: routes.csv via partA_process.py "
                            "(clean/routes_clean.csv). Synthetic CDB601220 Week 7 data.")
plt.close(fig)
print(f"B4 relationship: wrote {os.path.basename(out4)}; n={len(r_df)}, r={r_corr:+.3f}")
print("Task B done: trend, composition, comparison (map), relationship — 4 kinds, "
      "4 files, 300 dpi with source notes.")
