"""
Week 7, Task D — the one screen.

One figure (partD_screen.png, 300 dpi) for three readers: the Secretary
(top-left, 30 seconds), the finance director (will screenshot one mode), and
a journalist with the link. Reading order, defended in partE_note.md:
the KPI tiles state the published headline (and cross-reference panel 1);
then (1) the reversal bars, (2) the corridor map by boardings per 1,000
residents, (3) the fare panel — ridership or fare/mix?

Channel plan (checked below with dashlib.channel_conflicts and
vizlib.cvd_report on the palette actually used): hue = mode, and only mode,
in every panel where hue appears; lightness = the map's rate, and only
there; position = x/y in all panels (reported, never flagged). KPI tiles
carry sign and arrow, never colour alone.

Run: python3 partA_process.py && python3 partD_screen.py
Student: Muhammad Junaid, 109, BSAI 7B.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dashlib
import geolib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "clean")
vizlib.style_defaults()

MODE_COLOURS = {"Metro": "#0072B2", "BRT": "#D55E00",
                "Bus": "#009E73", "Ferry": "#CC79A7"}
for _a, _b in zip(MODE_COLOURS.values(),
                  vizlib.simulate_cvd(list(MODE_COLOURS.values()), "deutan")):
    print(f"cvd_report: {_a} -> {_b}")
_worst = vizlib.worst_pair(list(MODE_COLOURS.values()), kind="deutan")
print(f"worst simulated pair: {_worst} (Delta-E {_worst[4]:.2f} >= 6; mode "
      f"names label every bar/panel as the redundant channel)")

SCREEN_PLAN = [
    {"panel": "1 KPI tiles"},  # text, arrow and sign — no colour channel
    {"panel": "1 reversal bars", "x": "mode or network", "y": "change (pts)",
     "hue": "mode"},
    {"panel": "2 map", "lightness": "boardings_per_1000_residents"},
]
conf = dashlib.channel_conflicts(SCREEN_PLAN)
print(f"channel_conflicts(screen): conflicts={conf['conflicts']} ok={conf['ok']}")
assert conf["ok"] and _worst[4] >= 6

day = pd.read_csv(os.path.join(CLEAN, "ridership_daily_clean.csv"),
                  parse_dates=["date"])
fare = pd.read_csv(os.path.join(CLEAN, "fare_revenue_clean.csv"))
dist = pd.read_csv(os.path.join(CLEAN, "district_transit_clean.csv"))

# --- reversal numbers (complete quarters) ---
q1 = day[(day["date"] >= "2025-04-01") & (day["date"] <= "2025-06-30")
         & day["trips_on_time"].notna()]
q2 = day[(day["date"] >= "2026-04-01") & (day["date"] <= "2026-06-30")
         & day["trips_on_time"].notna()]
dec = dashlib.rate_decomposition(q1, q2, group="mode", num="trips_on_time",
                                 den="trips_operated", per=100.0)
assert dec["reversal"]
share1 = q1.groupby("mode")["trips_operated"].sum()
share1 = share1 / share1.sum() * 100
share2 = q2.groupby("mode")["trips_operated"].sum()
share2 = share2 / share2.sum() * 100
print(f"network {dec['rate_before']:.2f}% -> {dec['rate_after']:.2f}% "
      f"({dec['change']:+.2f} pts); within {dec['within']:+.2f}, "
      f"mix {dec['mix']:+.2f}")
print("Metro departures share:", round(share1["Metro"], 1),
      "->", round(share2["Metro"], 1))

# --- fare numbers (complete months) ---
def fsum(month, mode=None, col="trips"):
    d = fare[fare["month"] == month]
    if mode:
        d = d[d["mode"] == mode]
    return int(d[col].sum())

j_growth = (fsum("2026-08") / fsum("2025-04") - 1) * 100
r_growth = (fsum("2026-08", col="revenue_pkr")
            / fsum("2025-04", col="revenue_pkr") - 1) * 100
fare_apr = fsum("2025-04", col="revenue_pkr") / fsum("2025-04")
fare_aug = fsum("2026-08", col="revenue_pkr") / fsum("2026-08")
mode_growth = {m: (fsum("2026-08", m) / fsum("2025-04", m) - 1) * 100
               for m in ["Metro", "BRT", "Bus", "Ferry"]}
metro_pkr = fsum("2026-08", "Metro", "revenue_pkr") / fsum("2026-08", "Metro")
bus_pkr = fsum("2026-08", "Bus", "revenue_pkr") / fsum("2026-08", "Bus")
print(f"journeys {j_growth:+.1f}%, revenue {r_growth:+.1f}%; mean fare "
      f"{fare_apr:.1f} -> {fare_aug:.1f} PKR; Metro {metro_pkr:.1f} vs "
      f"Bus {bus_pkr:.1f} PKR/journey (Aug 2026)")

# ===================================================================== figure
fig = plt.figure(figsize=(15, 9.5))
axd = dashlib.dashboard_grid(
    fig,
    [["kpi1", "kpi2", "kpi3"], ["reversal", "reversal", "map"],
     ["fare", "fare", "map"]],
    headline=("Punctuality did not improve — the network rose "
              f"+{dec['change']:.2f} pts because Metro ran a bigger share, "
              "while every mode got worse"),
    standfirst=("Complete quarters 2025 Q2 → 2026 Q2 for punctuality (rate = summed "
                "trips_on_time ÷ summed trips_operated) · map: boardings per 1,000 "
                "residents · fare panel: journeys and PKR revenue, Apr 2025 → Aug 2026"),
    height_ratios=[1.0, 2.1, 2.1], top=0.90, hspace=0.85)

# (1) KPI tiles -------------------------------------------------------------
dashlib.kpi_tile(axd["kpi1"], "Network on-time, 2026 Q2",
                 dec["rate_after"], delta=dec["change"],
                 note="vs 2025 Q2 — panel 1 says whether it is real",
                 good="neutral", fmt="{:.2f}%", delta_fmt="{:+.2f} pts")
deltas = dec["groups"]["delta"]
dashlib.kpi_tile(axd["kpi2"], "Every mode, 2025 Q2 → 2026 Q2",
                 "4 of 4 fell",
                 note=(f"worst {deltas.idxmin()} {deltas.min():+.2f} pts, "
                       f"best {deltas.idxmax()} {deltas.max():+.2f} pts (panel 1)"),
                 good="neutral")
dashlib.kpi_tile(axd["kpi3"], "Metro share of departures",
                 share2["Metro"], delta=share2["Metro"] - share1["Metro"],
                 note=f"from {share1['Metro']:.1f}% — the mix shift",
                 good="neutral", fmt="{:.1f}%", delta_fmt="{:+.1f} pts")

# (2) Reversal bars ----------------------------------------------------------
ax = axd["reversal"]
order = ["Network\n(sum, hatched)", "Metro", "BRT", "Bus", "Ferry"]
vals = [dec["change"]] + [deltas[m] for m in ["Metro", "BRT", "Bus", "Ferry"]]
colours = ["#5A6B7C"] + [MODE_COLOURS[m] for m in ["Metro", "BRT", "Bus", "Ferry"]]
bars = ax.bar(order, vals, color=colours, edgecolor="white", width=0.62)
bars[0].set_hatch("///")
ax.axhline(0, color=vizlib.PALETTE["ink"], lw=1.0)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2,
            v + (0.07 if v >= 0 else -0.07), f"{v:+.2f}", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=10, fontweight="bold")
ax.set_ylabel("change in on-time %\n(percentage points)")
ax.set_ylim(-1.9, 2.3)
ax.set_title("1 · The published headline reverses inside: network +1.73, every mode down\n"
             f"Decomposition: within-mode {dec['within']:+.2f} pts, mix shift "
             f"{dec['mix']:+.2f} pts",
             loc="left", fontsize=11, fontweight="bold")

# (3) Map --------------------------------------------------------------------
feats = geolib.read_geojson(os.path.join(HERE, "data", "regions.geojson"))
rates = dict(zip(dist["code"], dist["boardings_per_1000_residents"]))
pooled = dist["boardings_annual"].sum() / dist["population"].sum() * 1000
top_rate = dist.nlargest(3, "boardings_per_1000_residents")["code"].tolist()
axm = axd["map"]
edges = geolib.choropleth(
    axm, feats, rates, scheme="natural", k=5, cmap="Blues",
    projection="equal_area",
    legend_title="boardings per 1,000 residents",
    fmt="{:,.0f}", legend_loc="lower left", legend_anchor=(0.01, 0.01))
_lat_ts = float(np.mean([lat for f in feats for _lon, lat in f["ring"]]))
_by_code = {f["code"]: f for f in feats}
for _code in top_rate:
    _lon, _lat = geolib.representative_point(_by_code[_code]["ring"])
    _x, _y = geolib.equal_area_xy([_lon], [_lat], lat_ts=_lat_ts)
    axm.text(float(_x[0]), float(_y[0]), _code, ha="center", va="center",
             fontsize=9, fontweight="bold", color="#10243E",
             bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.0))
_legm = axm.get_legend()
if _legm is not None:
    _legm.set_frame_on(True); _legm.get_frame().set_facecolor("white")
    _legm.get_frame().set_alpha(0.92); _legm.get_frame().set_edgecolor("none")
axm.set_title("2 · Where the next corridor earns it: boardings concentrate\n"
              f"far beyond population (pooled {pooled:,.0f} per 1,000 residents;\n"
              "top rate D12, D21, D09 — labelled) · 5 Jenks classes\n"
              "breaks: " + "–".join(f"{float(e):,.0f}" for e in edges),
              loc="left", fontsize=11, fontweight="bold")

# (4) Fare panel -------------------------------------------------------------
axf = axd["fare"]
labels = ["Metro", "BRT", "Ferry", "Bus"]
growth = [mode_growth[m] for m in labels]
bars = axf.barh(labels, growth, color=[MODE_COLOURS[m] for m in labels],
                edgecolor="white", height=0.58)
axf.axvline(0, color=vizlib.PALETTE["ink"], lw=1.0)
for bar, v in zip(bars, growth):
    axf.text(v + (2 if v >= 0 else -2), bar.get_y() + bar.get_height() / 2,
             f"{v:+.1f}%", va="center",
             ha="left" if v >= 0 else "right", fontsize=10, fontweight="bold")
axf.set_xlabel("change in journeys, Apr 2025 → Aug 2026 (%)")
axf.set_xlim(-55, 118)
axf.set_title("3 · Fare box: revenue " + f"+{r_growth:.1f}% beats journeys "
              f"+{j_growth:.1f}% — that is fare and mix, not just ridership\n"
              f"Mean fare {fare_apr:.1f} → {fare_aug:.1f} PKR/journey; a Metro journey "
              f"earns {metro_pkr:.1f} PKR,\na Bus journey {bus_pkr:.1f} PKR (Aug 2026)",
              loc="left", fontsize=11, fontweight="bold")

fig.text(0.01, 0.015,
         "How to read: the first tile's +1.73 is the published headline; panel 1 is the audit of it "
         "(within −1.10, mix +2.82; Bus 71.6% → 57.6% of departures, Metro 10.9% → 21.8%). "
         "Panels 2–3 use different units — boardings (2) vs journeys/PKR (3) — never added, never on one axis. "
         "Complete periods only; Sep 2026 excluded (partial).", fontsize=9,
         color=vizlib.PALETTE["ink_soft"])
out = vizlib.save_fig(fig, os.path.join(HERE, "partD_screen.png"),
                      note="Sources: ridership_daily.csv, district_transit.csv, "
                           "fare_revenue.csv via partA_process.py (clean/); "
                           "boundaries data/regions.geojson. Synthetic CDB601220 "
                           "Week 7 data.")
plt.close(fig)
print(f"wrote partD_screen.png; Jenks edges {[round(float(e)) for e in edges]}")
