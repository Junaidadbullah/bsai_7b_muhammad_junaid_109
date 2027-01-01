"""
Week 6, Task C — the figure the board will actually see.

One figure, one message, for the National Grid Authority board dividing the
reliability budget: where is supply least reliable, per household served?

Left:  choropleth of interruptions per 1,000 households (5 Jenks classes,
       equal-area projection, breaks printed, denominator in the legend).
Right: the same rate as a ranked bar chart, with the national pooled rate.

Run:  python3 partA_process.py && python3 partC_figure.py
Output: partC_figure.png (300 dpi, source note). Companion: partC_note.md.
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
vizlib.style_defaults()

reg = pd.read_csv(os.path.join(HERE, "clean", "district_grid_clean.csv"))
feats = geolib.read_geojson(os.path.join(HERE, "data", "regions.geojson"))
assert len(feats) == 24 and reg["code"].nunique() == 24

rates = dict(zip(reg["code"], reg["interruptions_per_1000_households"]))
pooled = reg["outages"].sum() / reg["households"].sum() * 1000
top_rate = reg.nlargest(3, "interruptions_per_1000_households")["code"].tolist()
top_count = reg.nlargest(3, "outages")["code"].tolist()

fig = plt.figure(figsize=(13.5, 6.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.32)
ax_map = fig.add_subplot(gs[0, 0])
ax_bar = fig.add_subplot(gs[0, 1])

fig.text(0.01, 0.97,
         "Least reliable supply: D12, D11 and D13 "
         "(interruptions per 1,000 households)",
         ha="left", va="top", fontsize=15, fontweight="bold",
         color=vizlib.PALETTE["ink"])
fig.text(0.01, 0.915,
         "12-month interruption rate per 1,000 households (billed domestic "
         "connections). For the board dividing the reliability budget. n = 24 districts.",
         ha="left", va="top", fontsize=10, color=vizlib.PALETTE["ink_soft"])

edges = geolib.choropleth(
    ax_map, feats, rates, scheme="natural", k=5, cmap="Blues",
    projection="equal_area",
    legend_title="interruptions per 1,000 households\n(12 months)",
    fmt="{:.1f}", legend_loc="lower left", legend_anchor=(-0.02, -0.02))
ax_map.set_title("Rate by district (Jenks classes; breaks in legend)",
                 loc="left", fontsize=11, fontweight="bold")

ranked = reg.sort_values("interruptions_per_1000_households")
is_top = ranked["code"].isin(top_rate)
ax_bar.barh(ranked["code"],
            ranked["interruptions_per_1000_households"],
            color=np.where(is_top, vizlib.PALETTE["highlight"],
                           vizlib.PALETTE["series"][0]),
            edgecolor="white", height=0.72)
ax_bar.axvline(pooled, color=vizlib.PALETTE["ink"], ls="--", lw=1.4)
ax_bar.text(pooled + 0.5, 1.0,
            f"national pooled rate\n{pooled:.1f} per 1,000 households",
            fontsize=9, color=vizlib.PALETTE["ink"], va="bottom",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
for _, row in ranked[is_top].iterrows():
    ax_bar.text(row["interruptions_per_1000_households"] + 0.4,
                row["code"], f"{row['interruptions_per_1000_households']:.1f}",
                va="center", fontsize=9, fontweight="bold")
ax_bar.set_xlabel("interruptions per 1,000 households (12 months)")
ax_bar.set_xlim(0, ranked["interruptions_per_1000_households"].max() * 1.18)
ax_bar.set_title("Same rate, ranked — orange = the three worst-served districts",
                 loc="left", fontsize=11, fontweight="bold")
_leg = ax_map.get_legend()
if _leg is not None:
    _leg.set_frame_on(True)
    _leg.get_frame().set_facecolor("white")
    _leg.get_frame().set_alpha(0.9)
    _leg.get_frame().set_edgecolor("none")
fig.subplots_adjust(top=0.80, bottom=0.08, left=0.04, right=0.98)

out = vizlib.save_fig(
    fig, os.path.join(HERE, "partC_figure.png"),
    note="Source: district_grid.csv via partA_process.py "
         "(clean/district_grid_clean.csv); boundaries data/regions.geojson, "
         "equal-area projection, 5 Jenks classes (breaks in legend). "
         "Synthetic CDB601220 Week 6 data. Raw-count top 3 would be "
         f"{', '.join(top_count)} — see partC_note.md.")
plt.close(fig)
print(f"wrote {os.path.basename(out)} at 300 dpi")
print(f"Jenks edges: {[round(float(e), 1) for e in edges]}")
print(f"pooled rate: {pooled:.1f} per 1,000 households")
print(f"top 3 by rate: {top_rate}; top 3 by raw count: {top_count}")
print("min households:", int(reg["households"].min()),
      reg.loc[reg["households"].idxmin(), "code"],
      "| min interruptions:", int(reg["outages"].min()),
      reg.loc[reg["outages"].idxmin(), "code"])
lim = geolib.funnel_limits(reg["households"].values, pooled, per=1000)
lo = np.asarray(lim[0]) if isinstance(lim, tuple) else lim
print(f"funnel_limits(households, pooled={pooled:.1f}, per=1000) returned: "
      f"{type(lim).__name__} {str(lim)[:200]}")
