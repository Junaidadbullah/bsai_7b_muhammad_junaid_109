"""
Week 6, Task D (bonus D1) — Task B1 rebuilt interactively in Plotly.

Rebuilds the monthly-energy trend (partB_1.png) so a reader can hover any
zone-month, toggle zones in the legend, and zoom the date axis. Writes
partD_interactive.html plus partD_default.png, a static snapshot of the
default state (all six zones, complete months May 2025 - Aug 2026) for a
reader with no browser interaction.

Run:  python3 partA_process.py && python3 partD_plotly.py
Student: Muhammad Junaid, 109, BSAI 7B. See partD_note.md for the contract.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go

import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
ZONE_COLOURS = {"P1": "#0072B2", "P2": "#D55E00", "P3": "#009E73",
                "P4": "#CC79A7", "P5": "#56B4E9", "P6": "#E69F00"}

monthly = pd.read_csv(os.path.join(HERE, "clean", "monthly_energy_by_zone.csv"),
                      parse_dates=["month"])
b1 = monthly[(monthly["month"] >= "2025-05-01") & (monthly["month"] <= "2026-08-01")
             & monthly["complete_month"]].copy()

fig = go.Figure()
for zone, grp in b1.groupby("zone"):
    grp = grp.sort_values("month")
    fig.add_trace(go.Scatter(
        x=grp["month"], y=grp["energy_mwh"] / 1e6, mode="lines+markers",
        name=zone, line=dict(color=ZONE_COLOURS[zone], width=2.5),
        marker=dict(color=ZONE_COLOURS[zone], size=6),
        hovertemplate=(f"zone {zone}<br>%{{x|%b %Y}}<br>"
                       "%{y:.3f}M MWh delivered<extra></extra>")))
fig.update_layout(
    title="Monthly energy delivered by zone — change in the cumulative meter reading",
    xaxis_title="month (complete months only: May 2025 - Aug 2026)",
    yaxis_title="energy delivered (MWh per month, millions)",
    hovermode="x unified",
    legend_title_text="supply zone (click to isolate, click again to restore)",
    annotations=[dict(
        xref="paper", yref="paper", x=0.0, y=-0.18, showarrow=False, align="left",
        text=("Default: all six zones, complete months only. September 2026 is a "
              "partial month (11/30 days) and is excluded, so a zoomed window "
              "never compares a part-month with a whole one. P4 Feb 2026 excludes "
              "the meter-reset day (17 Feb). Hover any point for its exact value."))],
    margin=dict(l=70, r=30, t=70, b=130),
    template="plotly_white",
)
html_path = os.path.join(HERE, "partD_interactive.html")
fig.write_html(html_path, include_plotlyjs=True, full_html=True)
print(f"wrote partD_interactive.html ({os.path.getsize(html_path):,} bytes); "
      f"{len(b1)} zone-months, zones {sorted(b1['zone'].unique())}")

# Static snapshot of the default state (what a reader sees before touching it).
vizlib.style_defaults()
sfig, ax = plt.subplots(figsize=(10.5, 5.0))
for zone, grp in b1.groupby("zone"):
    grp = grp.sort_values("month")
    ax.plot(grp["month"], grp["energy_mwh"] / 1e6, color=ZONE_COLOURS[zone],
            marker="o", ms=4, lw=2.0, label=zone)
ax.set_title("Monthly energy delivered by zone (default state: all zones shown)",
             loc="left", fontsize=12, fontweight="bold")
ax.set_xlabel("month (complete months only: May 2025 - Aug 2026)")
ax.set_ylabel("energy delivered (MWh per month, millions)")
ax.set_ylim(bottom=0)
ax.legend(title="supply zone", frameon=False, ncol=6, fontsize=9,
          loc="upper left", bbox_to_anchor=(0, -0.14))
out = vizlib.save_fig(
    sfig, os.path.join(HERE, "partD_default.png"),
    note="Static default state of partD_interactive.html (Plotly). "
         "Source: clean/monthly_energy_by_zone.csv. Synthetic CDB601220 Week 6 data.")
plt.close(sfig)
print(f"wrote {os.path.basename(out)} at 300 dpi")
