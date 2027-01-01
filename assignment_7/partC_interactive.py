"""
Week 7, Task C — Task B1 (monthly punctuality trend) made interactive (Plotly),
plus a static PNG of its default state.

The interactive view reads clean/ridership_daily_clean.csv (written by
partA_process.py): hover reads the exact monthly rate, the legend isolates a
mode, the range slider zooms the months. The data plotted are COMPLETE months
only (2025-04 .. 2026-08) — the partial September 2026 is not in the series, so
there is no half-month to zoom to. Feb 2026 for Metro rests on 14 filed days
(the 14-day gap found in Task A) and is annotated on the chart.

Outputs: partC_interactive.html (self-contained), partC_default.png (300 dpi).
Run: python3 partA_process.py && python3 partC_interactive.py
Student: Muhammad Junaid, 109, BSAI 7B.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
vizlib.style_defaults()

MODE_COLOURS = {"Metro": "#0072B2", "BRT": "#D55E00",
                "Bus": "#009E73", "Ferry": "#CC79A7"}
MODE_MARKERS = {"Metro": "circle", "BRT": "square", "Bus": "triangle-up",
                "Ferry": "diamond"}

day = pd.read_csv(os.path.join(HERE, "clean", "ridership_daily_clean.csv"),
                  parse_dates=["date"])
d1 = day[day["trips_on_time"].notna() & (day["date"] >= "2025-04-01")
         & (day["date"] <= "2026-08-31")].copy()
d1["month"] = d1["date"].dt.to_period("M").dt.to_timestamp()
monthly = (d1.groupby(["month", "mode"])[["trips_on_time", "trips_operated"]]
             .sum()
             .assign(rate=lambda x: x["trips_on_time"] / x["trips_operated"] * 100)
             .reset_index())
assert monthly["month"].min() >= pd.Timestamp("2025-04-01")
assert monthly["month"].max() <= pd.Timestamp("2026-08-01")

NOTE = ("Complete months Apr 2025–Aug 2026 only. Rate = ratio of summed counts "
        "(never a mean of daily %). Feb 2026 rests on 14 filed days for Metro "
        "(14 unfiled days). Sep 2026 excluded: partial month.")

# ------------------------------------------------------------- interactive
import plotly.graph_objects as go

fig_io = go.Figure()
for mode in ["Metro", "BRT", "Bus", "Ferry"]:
    g = monthly[monthly["mode"] == mode].sort_values("month")
    fig_io.add_trace(go.Scatter(
        x=g["month"], y=g["rate"], mode="lines+markers", name=mode,
        line=dict(color=MODE_COLOURS[mode], width=2.5),
        marker=dict(symbol=MODE_MARKERS[mode], size=7,
                    color=MODE_COLOURS[mode]),
        hovertemplate=(f"{mode}<br>%{{x|%b %Y}}: %{{y:.2f}}% on time"
                       f"<extra></extra>")))
fig_io.add_annotation(
    x=pd.Timestamp("2026-02-01"), y=96.5,
    text="Feb 2026: Metro filed<br>14 of 28 days",
    showarrow=True, arrowhead=2, ax=40, ay=-45, font=dict(size=11))
fig_io.update_layout(
    title=("Monthly punctuality by mode — no mode improves across the "
           "complete months"),
    xaxis=dict(title="month (complete months only)", range=[
        "2025-04-01", "2026-08-31"],
        rangeslider=dict(visible=True), type="date"),
    yaxis=dict(title="on-time departures (%) = summed trips_on_time / "
                     "summed trips_operated",
               range=[70, 100]),
    hovermode="x unified",
    legend=dict(title="mode — click to isolate; double-click to restore all"),
    template="plotly_white",
    annotations=[dict(xref="paper", yref="paper", x=0, y=-0.16, xanchor="left",
                      text=NOTE, showarrow=False, font=dict(size=11))],
    margin=dict(b=110))
html_path = os.path.join(HERE, "partC_interactive.html")
fig_io.write_html(html_path, include_plotlyjs=True, full_html=True)
print(f"wrote partC_interactive.html ({os.path.getsize(html_path):,} bytes); "
      f"{len(monthly)} mode-months, {monthly['month'].nunique()} complete months")
assert os.path.expanduser("~") not in open(html_path, encoding="utf-8", errors="ignore").read()

# --------------------------------------------------- static default state
fig, ax = plt.subplots(figsize=(10.5, 5.2))
for mode in ["Metro", "BRT", "Bus", "Ferry"]:
    g = monthly[monthly["mode"] == mode].sort_values("month")
    ax.plot(g["month"], g["rate"], color=MODE_COLOURS[mode], lw=2.0,
            marker="o" if mode == "Metro" else ("s" if mode == "BRT" else
            ("^" if mode == "Bus" else "D")), ms=4.5, label=mode)
ax.annotate("Feb 2026: Metro filed\n14 of 28 days",
            xy=(pd.Timestamp("2026-02-01"), 95.8),
            xytext=(30, -42), textcoords="offset points", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5),
            arrowprops=dict(arrowstyle="->", color=vizlib.PALETTE["ink_soft"]))
ax.set_title("Monthly punctuality by mode — no mode improves across the\n"
             "complete months (interactive default state)", loc="left",
             fontsize=12, fontweight="bold")
ax.set_xlabel("month (complete months Apr 2025 - Aug 2026 only)")
ax.set_ylabel("on-time departures (%)\n= summed trips_on_time / summed trips_operated")
ax.set_ylim(70, 100)
ax.legend(title="mode", frameon=False, fontsize=9, ncol=4,
          loc="upper left", bbox_to_anchor=(0, -0.15))
fig.text(0.07, 0.07, NOTE, fontsize=8.5, color=vizlib.PALETTE["ink_soft"],
         va="top")
fig.subplots_adjust(bottom=0.26, top=0.86)
out = vizlib.save_fig(fig, os.path.join(HERE, "partC_default.png"),
                      note="Source: ridership_daily.csv via partA_process.py "
                           "(clean/ridership_daily_clean.csv). Synthetic "
                           "CDB601220 Week 7 data. Default state of "
                           "partC_interactive.html.")
plt.close(fig)
print(f"wrote partC_default.png (300 dpi) — the default state, all four modes")
