"""
Week 6, Task B — three charts, three different questions.

Reads only the cleaned files written by partA_process.py.
  partB_1.png  TREND        monthly energy delivered by zone (meter changes)
  partB_2.png  COMPOSITION  generation mix shares by month (parts only)
  partB_3.png  RELATIONSHIP interruption rate vs mean duration, by district

Run:  python3 partA_process.py && python3 partB_charts.py
Every figure is exported at 300 dpi through vizlib.save_fig with a source
note, uses ax methods only, and declares its aggregation, period and
exclusions on the figure. Student: Muhammad Junaid, 109, BSAI 7B.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "clean")
vizlib.style_defaults()

ZONE_COLOURS = {"P1": "#0072B2", "P2": "#D55E00", "P3": "#009E73",
                "P4": "#CC79A7", "P5": "#56B4E9", "P6": "#E69F00"}
ZONE_MARKERS = {"P1": "o", "P2": "s", "P3": "^", "P4": "D", "P5": "v", "P6": "x"}
vizlib.cvd_report(list(ZONE_COLOURS.values()))
_zone_worst = vizlib.worst_pair(list(ZONE_COLOURS.values()), kind="deutan")
print(f"worst pair (deutan simulation) among zone colours: {_zone_worst}")
# Delta-E >= 6 is legal with a second channel (vizlib.delta_e docstring);
# zones carry a distinct marker shape AND a direct legend label as well.
assert _zone_worst[4] >= 6, _zone_worst

# ---------------------------------------------------------------- B1 trend
monthly = pd.read_csv(os.path.join(CLEAN, "monthly_energy_by_zone.csv"),
                      parse_dates=["month"])
# Complete months only; April 2025 is dropped (no 31 Mar reading precedes it,
# so its energy cannot be computed) and September 2026 is a partial month
# (11 of 30 days filed) — both declared on the figure.
b1 = monthly[(monthly["month"] >= "2025-05-01") & (monthly["month"] <= "2026-08-01")
             & monthly["complete_month"]].copy()
nat = b1.groupby("month")["energy_mwh"].sum()
peak_m, trough_m = nat.idxmax(), nat.idxmin()
swing = nat.max() / nat.min()

fig, ax = plt.subplots(figsize=(10.5, 5.4))
for zone, grp in b1.groupby("zone"):
    grp = grp.sort_values("month")
    ax.plot(grp["month"], grp["energy_mwh"] / 1e6, color=ZONE_COLOURS[zone],
            marker=ZONE_MARKERS[zone], ms=4.5, lw=2.0, label=zone)
ax.set_title(f"Delivered energy swings {swing:.1f}x between summer peak and "
             f"winter trough in every zone\n"
             f"national monthly total {nat.max() / 1e6:.1f}M MWh ({peak_m:%b %Y}) "
             f"vs {nat.min() / 1e6:.1f}M MWh ({trough_m:%b %Y})",
             loc="left", fontsize=12, fontweight="bold")
ax.set_xlabel("month (complete months only)")
ax.set_ylabel("energy delivered (MWh per month, millions)\n"
              "= change in the zone meter reading")
ax.set_ylim(bottom=0)
ax.legend(title="supply zone", frameon=False, fontsize=9, title_fontsize=9, ncol=6,
          loc="upper left", bbox_to_anchor=(0, -0.13))
fig.subplots_adjust(bottom=0.24, top=0.86)
fig.text(0.07, 0.075,
        "Decision supported: size the reliability budget for the seasonal swing, "
        "not the annual average.\n"
        "Aggregation: endpoints of the cumulative meter within each month (never a sum "
        "of readings). Excluded: Apr 2025 (no prior reading) and Sep 2026 "
        "(partial, 11/30 days). P4 Feb 2026 excludes the meter-reset day (17 Feb).",
        fontsize=8.5, color=vizlib.PALETTE["ink_soft"],
        va="top")
out1 = vizlib.save_fig(
    fig, os.path.join(HERE, "partB_1.png"),
    note="Source: grid_daily.csv via partA_process.py (clean/grid_daily_clean.csv, "
         "clean/monthly_energy_by_zone.csv). Synthetic CDB601220 Week 6 data.")
plt.close(fig)
print(f"B1 trend: wrote {os.path.basename(out1)}; national peak {peak_m:%Y-%m} "
      f"{nat.max():,.0f} MWh, trough {trough_m:%Y-%m} {nat.min():,.0f} MWh, swing {swing:.2f}x")

# ---------------------------------------------------------- B2 composition
gen = pd.read_csv(os.path.join(CLEAN, "generation_mix_clean.csv"))
gen["month"] = pd.to_datetime(gen["month"] + "-01")
tot_by_month = gen.groupby("month")["mwh"].transform("sum")
gen["share_pct"] = gen["mwh"] / tot_by_month * 100
order = [("Fossil", "Gas"), ("Fossil", "Coal"), ("Fossil", "Furnace oil"),
         ("Hydro", "Dam"), ("Hydro", "Run-of-river"),
         ("Renewable", "Solar"), ("Renewable", "Wind"), ("Imported", "Imported")]
colours = ["#5B6573", "#7A4A21", "#16202E", "#0072B2", "#56B4E9",
           "#D55E00", "#009E73", "#CC79A7"]
vizlib.cvd_report(colours)
_gen_worst = vizlib.worst_pair(colours, kind="deutan")
print(f"worst pair (deutan simulation) among generation colours: {_gen_worst}")
assert _gen_worst[4] >= 6, _gen_worst
pivot = (gen.assign(label=gen["source"] + " — " + gen["subsource"])
            .pivot_table(index="month", columns="label", values="share_pct", aggfunc="sum")
            .reindex(columns=[f"{s} — {ss}" for s, ss in order]).fillna(0))
fossil_first = pivot.iloc[0][["Fossil — Gas", "Fossil — Coal", "Fossil — Furnace oil"]].sum()
fossil_last = pivot.iloc[-1][["Fossil — Gas", "Fossil — Coal", "Fossil — Furnace oil"]].sum()
solar_first = pivot.iloc[0]["Renewable — Solar"]
solar_last = pivot.iloc[-1]["Renewable — Solar"]

fig, ax = plt.subplots(figsize=(10.5, 5.4))
ax.stackplot(pivot.index, [pivot[c].values for c in pivot.columns],
             labels=list(pivot.columns), colors=colours, linewidth=0.3)
ax.set_title(f"Solar nearly doubled in absolute MWh (+82%) while total generation "
             f"fell 5.0%\nFossil share {fossil_first:.1f}% -> {fossil_last:.1f}%; "
             f"solar share {solar_first:.1f}% -> {solar_last:.1f}% "
             f"(Apr 2025 -> Sep 2026, all 18 months complete)",
             loc="left", fontsize=12, fontweight="bold")
ax.set_xlabel("month")
ax.set_ylabel("share of generation that month (%)\n(parts only; published totals excluded)")
ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left",
          bbox_to_anchor=(1.01, 1.0))
ax.annotate(f"solar {solar_last:.1f}%", xy=(pivot.index[-1], fossil_last + 34),
            xytext=(pivot.index[-1] - pd.Timedelta(days=210), 88),
            fontsize=9, fontweight="bold", color="#D55E00",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2),
            arrowprops=dict(arrowstyle="->", color="#D55E00"))
fig.subplots_adjust(bottom=0.20, left=0.07, right=0.72)
fig.text(0.07, 0.065,
        "Decision supported: the communications line — solar grew in absolute MWh, "
        "not only as a share of a shrinking total.\n"
        "Parts only (144 rows): the 'All sources' total rows are excluded, "
        "or every month would sum to 200%. Denominator: parts summed per month.",
        fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
out2 = vizlib.save_fig(
    fig, os.path.join(HERE, "partB_2.png"),
    note="Source: generation_mix.csv via partA_process.py (clean/generation_mix_clean.csv). "
         "Synthetic CDB601220 Week 6 data.")
plt.close(fig)
print(f"B2 composition: wrote {os.path.basename(out2)}; fossil {fossil_first:.1f}%->"
      f"{fossil_last:.1f}%, solar {solar_first:.1f}%->{solar_last:.1f}%")

# -------------------------------------------------------- B3 relationship
reg = pd.read_csv(os.path.join(CLEAN, "district_grid_clean.csv"))
top3_rate = reg.nlargest(3, "interruptions_per_1000_households")["code"].tolist()
plot_df = reg.dropna(subset=["mean_interruption_minutes"]).copy()  # n=22
r = plot_df["interruptions_per_1000_households"].corr(plot_df["mean_interruption_minutes"])
hi = plot_df[plot_df["code"].isin(top3_rate)]
lo = plot_df[plot_df["code"] == plot_df.loc[plot_df["interruptions_per_1000_households"].idxmin(), "code"]]
rest = plot_df[~plot_df["code"].isin(top3_rate)]

fig, ax = plt.subplots(figsize=(10.0, 5.2))
ax.scatter(rest["interruptions_per_1000_households"], rest["mean_interruption_minutes"],
           s=85, color=vizlib.PALETTE["series"][0], edgecolor="white", lw=0.8, zorder=3)
ax.scatter(hi["interruptions_per_1000_households"], hi["mean_interruption_minutes"],
           s=170, color=vizlib.PALETTE["highlight"], edgecolor="white", lw=1.0,
           marker="D", zorder=4, label="top 3 by interruption rate")
offsets = {"D12": (-8, 10), "D11": (-8, -20), "D13": (8, 6)}
for _, row in hi.iterrows():
    ax.annotate(f"{row['code']} ({row['interruptions_per_1000_households']:.1f}/1,000 hh, "
                f"{row['mean_interruption_minutes']:.0f} min)",
                xy=(row["interruptions_per_1000_households"], row["mean_interruption_minutes"]),
                xytext=offsets.get(row["code"], (6, 6)), textcoords="offset points",
                fontsize=9, ha="right" if row["code"] in ("D12", "D11") else "left",
                fontweight="bold", color=vizlib.PALETTE["ink"])
for _, row in lo.iterrows():
    ax.annotate(f"{row['code']} lowest rate", xy=(row["interruptions_per_1000_households"],
                row["mean_interruption_minutes"]), xytext=(6, -14),
                textcoords="offset points", fontsize=9,
                color=vizlib.PALETTE["ink_soft"])
ax.set_title(f"The worst-served districts fail in different ways: D12 and D11 often "
             f"and long,\nD13 often and short (r = {r:+.2f} across the 22 districts "
             f"with a usable duration)", loc="left", fontsize=12, fontweight="bold")
ax.set_xlabel("interruptions per 1,000 households (12 months)  <- how often supply fails")
ax.set_ylabel("mean interruption duration (minutes per interruption)\n"
              "= outage_minutes / interruptions over the same 12 months")
ax.legend(frameon=False, fontsize=9)
ax.set_xlim(left=29, right=56)
fig.subplots_adjust(bottom=0.20, top=0.86)
fig.text(0.07, 0.065,
        "Decision supported: fund frequent-fault and long-restoration work separately — "
        "one reliability programme does not fix both.\n"
        "n = 22 districts. Excluded: D09 and D20 (outage_minutes is the -1 operator "
        "code, read as missing in Task A; their rates are shown in Task C).",
        fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
out3 = vizlib.save_fig(
    fig, os.path.join(HERE, "partB_3.png"),
    note="Source: district_grid.csv via partA_process.py (clean/district_grid_clean.csv). "
         "Synthetic CDB601220 Week 6 data.")
plt.close(fig)
print(f"B3 relationship: wrote {os.path.basename(out3)}; n={len(plot_df)}, r={r:+.3f}, "
      f"top3 rate={top3_rate}")
print("Task B done: partB_1.png (trend), partB_2.png (composition), "
      "partB_3.png (relationship) — all 300 dpi with source notes.")
