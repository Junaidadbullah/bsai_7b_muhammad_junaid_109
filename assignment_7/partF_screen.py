"""
Week 7, Task F1 (bonus) — one screen on the real Gapminder data.

Headline finding: between 1952 and 2007 the population-weighted mean life
expectancy rose from 48.9 to 68.9 years, yet in 2007 a country at the
10th percentile still lived ~25 years less than one at the 90th — gains were
universal, convergence was not. Panel 2 shows the 2007 wealth–health
relationship on a log GDP scale (the scale the Kuwait anomaly forces, and
the honest one for income), with the flagged 1952 Kuwait point labelled.

Reads partF_clean/gapminder_clean.csv (partF_process.py). 300 dpi, source note.
Run: python3 partF_process.py && python3 partF_screen.py
Student: Muhammad Junaid, 109, BSAI 7B.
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
vizlib.style_defaults()

CONT_COLOURS = {"Africa": "#D55E00", "Asia": "#0072B2", "Europe": "#009E73",
                "Americas": "#CC79A7", "Oceania": "#E69F00"}
CONT_MARKERS = {"Africa": "o", "Asia": "s", "Europe": "^", "Americas": "D",
                "Oceania": "v"}
for _a, _b in zip(CONT_COLOURS.values(),
                  vizlib.simulate_cvd(list(CONT_COLOURS.values()), "deutan")):
    print(f"cvd_report: {_a} -> {_b}")
_worst = vizlib.worst_pair(list(CONT_COLOURS.values()), kind="deutan")
print(f"worst simulated pair: {_worst} (Delta-E {_worst[4]:.2f}; continent is "
      f"labelled in the legend and by marker shape as well as colour)")

g = pd.read_csv(os.path.join(HERE, "partF_clean", "gapminder_clean.csv"))

def wtd_lifeexp(df):
    return df.groupby("year").apply(
        lambda x: (x["lifeExp"] * x["pop"]).sum() / x["pop"].sum(),
        include_groups=False)

world = wtd_lifeexp(g)
by_cont = g.groupby(["continent", "year"]).apply(
    lambda x: (x["lifeExp"] * x["pop"]).sum() / x["pop"].sum(),
    include_groups=False).unstack(0)
d07 = g[g["year"] == 2007]
p10 = float(d07["lifeExp"].quantile(0.10)); p90 = float(d07["lifeExp"].quantile(0.90))
print(f"world pop-weighted lifeExp 1952 {world.loc[1952]:.1f} -> 2007 "
      f"{world.loc[2007]:.1f}; 2007 p10 {p10:.1f}, p90 {p90:.1f} "
      f"(gap {p90 - p10:.1f} years)")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))

ax = axes[0]
for cont in ["Africa", "Asia", "Europe", "Americas", "Oceania"]:
    ax.plot(by_cont.index, by_cont[cont], color=CONT_COLOURS[cont],
            marker=CONT_MARKERS[cont], ms=4, lw=1.8, label=cont)
ax.plot(world.index, world.values, color=vizlib.PALETTE["ink"], lw=2.4,
        ls="--", label="World (pop-weighted)")
_rw = g[g["country"] == "Rwanda"].sort_values("year")
ax.plot(_rw["year"], _rw["lifeExp"], color="#8A94A3", lw=1.4, ls=":",
        marker="o", ms=3, label="Rwanda (single country)")
rw92 = float(g.loc[(g["country"] == "Rwanda") & (g["year"] == 1992), "lifeExp"].iloc[0])
ax.annotate("Rwanda 1992: 23.6 years\n(real collapse, flagged —\nsee partF_decisions.md)",
            xy=(1992, rw92), xytext=(-185, 42), textcoords="offset points",
            fontsize=8.5,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="none", pad=1.5),
            arrowprops=dict(arrowstyle="->", color=vizlib.PALETTE["ink_soft"]))
ax.set_title("Everyone gained years; Africa started lowest and the 1992\n"
             "Rwanda collapse is in the data, not an error", loc="left",
             fontsize=11, fontweight="bold")
ax.set_xlabel("year (5-year observations, 1952-2007)")
ax.set_ylabel("population-weighted mean life expectancy (years)\n= sum(lifeExp x pop) / sum(pop)")
ax.legend(title="continent (colour + marker)", frameon=True, fontsize=8.5,
          loc="lower right", facecolor="white", framealpha=0.9, edgecolor="none")
ax.set_ylim(20, 80)

ax = axes[1]
for cont in ["Africa", "Asia", "Europe", "Americas", "Oceania"]:
    d = d07[d07["continent"] == cont]
    ax.scatter(d["gdpPercap"], d["lifeExp"], s=42, color=CONT_COLOURS[cont],
               marker=CONT_MARKERS[cont], edgecolor="white", lw=0.6,
               label=cont, zorder=3)
for country, dx, dy in [("Norway", -70, 6), ("Kuwait", 8, -14),
                        ("United States", 8, 4), ("Chad", 8, -4),
                        ("Nigeria", 8, 4)]:
    row = d07[d07["country"] == country].iloc[0]
    ax.annotate(country, xy=(row["gdpPercap"], row["lifeExp"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))
ax.set_xscale("log")
ax.set_title(f"2007: richer countries live longer, with a ceiling near 80 years\n"
             f"(p10 {p10:.1f} vs p90 {p90:.1f} years — a {p90 - p10:.0f}-year gap persists)",
             loc="left", fontsize=11, fontweight="bold")
ax.set_xlabel("GDP per capita, 2007 (log scale)")
ax.set_ylabel("life expectancy 2007 (years)")

fig.suptitle(f"The world gained {world.loc[2007] - world.loc[1952]:.0f} years of life "
             f"in 55 years (pop-weighted {world.loc[1952]:.1f} → "
             f"{world.loc[2007]:.1f}), but birthplace still sets the ceiling",
             fontsize=13, fontweight="bold", x=0.02, ha="left")
fig.text(0.02, 0.02,
         "Decision supported: none directly — this is the bonus pipeline check: the same audit-"
         "clean-screen discipline run on real data.\n"
         "Means are population-weighted ratios of sums, never means of country means. "
         "142 countries x 12 five-year observations, complete rectangle, 0 missing, 0 dropped. "
         "Kuwait 1952 GDP (108,382) flagged in partF_decisions.md.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"])
fig.subplots_adjust(bottom=0.16, top=0.86, wspace=0.22)
out = vizlib.save_fig(fig, os.path.join(HERE, "partF_screen.png"),
                      note="Source: Gapminder country-year panel (real data) via "
                           "course reference repo week1/assignments/data/"
                           "gapminder.csv, cloned 2027-01-01; committed copy "
                           "partF_gapminder.csv. Cleaned by partF_process.py.")
plt.close(fig)
print(f"wrote partF_screen.png; worst CVD Delta-E {_worst[4]:.2f}")
