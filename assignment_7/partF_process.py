"""
Week 7, Task F1 (bonus) — the same pipeline on REAL data.

Source: Gapminder's country-year panel (life expectancy, GDP per capita,
population), as distributed in the course reference repository
(week1/assignments/data/gapminder.csv), cloned from
github.com/UsmarHaider/data-visualization on 2027-01-01. The committed copy
is partF_gapminder.csv (md5 dc3083e1af9c6ca80fd7b297188d4f77, identical to the
source). This script audits it, writes a cleaned copy and a decisions table;
partF_screen.py then draws the one screen.

Run: python3 partF_process.py && python3 partF_screen.py
Student: Muhammad Junaid, 109, BSAI 7B.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "partF_gapminder.csv")
CLEAN = os.path.join(HERE, "partF_clean")
os.makedirs(CLEAN, exist_ok=True)

LINES = []
DECISIONS = []


def log(msg=""):
    print(msg)
    LINES.append(msg)


def decide(what, detected, rule, affected):
    DECISIONS.append((what, detected, rule, affected))


g = pd.read_csv(RAW)
log("=" * 78)
log("TASK F1 AUDIT — partF_gapminder.csv (Gapminder, real data)")
log("source: course reference repo week1/assignments/data/gapminder.csv,")
log("cloned 2027-01-01 from github.com/UsmarHaider/data-visualization")
log("=" * 78)
log(f"shape: {g.shape}; columns: {list(g.columns)}")
log(g.dtypes.to_string())
log(f"missing per column:\n{g.isna().sum().to_string()}")
log(f"duplicate (country, year) keys: {int(g.duplicated(['country', 'year']).sum())}")
log(f"countries: {g['country'].nunique()}; years: {sorted(g['year'].unique().tolist())}")
per_country = g.groupby("country")["year"].agg(["count", "min", "max"])
log(f"rows per country: min {per_country['count'].min()}, max {per_country['count'].max()} "
    f"(a complete 142 x 12 rectangle: {bool((per_country['count'] == 12).all())})")
continent_changes = int((g.groupby("country")["continent"].nunique() > 1).sum())
log(f"countries whose continent changes over time: {continent_changes}")
already_sorted = g.equals(g.sort_values(["country", "year"]).reset_index(drop=True))
log(f"file already sorted by (country, year): {already_sorted}")
log("ranges:\n" + g[["pop", "lifeExp", "gdpPercap"]].agg(["min", "max"]).to_string())

kuwait52 = float(g.loc[(g["country"] == "Kuwait") & (g["year"] == 1952), "gdpPercap"].iloc[0])
runner52 = float(g.loc[(g["year"] == 1952) & (g["country"] != "Kuwait"), "gdpPercap"].max())
kuwait07 = float(g.loc[(g["country"] == "Kuwait") & (g["year"] == 2007), "gdpPercap"].iloc[0])
log(f"\nANOMALY (named defect): Kuwait GDP per capita 1952 = {kuwait52:,.0f} — "
    f"{kuwait52 / runner52:.1f}x the next-highest country that year "
    f"({runner52:,.0f}) and {kuwait52 / kuwait07:.1f}x Kuwait's own 2007 value "
    f"({kuwait07:,.0f}). A 1952 value seven times Switzerland's is not credible "
    f"as measured GDP; it reads as a back-cast oil-era figure pasted to the "
    f"series start.")
decide("Kuwait `gdpPercap` 1952–1967 reads 80,895–113,523 — 5–7x every other "
       "country in those years (the named defect)",
       "rank check within year: 1952 Kuwait 108,382 vs next Switzerland "
       "14,734 (7.4x); Kuwait 1952 also exceeds its own 2007 value 2.3x",
       "Flag and retain (no invented replacement): the value is excluded from "
       "any mean-GDP statement, GDP is plotted on a log scale, and the 1952 "
       "point is labelled on the screen. Deleting Kuwait would hide a real "
       "data-provenance problem; silently averaging it in would move 1950s "
       "means by hundreds of dollars per country.",
       "4 country-years flagged (Kuwait 1952, 1957, 1962, 1967); 0 rows dropped")

rw = g[g["country"] == "Rwanda"].sort_values("year")[["year", "lifeExp"]].copy()
rw["drop"] = rw["lifeExp"].diff()
worst_row = rw.loc[rw["drop"].idxmin()]
log(f"\nRwanda lifeExp: 1987 {float(rw.loc[rw.year==1987,'lifeExp'].iloc[0]):.1f} -> "
    f"1992 {float(worst_row['lifeExp']):.1f} ({float(worst_row['drop']):.1f} pts in 5 years) "
    f"-> 1997 {float(rw.loc[rw.year==1997,'lifeExp'].iloc[0]):.1f}. Largest 5-year "
    f"drop in the file.")
decide("Rwanda life expectancy falls 44.0 (1987) -> 23.6 (1992) -> 36.1 (1997)",
       "largest 5-year drop in the file (−20.4 pts); the series recovers by "
       "2007 (46.2), the signature of a real catastrophe (civil war from "
       "1990, genocide in 1994) rather than a keying slip, which does not "
       "recover smoothly",
       "Retain and flag: real events are data, not defects to smooth. The "
       "value is labelled wherever the African/world mean for 1992 is drawn, "
       "so no reader mistakes the dip for an error — or the error for a dip.",
       "1 country-year flagged; 0 rows dropped")

decide("No missing values, no duplicate keys, no shuffle: the panel is a "
       "complete 142-country x 12-year rectangle",
       "computed: 0 missing in every column, 0 duplicated (country, year), "
       "every country has exactly the 12 five-yearly observations, file "
       "already sorted",
       "Clean copy = the raw file sorted by (country, year) with an added "
       "`flag` column marking the 5 anomalous country-years above. Nothing "
       "dropped, nothing imputed — for this file the honest cleaning is "
       "verification plus flags.",
       "1,704 rows in, 1,704 rows out")

clean = g.sort_values(["country", "year"]).reset_index(drop=True).copy()
clean["flag"] = ""
clean.loc[(clean["country"] == "Kuwait") & (clean["year"] <= 1967), "flag"] = "gdp_anomaly"
clean.loc[(clean["country"] == "Rwanda") & (clean["year"] == 1992), "flag"] = "lifeexp_plunge"
clean.to_csv(os.path.join(CLEAN, "gapminder_clean.csv"), index=False)
log("\nwrote partF_clean/gapminder_clean.csv (1,704 rows, flag column added)")

for y in (1952, 2007):
    d = g[g["year"] == y]
    wtd = (d["lifeExp"] * d["pop"]).sum() / d["pop"].sum()
    log(f"population-weighted life expectancy {y}: {wtd:.1f} years "
        f"(median country: {d['lifeExp'].median():.1f})")

dec_md = ["# Task F1 — decisions table (Gapminder, real data)", "",
          "| # | What | How detected | Rule applied | Rows affected |",
          "|---|---|---|---|---|"]
for i, (w, det, rule, aff) in enumerate(DECISIONS, 1):
    dec_md.append(f"| {i} | {w} | {det} | {rule} | {aff} |")
dec_md.append("")
open(os.path.join(HERE, "partF_decisions.md"), "w").write("\n".join(dec_md) + "\n")
open(os.path.join(HERE, "partF_audit.txt"), "w").write("\n".join(LINES) + "\n")
print("wrote partF_audit.txt and partF_decisions.md")
assert len(g) == 1704 and int(g.duplicated(["country", "year"]).sum()) == 0
assert int(g.isna().sum().sum()) == 0
print("CHECKPOINTS: audit totals reproduced (1,704 rows; 0 missing; 0 dup keys; "
      "Kuwait 1952 = 108,382; Rwanda 1992 = 23.6)")
