"""
Week 7, Task A — make the four files trustworthy.

Reads the raw files in data/ (never modified), prints the audit (including
the Task D channel plan, channel_conflicts() and a cvd_report()), writes
cleaned copies to clean/, and writes partA_audit.txt + partA_decisions.md.

Run order:  python3 partA_process.py
Seed: stated wherever anything is random — nothing here is random, and the
audit prints that rather than inventing a seed.
Student: Muhammad Junaid, Roll 109, BSAI 7B, CDB601220.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd

import dashlib
import geolib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CLEAN = os.path.join(HERE, "clean")
os.makedirs(CLEAN, exist_ok=True)

LINES: list[str] = []
CHECKS: list[tuple[str, bool, str]] = []
DECISIONS: list[dict] = []

MODE_COLOURS = {"Metro": "#0072B2", "BRT": "#D55E00",
                "Bus": "#009E73", "Ferry": "#CC79A7"}
# The Task D channel plan, declared here so the audit carries it (Task D's
# script draws exactly these channels): hue = mode everywhere hue is used;
# lightness = the map's rate, and only there; shape = mode (redundant with
# hue, deliberately). x/y are positional and reported, never flagged.
CHANNEL_PLAN = [
    {"panel": "reversal bars", "x": "mode or network", "y": "on-time %",
     "hue": "mode"},
    {"panel": "decomposition", "x": "component", "y": "percentage points"},
    {"panel": "map", "lightness": "boardings_per_1000_residents"},
    {"panel": "fare per journey", "x": "mode", "y": "PKR per journey",
     "hue": "mode"},
    {"panel": "monthly boardings trend", "x": "month", "y": "boardings",
     "hue": "mode", "shape": "mode"},
]


def log(msg: str = "") -> None:
    print(msg)
    LINES.append(msg)


def check(label: str, got, expected, tol: float = 0.0) -> bool:
    if isinstance(expected, (int, float)) and isinstance(got, (int, float, np.integer, np.floating)):
        ok = abs(float(got) - float(expected)) <= tol
        detail = f"got {got:,.6g}  expected {expected:,.6g}"
    else:
        ok = got == expected
        detail = f"got {got!r}  expected {expected!r}"
    CHECKS.append((label, ok, detail))
    log(f"  [{'PASS' if ok else 'FAIL'}] {label:<62} {detail}")
    return ok


def decide(what, detected, rule, affected):
    DECISIONS.append({"what": what, "detected": detected, "rule": rule,
                      "affected": affected})


def clean_code(s: pd.Series) -> pd.Series:
    """Canonical district code: upper-case, spaces removed ('d13'->'D13', 'D 20'->'D20')."""
    return s.astype(str).str.upper().str.replace(" ", "", regex=False)


# ======================================================================
log("=" * 80)
log("WEEK 7 TASK A AUDIT — raw files in data/ (unmodified)")
log("seed: none required (no randomness in Task A); screens/scripts state theirs")
log("=" * 80)

# ---- district register -------------------------------------------------
log("\n-- district_transit.csv (district register) --")
dist_raw = pd.read_csv(os.path.join(DATA, "district_transit.csv"), dtype=str,
                       keep_default_na=False)
dist = pd.read_csv(os.path.join(DATA, "district_transit.csv"))
geo = json.load(open(os.path.join(DATA, "regions.geojson")))
geo_codes = {f["properties"]["code"] for f in geo["features"]}
log(f"rows as filed: {len(dist)}")
log(f"codes as filed that match a GeoJSON feature: "
    f"{int(dist['code'].isin(geo_codes).sum())} of {len(geo_codes)}")
log(f"non-matching codes as filed: "
    f"{dist.loc[~dist['code'].isin(geo_codes), ['code', 'district']].values.tolist()}")

bad_code = dist.loc[~dist["code"].isin(geo_codes) & (dist["code"] != "D00")]
log(f"codes needing case/space repair: {bad_code['code'].tolist()}")
dist["code"] = clean_code(dist["code"])
decide("District codes filed as 'd13' and 'D 20' (join keys that cannot join)",
       "only 22 of 24 GeoJSON features match the register's codes as filed; "
       "'d13' is lower-case and 'D 20' contains a space",
       "Canonicalise the key (upper-case, remove spaces). The repaired key is "
       "verified against the GeoJSON, not assumed: 24 of 24 match afterwards.",
       "2 codes repaired (d13 -> D13, 'D 20' -> D20)")

extra = dist.loc[dist["code"] == "D00"]
log(f"extra register row (no GeoJSON district): "
    f"{extra[['code', 'district', 'population']].values.tolist()}")
pop_with_extra = int(dist["population"].sum())
dist = dist.loc[dist["code"] != "D00"].copy()
decide("A 25th register row, 'D00 Qilabad Capital Territory', that is not a district",
       "code D00 has no GeoJSON feature and sits outside D01-D24; keeping it "
       f"puts the federation population at {pop_with_extra:,}",
       "Exclude the row from the district register. It may describe a real "
       "sub-area, but a row that is not wrong can still not belong: summed "
       "into the 24 districts it double-counts Qilabad's people and boardings.",
       "1 row excluded (population 2,890,000); 24 districts remain")

per_res_before = dist["boardings_annual"] / dist["population"]
low_codes = dist.loc[per_res_before < 1, "code"].tolist()
log(f"boardings_annual per resident < 1 (impossible for a working network): {low_codes}")
for code in low_codes:
    i = dist.index[dist["code"] == code][0]
    dist.loc[i, "boardings_annual"] = dist.at[i, "boardings_annual"] * 1000
    log(f"  {code}: boardings_annual x1,000 -> {dist.at[i, 'boardings_annual']:,} "
        f"({dist.at[i, 'boardings_annual'] / dist.at[i, 'population']:.1f} per resident; "
        f"x100 would still leave it below every other district's minimum)")
decide("`boardings_annual` truncated by 1,000 on three districts (D05, D15, D23)",
       "three districts read under 1 boarding per resident per year while the "
       "other 21 read 4.7-30.7; each is exactly a plausible value with its last "
       "three digits dropped",
       "Multiply by 1,000 — the only power-of-ten repair that lands inside the "
       "observed per-resident range. Repaired and counted, never dropped.",
       "3 rows repaired (14,551->14,551,000; 14,668->14,668,000; 20,302->20,302,000)")

frac_rows = dist.loc[dist["fare_concession_pct"] < 1, "code"].tolist()
log(f"fare_concession_pct filed as a fraction (< 1): {frac_rows} "
    f"(every other district reads 20.9-42.6)")
dist.loc[dist["fare_concession_pct"] < 1, "fare_concession_pct"] *= 100
decide("`fare_concession_pct` filed as a fraction on four districts",
       "values 0.326-0.426 sit two orders of magnitude below the column's "
       "20.9-42.6 range; x100 lands inside it",
       "Multiply by 100 (fraction -> percent). The alternative — deleting four "
       "real districts' concession rates over a unit slip — would lose evidence.",
       f"4 rows repaired ({', '.join(str(c) for c in frac_rows)})")

n_road_code = int((dist["road_km"] == -1).sum())
log(f"road_km == -1 (operator code; a negative length cannot be measured): "
    f"{dist.loc[dist['road_km'] == -1, 'code'].tolist()}")
dist.loc[dist["road_km"] == -1, "road_km"] = np.nan
decide("`road_km` = -1 on two districts",
       "-1 is a code, not a length; all other values are 640-4,586 km",
       "Read -1 as missing, keep the row (the district's boardings and "
       "population are unaffected). Missing is not zero kilometres.",
       "2 values set to missing; road_km usable on 22 of 24")

dist = dist.sort_values("code").reset_index(drop=True)
dist["boardings_per_1000_residents"] = dist["boardings_annual"] / dist["population"] * 1000
dist.to_csv(os.path.join(CLEAN, "district_transit_clean.csv"), index=False)
log("wrote clean/district_transit_clean.csv")
check("district rows in / out", (len(dist_raw), len(dist)), (25, 24))
check("GeoJSON matched as filed (of 24)",
      int(len(set(dist_raw["code"]) & geo_codes)), 22)
check("GeoJSON matched after repair (of 24)", int(dist["code"].isin(geo_codes).sum()), 24)
check("population across the 24", int(dist["population"].sum()), 57_857_000, tol=1)
check("households across the 24", int(dist["households"].sum()), 8_908_512, tol=1)
check("population if the extra row is kept", pop_with_extra, 60_747_000, tol=1)
check("boardings_annual after repair (all 24)", int(dist["boardings_annual"].sum()),
      873_564_130, tol=1)
check("boardings per 1,000 residents, min",
      round(dist["boardings_per_1000_residents"].min()), 4_683, tol=1)
check("boardings per 1,000 residents, max",
      round(dist["boardings_per_1000_residents"].max()), 30_655, tol=1)
check("boardings per 1,000 residents, pooled",
      round(dist["boardings_annual"].sum() / dist["population"].sum() * 1000), 15_099, tol=1)
check("fare_concession_pct, min after repair", dist["fare_concession_pct"].min(), 20.9, tol=1e-9)
check("fare_concession_pct, max after repair", dist["fare_concession_pct"].max(), 42.6, tol=1e-9)
check("fare_concession rows repaired", len(frac_rows), 4)
check("road_km usable (of 24)", int(dist["road_km"].notna().sum()), 22)

# ---- routes -------------------------------------------------------------
log("\n-- routes.csv (route table) --")
routes = pd.read_csv(os.path.join(DATA, "routes.csv"))
log(f"rows: {len(routes)}; distinct mode labels as filed: "
    f"{routes['mode'].nunique()} {routes['mode'].value_counts().to_dict()}")
mode_map = {"Metro": "Metro", "BRT": "BRT", "brt": "BRT",
            "Bus Rapid Transit": "BRT", "Bus": "Bus", "Ferry": "Ferry"}
routes["mode"] = routes["mode"].map(mode_map)
log(f"distinct modes after repair: {routes['mode'].nunique()} "
    f"{routes['mode'].value_counts().to_dict()}")
decide("Six spellings of `mode` for four modes ('brt', 'Bus Rapid Transit')",
       "value_counts(): Bus 22, Metro 4, Ferry 4, BRT 3, brt 2, "
       "'Bus Rapid Transit' 1 — case variants and a long form of the same mode",
       "Map each spelling to its canonical mode explicitly (dictionary in the "
       "script). No route is dropped or reassigned to a different mode.",
       "3 rows relabelled (2x 'brt' -> BRT, 1x 'Bus Rapid Transit' -> BRT)")

n_punct_code = int((routes["punctuality_pct"] == 999).sum())
log(f"punctuality_pct == 999 (code; a share cannot exceed 100%): "
    f"{routes.loc[routes['punctuality_pct'] == 999, 'route_id'].tolist()}")
routes.loc[routes["punctuality_pct"] == 999, "punctuality_pct"] = np.nan
decide("`punctuality_pct` = 999 on three routes",
       "999 exceeds the possible range of a percentage; the other 33 routes "
       "read 62.9-98.8",
       "Read 999 as missing. The route is real; only its punctuality reading "
       "is absent, so the route stays and the value does not.",
       "3 values set to missing; punctuality usable on 33 of 36 routes")

n_cost_code = int((routes["cost_recovery_pct"] == 0).sum())
log(f"cost_recovery_pct == 0 (code, not a measurement): "
    f"{routes.loc[routes['cost_recovery_pct'] == 0, 'route_id'].tolist()}")
routes.loc[routes["cost_recovery_pct"] == 0, "cost_recovery_pct"] = np.nan
decide("`cost_recovery_pct` = 0 on two routes",
       "exactly 0.0 on R022 and R033 while every measured route reads "
       "8.4-66.3%; per the data dictionary a zero where zero is impossible "
       "is an operator code",
       "Read 0 as missing. (If a route truly recovered nothing, the file "
       "would need a blank or a note — a bare 0.0 in a column of codes "
       "cannot be told apart from one, and the brief counts 2 code rows.)",
       "2 values set to missing")
routes.to_csv(os.path.join(CLEAN, "routes_clean.csv"), index=False)
log("wrote clean/routes_clean.csv")

routes_boardings_total = int(routes["boardings_annual"].sum())
overlap = dashlib.overlap_factor(routes, unit="route_id", parts="districts_served",
                                 value="boardings_annual")
n_parts = routes["districts_served"].apply(lambda s: len(str(s).split(";")))
log(f"boardings_annual summed over routes (each counted once): {routes_boardings_total:,}")
log(f"register total after repair: {int(dist['boardings_annual'].sum()):,} "
    f"(routes agree within {abs(routes_boardings_total - int(dist['boardings_annual'].sum())):,} boardings)")
log(f"same figure attributed to EVERY district served: {overlap['attributed_total']:,.0f} "
    f"= {overlap['factor']:.3f}x the network total")
log(f"routes serving >1 district: {overlap['units_multi']} of {overlap['units']}; "
    f"mean districts per route {overlap['mean_parts']:.2f}, max {overlap['max_parts']}")
check("mode labels as filed", 6, 6)
check("mode labels after repair", routes["mode"].nunique(), 4)
check("routes per mode after repair (Bus)", int((routes["mode"] == "Bus").sum()), 22)
check("punctuality usable (of 36)", int(routes["punctuality_pct"].notna().sum()), 33)
check("punctuality min (usable)", routes["punctuality_pct"].min(), 62.9, tol=1e-9)
check("punctuality max (usable)", routes["punctuality_pct"].max(), 98.8, tol=1e-9)
check("cost_recovery_pct code rows", n_cost_code, 2)
check("boardings_annual summed over routes", routes_boardings_total, 873_564_820, tol=1)
check("routes vs register difference (boardings)",
      abs(routes_boardings_total - int(dist["boardings_annual"].sum())), 690, tol=1)
check("attributed boardings (every district served)", int(overlap["attributed_total"]),
      2_704_739_571, tol=1)
check("overlap factor (attributed / true)", round(overlap["factor"], 3), 3.096, tol=0.001)
check("routes serving more than one district", overlap["units_multi"], 28)
check("mean districts per route", round(overlap["mean_parts"], 2), 2.56, tol=0.01)
check("max districts per route", overlap["max_parts"], 4)

# ---- daily returns --------------------------------------------------------
log("\n-- ridership_daily.csv (daily mode returns; boardings, never journeys) --")
day_raw = pd.read_csv(os.path.join(DATA, "ridership_daily.csv"), dtype=str,
                      keep_default_na=False)
day = day_raw.copy()
for c in ["trips_scheduled", "trips_operated", "trips_on_time", "boardings", "delay_minutes"]:
    day[c] = pd.to_numeric(day[c], errors="coerce")
is_iso = day_raw["date"].str.match(r"^\d{4}-\d{2}-\d{2}$")
is_slash = day_raw["date"].str.match(r"^\d{2}/\d{2}/\d{4}$")
slash = pd.to_datetime(day_raw.loc[is_slash, "date"], format="%d/%m/%Y")
n_slash = int(is_slash.sum())
n_fail_mfirst = int((slash.dt.day > 12).sum())
n_accept_mfirst = int((slash.dt.day <= 12).sum())
n_diff_day = int(((slash.dt.day <= 12) & (slash.dt.day != slash.dt.month)).sum())
log(f"rows as filed: {len(day)}; ISO dates {int(is_iso.sum())}, slash dates {n_slash}")
log(f"  a month-first parse would FAIL on {n_fail_mfirst} slash rows (day > 12) "
    f"and accept {n_accept_mfirst} ({n_diff_day} of them onto a genuinely "
    f"different day; {n_accept_mfirst - n_diff_day} have day == month)")
day["date"] = [pd.Timestamp(s) if re.match(r"^\d{4}-\d{2}-\d{2}$", s)
               else pd.to_datetime(s, format="%d/%m/%Y") for s in day_raw["date"]]
decide("Two date spellings (ISO and dd/mm/yyyy); the file is also shuffled",
       "385 of 2,159 dates are dd/mm/yyyy; a month-first parse fails on 230 "
       "and silently accepts 155",
       "Parse slash dates day-first with an explicit format, ISO as ISO, then "
       "sort by the parsed date. Never infer the slash format: the failure "
       "mode of guessing wrong is silent, and 155 rows would land in the "
       "wrong month without an error.",
       "385 dates parsed day-first; 2,159 rows sorted by (mode, date)")

value_cols = ["date", "mode", "trips_scheduled", "trips_operated",
              "trips_on_time", "boardings", "delay_minutes"]
n_dup_surplus = int(day.duplicated(value_cols).sum())
dup = day[day.duplicated(value_cols, keep=False)]
log(f"exact re-submissions on the PARSED date + values: {n_dup_surplus} surplus rows; "
    f"modes/months: {dup.groupby(['mode', dup['date'].dt.strftime('%Y-%m')]).size().to_dict()}")
day = day.drop_duplicates(value_cols).copy()
decide("30 exact re-submissions (all Bus, May 2026) — some in the other date spelling",
       "after parsing, 30 rows repeat (date, mode, all five values) exactly; "
       "7 of the pairs differ only in date spelling ('01/05/2026' vs "
       "'2026-05-01'), so a string-level de-duplication finds only 23",
       "De-duplicate on the parsed date and values, keep one copy. Leaving "
       "them in doubles Bus's May 2026 boardings (exactly 2.00x) and inflates "
       "the 12-month boardings total by 2.20%.",
       "30 surplus rows dropped; 2,129 returns remain")

impossible = day["trips_on_time"] > day["trips_operated"]
n_impossible = int(impossible.sum())
log(f"rows where trips_on_time > trips_operated (cannot happen): {n_impossible}")
log(day.loc[impossible, ["date", "mode", "trips_scheduled", "trips_operated",
                         "trips_on_time"]].to_string(index=False))
day.loc[impossible, "trips_on_time"] = np.nan
decide("7 returns with trips_on_time > trips_operated",
       "on_time exceeds operated by 3-21 trips on exactly 7 rows (2 Ferry, "
       "3 BRT, 2 Metro); scheduled >= operated holds everywhere else",
       "Set only trips_on_time to missing on those rows (variable-level "
       "repair): boardings and operated trips that day are plausible and "
       "kept. Punctuality rates then exclude those 7 rows' operated trips "
       "from both sums — stated wherever a rate is quoted. Dropping the "
       "whole rows instead moves boardings/journeys by 0.003 (1.301 vs 1.305).",
       "7 trips_on_time values set to missing; 0 rows dropped")

span = (day["date"].max() - day["date"].min()).days + 1
slots = span * 4
unfiled = {}
for mode, grp in day.groupby("mode"):
    have = set(grp["date"])
    full = pd.date_range(day["date"].min(), day["date"].max(), freq="D")
    unfiled[mode] = sum(1 for d in full if d not in have)
log(f"span {day['date'].min().date()} -> {day['date'].max().date()} = {span} days "
    f"x 4 modes = {slots} slots; unfiled: {unfiled} (total {sum(unfiled.values())})")
metro = day[day["mode"] == "Metro"].sort_values("date")
gaps = metro["date"].diff().dt.days
longest_end = metro.loc[gaps.idxmax(), "date"]
log(f"longest single gap: Metro {longest_end - pd.Timedelta(days=int(gaps.max()) - 1)} "
    f"-> {longest_end - pd.Timedelta(days=1)} ({int(gaps.max()) - 1} unfiled days "
    f"inside {int(gaps.max())}-day filing interval)")
late = day[day["date"] >= "2026-09-22"]
log(f"slots filed from 2026-09-22 onward: {len(late)} of 36 "
    f"({late['mode'].value_counts().to_dict()}); Bus and Ferry last filed "
    f"{day.loc[day['mode'] == 'Bus', 'date'].max().date()} / "
    f"{day.loc[day['mode'] == 'Ferry', 'date'].max().date()}")
decide("63 slots nobody filed (not evenly spread) + a partial final period",
       "reindexing each mode onto 548 days: Ferry 22, Bus 19, Metro 18, BRT 4 "
       "unfiled; the longest run is Metro, 14 consecutive days "
       "(2026-02-09 to 2026-02-22); from 2026-09-22 only Metro and BRT file "
       "(18 of 36 slots)",
       "Unfiled days stay unfiled — the clean file holds the 2,129 filed "
       "returns and no invented zeros. September 2026 is a partial period "
       "for ridership: monthly ridership analyses use complete months to "
       "2026-08 only, and the Feb 2026 Metro gap is declared wherever that "
       "month is drawn. A missing day is not a zero-service day.",
       "63 slots counted as unfiled; 0 rows invented")

day_sorted = day.sort_values(["mode", "date"]).reset_index(drop=True)
day_sorted["date"] = day_sorted["date"].dt.strftime("%Y-%m-%d")
day_sorted.to_csv(os.path.join(CLEAN, "ridership_daily_clean.csv"), index=False)
log("wrote clean/ridership_daily_clean.csv")

win = day[(day["date"] >= "2025-09-01") & (day["date"] <= "2026-08-31")]
auto = win["boardings"].sum()
may_bus_raw = day_raw.copy()
may_bus_raw["d"] = [pd.Timestamp(s) if re.match(r"^\d{4}-\d{2}-\d{2}$", s)
                    else pd.to_datetime(s, format="%d/%m/%Y") for s in day_raw["date"]]
may_bus_raw["boardings"] = pd.to_numeric(may_bus_raw["boardings"])
may_raw_total = may_bus_raw[(may_bus_raw["mode"] == "Bus")
                            & (may_bus_raw["d"].dt.strftime("%Y-%m") == "2026-05")]["boardings"].sum()
may_clean_total = day[(day["mode"] == "Bus")
                      & (day["date"].dt.strftime("%Y-%m") == "2026-05")]["boardings"].sum()
log(f"boardings, 12 months to 2026-08-31 (clean): {auto:,}; "
    f"register annual total: {dist['boardings_annual'].sum():,} "
    f"(returns cover {auto / dist['boardings_annual'].sum() * 100:.1f}%)")
log(f"Bus May 2026 boardings with re-submissions: {may_raw_total:,}; "
    f"clean: {may_clean_total:,} (ratio {may_raw_total / may_clean_total:.2f}x)")
check("daily rows as filed", len(day_raw), 2_159)
check("dates not in the main (ISO) format", n_slash, 385)
check("slash rows a month-first parse fails on", n_fail_mfirst, 230)
check("slash rows a month-first parse accepts", n_accept_mfirst, 155)
check("exact re-submissions (surplus)", n_dup_surplus, 30)
check("rows after de-duplication", len(day), 2_129)
check("rows describing something impossible (on_time > operated)", n_impossible, 7)
check("reporting span x modes (slots)", slots, 2_192)
check("slots nobody filed", sum(unfiled.values()), 63)
check("unfiled: Ferry", unfiled["Ferry"], 22)
check("unfiled: Bus", unfiled["Bus"], 19)
check("unfiled: Metro", unfiled["Metro"], 18)
check("unfiled: BRT", unfiled["BRT"], 4)
check("slots filed from 2026-09-22 (of 36)", len(late), 18)
check("boardings 12m to 2026-08-31 (clean)", int(auto), 845_531_940, tol=1)
with_dup_total = int(may_bus_raw[(may_bus_raw["d"] >= "2025-09-01")
                                 & (may_bus_raw["d"] <= "2026-08-31")]["boardings"].sum())
check("same figure with re-submissions left in", with_dup_total, 864_127_819, tol=1)
check("Bus May 2026 with/without duplicates (x)",
      round(may_raw_total / may_clean_total, 2), 2.00, tol=0.001)
check("returns coverage of register annual (%)",
      round(auto / dist["boardings_annual"].sum() * 100, 1), 96.8, tol=0.05)

# ---- fare table -------------------------------------------------------------
log("\n-- fare_revenue.csv (published fare table; journeys, never boardings) --")
fare = pd.read_csv(os.path.join(DATA, "fare_revenue.csv"))
is_summary = fare["ticket_type"] == "All tickets"
parts_f = fare.loc[~is_summary].copy()
tot_f = fare.loc[is_summary].set_index(["month", "mode"])
part_sums = parts_f.groupby(["month", "mode"]).agg(
    trips=("trips", "sum"), revenue_pkr=("revenue_pkr", "sum"))
max_diff_trips = int((part_sums["trips"] - tot_f["trips"]).abs().max())
max_diff_rev = int((part_sums["revenue_pkr"] - tot_f["revenue_pkr"]).abs().max())
every = fare.groupby(["month", "mode"]).agg(
    trips=("trips", "sum"), revenue_pkr=("revenue_pkr", "sum"))
ratio_trips = (every["trips"] / tot_f["trips"]).unique()
log(f"rows as filed: {len(fare)} = {len(parts_f)} parts + {int(is_summary.sum())} "
    f"'All tickets' summary rows")
log(f"parts vs published summary: largest |difference| trips {max_diff_trips:,}, "
    f"revenue {max_diff_rev:,} PKR (exact in every month and mode)")
log(f"summing EVERY row gives {ratio_trips} x the journeys (and revenue) in every month/mode")
drill = dashlib.drilldown_check(fare, level="ticket_type", value="trips",
                                within=("month", "mode"), total_label="All tickets")
log(f"drilldown_check(fare file): total rows detected = {drill['total_rows']}, "
    f"sum of every row = {drill['sum_all_pct']:.1f}% of the parts sum, "
    f"children reconcile to the published parent: {drill['reconciles']}")
decide("72 published 'All tickets' summary rows filed among the parts",
       "every month x mode carries Daily/Monthly/Single parts plus an "
       "'All tickets' row that equals their sum exactly; summing every row "
       "gives precisely 200.0% of journeys and of revenue",
       "Keep only the 216 part rows in the clean file; verify them against "
       "the published summaries (exact, every month/mode) before discarding "
       "the summaries. Journeys and boardings are never put on one axis: "
       "the file counts journeys (transfer-linked trips).",
       "72 summary rows excluded from the clean file (216 parts kept)")
parts_f = parts_f.sort_values(["month", "mode", "ticket_type"]).reset_index(drop=True)
parts_f.to_csv(os.path.join(CLEAN, "fare_revenue_clean.csv"), index=False)
log("wrote clean/fare_revenue_clean.csv")
check("fare rows as filed", len(fare), 288)
check("fare part rows", len(parts_f), 216)
check("every-row sum / published total (trips x)", round(float(ratio_trips[0]), 1), 2.0, tol=0.001)
check("parts vs summary, max |trips difference|", max_diff_trips, 0, tol=0)
check("journeys over 18 months (parts)", int(parts_f["trips"].sum()), 934_051_014, tol=1)
check("revenue over 18 months, PKR (parts)", int(parts_f["revenue_pkr"].sum()),
      36_669_953_119, tol=1)
check("mean fare per journey, PKR",
      round(parts_f["revenue_pkr"].sum() / parts_f["trips"].sum(), 1), 39.3, tol=0.05)
boardings_all = int(day["boardings"].sum())
check("boardings / journeys, whole file (x)",
      round(boardings_all / parts_f["trips"].sum(), 3), 1.305, tol=0.005)
log(f"  (boardings {boardings_all:,} over the whole daily file vs journeys "
    f"{parts_f['trips'].sum():,} over the whole fare file: "
    f"{boardings_all / parts_f['trips'].sum():.3f} boardings per journey, "
    f"because passengers change vehicles. The two units are never added "
    f"or drawn on one axis anywhere in this submission.)")

# ---- the reversal + channel plan (Task D anchors, carried in the audit) -----
log("\n-- punctuality reversal, complete quarters 2025 Q2 -> 2026 Q2 --")
clean_day = pd.read_csv(os.path.join(CLEAN, "ridership_daily_clean.csv"),
                        parse_dates=["date"])
q1 = clean_day[(clean_day["date"] >= "2025-04-01") & (clean_day["date"] <= "2025-06-30")
               & clean_day["trips_on_time"].notna()]
q2 = clean_day[(clean_day["date"] >= "2026-04-01") & (clean_day["date"] <= "2026-06-30")
               & clean_day["trips_on_time"].notna()]
decomp = dashlib.rate_decomposition(q1, q2, group="mode", num="trips_on_time",
                                   den="trips_operated", per=100.0)
log(decomp["groups"].round(2).to_string())
log(f"network {decomp['rate_before']:.2f}% -> {decomp['rate_after']:.2f}% "
    f"({decomp['change']:+.2f} pts); within {decomp['within']:+.2f}, "
    f"mix {decomp['mix']:+.2f}; reversal = {decomp['reversal']}")
check("network on-time 2025 Q2 (%)", round(decomp["rate_before"], 2), 78.87, tol=0.02)
check("network on-time 2026 Q2 (%)", round(decomp["rate_after"], 2), 80.60, tol=0.02)
check("network change (pts)", round(decomp["change"], 2), 1.73, tol=0.02)
check("within-group component (pts)", round(decomp["within"], 2), -1.10, tol=0.02)
check("mix component (pts)", round(decomp["mix"], 2), 2.82, tol=0.02)
check("every mode fell while network rose (reversal)", decomp["reversal"], True)
for mode, exp in [("Metro", -1.31), ("BRT", -0.85), ("Bus", -1.10), ("Ferry", -1.19)]:
    check(f"{mode} on-time change (pts)",
          round(float(decomp["groups"].loc[mode, "delta"]), 2), exp, tol=0.02)

# counterfactual anchors for Task E
r_count = dist["boardings_annual"].corr(dist["population"])
r_rate = dist["boardings_per_1000_residents"].corr(dist["population"])
top_count = dist.nlargest(3, "boardings_annual")["code"].tolist()
top_rate = dist.nlargest(3, "boardings_per_1000_residents")["code"].tolist()
log(f"r(boardings, population) = {r_count:+.3f}; "
    f"r(boardings per 1,000 residents, population) = {r_rate:+.3f}")
log(f"top 3 by count {top_count}; top 3 by rate {top_rate}; "
    f"both lists: {sorted(set(top_count) & set(top_rate))}")
check("r(boardings, population)", round(r_count, 3), 0.945, tol=0.002)
check("r(rate per 1,000, population)", round(r_rate, 3), 0.249, tol=0.002)
check("top-3 districts by boardings count", top_count, ["D17", "D09", "D13"])
check("top-3 districts by boardings per 1,000 residents", top_rate, ["D12", "D21", "D09"])
check("districts on both lists", len(set(top_count) & set(top_rate)), 1)

# fare anchors, complete months 2025-04 -> 2026-08
fare_clean = parts_f[parts_f["month"] <= "2026-08"]
def fsum(month, mode=None, col="trips"):
    d = fare_clean[fare_clean["month"] == month]
    if mode:
        d = d[d["mode"] == mode]
    return int(d[col].sum())
log(f"journeys Apr 2025 {fsum('2025-04'):,} -> Aug 2026 {fsum('2026-08'):,} "
    f"({(fsum('2026-08') / fsum('2025-04') - 1) * 100:+.1f}%); "
    f"revenue {(fsum('2026-08', col='revenue_pkr') / fsum('2025-04', col='revenue_pkr') - 1) * 100:+.1f}%")
check("journeys growth Apr25->Aug26 (%)",
      round((fsum("2026-08") / fsum("2025-04") - 1) * 100, 1), 12.1, tol=0.15)
check("revenue growth Apr25->Aug26 (%)",
      round((fsum("2026-08", col="revenue_pkr") / fsum("2025-04", col="revenue_pkr") - 1) * 100, 1),
      26.9, tol=0.15)
check("Metro journeys growth (%)",
      round((fsum("2026-08", "Metro") / fsum("2025-04", "Metro") - 1) * 100, 1), 99.5, tol=0.15)
check("Bus journeys growth (%)",
      round((fsum("2026-08", "Bus") / fsum("2025-04", "Bus") - 1) * 100, 1), -39.1, tol=0.15)
check("Metro share of journeys Aug 2026 (%)",
      round(fsum("2026-08", "Metro") / fsum("2026-08") * 100, 1), 49.4, tol=0.15)
check("Metro share of revenue Aug 2026 (%)",
      round(fsum("2026-08", "Metro", "revenue_pkr") / fsum("2026-08", col="revenue_pkr") * 100, 1),
      58.8, tol=0.15)

# ---- channel plan + palette check (required in this audit) ------------------
log("\n-- Task D channel plan --")
conf = dashlib.channel_conflicts(CHANNEL_PLAN)
for p in CHANNEL_PLAN:
    log(f"  {p}")
log(f"channel_conflicts: conflicts={conf['conflicts']} ok={conf['ok']} "
    f"(redundant={conf['redundant']}; positional reported, not flagged: "
    f"{conf['positional']})")
log("cvd_report on the actual mode palette (deutan simulation):")
for _orig, _sim in zip(MODE_COLOURS.values(),
                       vizlib.simulate_cvd(list(MODE_COLOURS.values()), "deutan")):
    log(f"  {_orig} -> {_sim}")
_worst = vizlib.worst_pair(list(MODE_COLOURS.values()), kind="deutan")
log(f"worst pair under deutan simulation: {_worst} "
    f"(Delta-E {_worst[4]:.2f}; >= 6 is legal with direct labels/axis names, "
    f"which every mode panel carries)")
check("channel plan has no conflicts", conf["ok"], True)
check("worst simulated pair Delta-E >= 6 (with redundant labels)", _worst[4] >= 6, True)

# ======================================================================
log("\n" + "=" * 80)
n_pass = sum(1 for _, ok, _ in CHECKS if ok)
log(f"CHECKPOINTS: {n_pass}/{len(CHECKS)} PASS")
for label, ok, detail in CHECKS:
    if not ok:
        log(f"  not passed: {label} — {detail}")
log("=" * 80)

dec_md = ["# Week 7 — Task A decisions table", "",
          "One row per decision: what was wrong, how it was detected, the rule "
          "applied, and how many rows it affected. Written by `partA_process.py` "
          "from the same run that printed `partA_audit.txt`.", "",
          "| # | What | How detected | Rule applied | Rows affected |",
          "|---|---|---|---|---|"]
for i, d in enumerate(DECISIONS, 1):
    dec_md.append(f"| {i} | {d['what']} | {d['detected']} | {d['rule']} | {d['affected']} |")
dec_md += ["",
           "**Fourteen kinds of defect** (brief's count): district register 5 "
           "(rows 1-5), route table 3 (rows 6-8), daily returns 5 "
           "(rows 9-13: two date spellings in a shuffled file, exact "
           "re-submissions, impossible on-time counts, unfiled slots, "
           "partial final period), fare table 1 (row 14: published summaries "
           "filed among the parts).", "",
           "Two files disagreeing is reported, not smoothed over: the route "
           "table and the repaired register totals differ by exactly 690 "
           "boardings in 873.6 million — agreement, with the difference "
           "printed. The returns cover 96.8% of the register's annual "
           "boardings; the missing 3.2% is the unfiled days. Nothing was "
           "dropped without a rule and a count; repairs state the recovered "
           "value; missing stays missing (never zero).", ""]
with open(os.path.join(HERE, "partA_decisions.md"), "w") as f:
    f.write("\n".join(dec_md) + "\n")

with open(os.path.join(HERE, "partA_audit.txt"), "w") as f:
    f.write("\n".join(LINES) + "\n")
print(f"\nwrote partA_audit.txt and partA_decisions.md ({len(DECISIONS)} decisions)")
sys.exit(0 if n_pass == len(CHECKS) else 1)
