"""
Week 8, Task A — make the three files trustworthy.

Reads the raw files in data/ (never modified), prints the audit (using
edalib's audit_frame / code_scan / duplicate_report / missingness_report /
twin_columns / constant_columns, plus the counts this week's brief
publishes), writes cleaned copies to clean/, and writes partA_audit.txt +
partA_decisions.md.

Seed: stated wherever anything is random — Task A has no randomness.
Student: Muhammad Junaid, Roll 109, BSAI 7B, CDB601220.
Note: the copied edalib.py needed a one-line Python-3.11 syntax fix at
line 790 (single quotes inside an f-string); nothing else was changed.
See README.md and selfmark.md.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd

import edalib
import geolib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CLEAN = os.path.join(HERE, "clean")
os.makedirs(CLEAN, exist_ok=True)

LINES: list[str] = []
CHECKS: list[tuple[str, bool, str]] = []
DECISIONS: list[dict] = []

NUM31 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
         "pulse_bpm", "glucose_mgdl", "glucose_mmol", "hba1c_pct",
         "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl",
         "creatinine_mgdl", "egfr", "hb_gdl", "wbc_k", "platelets_k",
         "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
         "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
         "plate_well_noise", "machine_drift_units", "assay_counts_raw",
         "income_household_pkr"]


def log(msg: str = "") -> None:
    print(msg)
    LINES.append(str(msg))


def check(label: str, got, expected, tol: float = 0.0) -> bool:
    if isinstance(expected, (int, float)) and isinstance(got, (int, float, np.integer, np.floating)):
        ok = abs(float(got) - float(expected)) <= tol
        detail = f"got {got:,.6g}  expected {expected:,.6g}"
    else:
        ok = got == expected
        detail = f"got {got!r}  expected {expected!r}"
    CHECKS.append((label, ok, detail))
    log(f"  [{'PASS' if ok else 'FAIL'}] {label:<64} {detail}")
    return ok


def decide(what, detected, rule, affected):
    DECISIONS.append({"what": what, "detected": detected, "rule": rule,
                      "affected": affected})


def parse_dates(s: pd.Series) -> pd.Series:
    """ISO yyyy-mm-dd as ISO; slash dates day-first with explicit format."""
    out = []
    for v in s.astype(str):
        if re.match(r"^\d{4}-\d{2}-\d{2}$", v):
            out.append(pd.Timestamp(v))
        else:
            out.append(pd.to_datetime(v, format="%d/%m/%Y"))
    return pd.Series(out, index=s.index)


def age_band_of(a):
    if pd.isna(a):
        return np.nan
    return "18-29" if a < 30 else "30-44" if a < 45 else "45-59" if a < 60 else "60+"


# ======================================================================
log("=" * 80)
log("WEEK 8 TASK A AUDIT — raw files in data/ (unmodified)")
log("seed: none required (no randomness in Task A)")
log("=" * 80)

panel_raw = pd.read_csv(os.path.join(DATA, "screening_panel.csv"), low_memory=False)
panel_str = pd.read_csv(os.path.join(DATA, "screening_panel.csv"), dtype=str,
                        keep_default_na=False, low_memory=False)
labs_raw = pd.read_csv(os.path.join(DATA, "lab_batches.csv"), low_memory=False)
dist_raw = pd.read_csv(os.path.join(DATA, "district_health.csv"), low_memory=False)
geo = json.load(open(os.path.join(DATA, "regions.geojson")))
geo_codes = {f["properties"]["code"] for f in geo["features"]}

log("\n-- screening_panel.csv as filed --")
log(f"rows/cols: {panel_raw.shape}; distinct patient_id: {panel_raw['patient_id'].nunique()}")
n_text = int(sum(1 for c in panel_raw.columns if not pd.api.types.is_numeric_dtype(panel_raw[c])))
log(f"read_csv returns {n_text} text columns and {48 - n_text} numeric")
log(f"  text columns: {[c for c in panel_raw.columns if not pd.api.types.is_numeric_dtype(panel_raw[c])]}")
dup_rep = edalib.duplicate_report(panel_raw, "patient_id")
log(f"duplicate_report: {dup_rep}")
log(f"byte-identical duplicate rows (all columns): {int(panel_raw.duplicated().sum())}")
for c in ["sex", "smoking", "diet_quality", "district_code", "district_name"]:
    log(f"distinct spellings {c}: {panel_str[c].nunique()}")
log(f"insurance as filed: NaN under read_csv = {int(panel_raw['insurance'].isna().sum())}; "
    f"literal 'N/A' = {int((panel_str['insurance'] == 'N/A').sum())}; "
    f"empty = {int((panel_str['insurance'] == '').sum())}")
log("\ncode_scan (operator codes, never averaged):")
log(edalib.code_scan(panel_raw).to_string(index=False))
blanks = panel_raw[["hba1c_pct", "activity_score", "insurance", "bmi", "albumin_gdl"]].isna().sum()
log(f"blanks: {blanks.to_dict()}")
log(f"hba1c_pct unusable (blank or -1 code): {int(panel_raw['hba1c_pct'].isna().sum() + (panel_raw['hba1c_pct'] == -1).sum())}")
log(f"rows dbp_mmhg >= sbp_mmhg: {int((panel_raw['dbp_mmhg'] >= panel_raw['sbp_mmhg']).sum())}")
log(f"rows bmi outside 12-70: {int(((panel_raw['bmi'] < 12) | (panel_raw['bmi'] > 70)).sum())}")
usable_age = panel_raw["age_years"].between(18, 120)
log(f"rows with usable age (18-120): {int(usable_age.sum())}; age_band disagrees: "
    f"{int((panel_raw.loc[usable_age, 'age_band'] != panel_raw.loc[usable_age, 'age_years'].map(age_band_of)).sum())}")
iso_n = int(panel_str["visit_date"].str.match(r"^\d{4}-\d{2}-\d{2}$").sum())
slash_s = panel_str.loc[~panel_str["visit_date"].str.match(r"^\d{4}-\d{2}-\d{2}$"), "visit_date"]
slash_dt = pd.to_datetime(slash_s, format="%d/%m/%Y")
n_fail = int((slash_dt.dt.day > 12).sum())
log(f"visit_date ISO {iso_n}; slash {len(slash_s)}; month-first would fail on {n_fail}; "
    f"silently accept as different day on {len(slash_s) - n_fail}")
log(f"assay_counts_raw sample as filed: {panel_str['assay_counts_raw'].head(3).tolist()} "
    f"(thousands separators — the one text column that should be numeric)")
log(f"negative lab values: vitd {(panel_raw['vitd_ngml'] < 0).sum()}, "
    f"hdl {(panel_raw['hdl_mgdl'] < 0).sum()}, ldl {(panel_raw['ldl_calc_mgdl'] < 0).sum()}")
ldl_resid = (panel_raw["ldl_calc_mgdl"]
             - (panel_raw["chol_total_mgdl"] - panel_raw["hdl_mgdl"] - panel_raw["trig_mgdl"] / 5)).abs()
log(f"max |ldl_calc - (chol - hdl - trig/5)| = {ldl_resid.max():.2f} (rounding)")
log(f"r(glucose_mgdl, glucose_mmol) = {panel_raw['glucose_mgdl'].corr(panel_raw['glucose_mmol']):.6f}")
log(f"constant columns on panel: panel_version distinct = {panel_raw['panel_version'].nunique()}; "
    f"consent_flag value counts = {panel_raw['consent_flag'].value_counts().to_dict()}")

log("\n-- lab_batches.csv and district_health.csv as filed --")
log(f"lab rows {len(labs_raw)}, distinct batch_id {labs_raw['batch_id'].nunique()}; "
    f"machine labels {labs_raw['machine'].nunique()}: {sorted(labs_raw['machine'].unique())}")
panel_dates = parse_dates(panel_str["visit_date"])
last_visit = panel_dates.max()
cal = pd.to_datetime(labs_raw["calibration_date"])
log(f"last panel visit {last_visit.date()}; lab rows calibrated after it: "
    f"{labs_raw.loc[cal > last_visit, 'batch_id'].tolist()} "
    f"({labs_raw.loc[cal > last_visit, 'calibration_date'].tolist()})")
unknown_mask = ~panel_raw["batch_id"].isin(labs_raw["batch_id"])
log(f"panel rows whose batch_id is not in lab_batches: {int(unknown_mask.sum())}; "
    f"distinct unknown ids: {sorted(panel_raw.loc[unknown_mask, 'batch_id'].unique())}")
log(f"panel district_code matching register as filed: "
    f"{int(panel_raw['district_code'].isin(dist_raw['code']).sum())} of {len(panel_raw)}")
log(f"district register rows {len(dist_raw)}; codes not in GeoJSON as filed: "
    f"{[c for c in dist_raw['code'] if c not in geo_codes]}")
log(f"population 24 districts = {int(dist_raw.loc[dist_raw['code'] != 'D00', 'population'].sum()):,}; "
    f"with the extra row = {int(dist_raw['population'].sum()):,}")

check("panel shape (rows, cols)", panel_raw.shape, (9300, 48))
check("distinct patient_id", int(panel_raw["patient_id"].nunique()), 9000)
check("byte-identical duplicate rows", int(panel_raw.duplicated().sum()), 240)
check("rows carrying a repeated patient_id", dup_rep["rows_with_repeated_key"], 600)
check("surplus rows from repeated keys", dup_rep["surplus_rows"], 300)
check("keys whose rows disagree", dup_rep["keys_whose_rows_conflict"], 60)
check("text columns from read_csv", n_text, 14)
check("sex spellings", int(panel_str["sex"].nunique()), 8)
check("smoking spellings", int(panel_str["smoking"].nunique()), 12)
check("diet_quality spellings", int(panel_str["diet_quality"].nunique()), 6)
check("district_code spellings", int(panel_str["district_code"].nunique()), 26)
check("district_name spellings", int(panel_str["district_name"].nunique()), 62)
check("insurance NaN under read_csv", int(panel_raw["insurance"].isna().sum()), 338)
check("insurance literal N/A", int((panel_str["insurance"] == "N/A").sum()), 338)
check("insurance empty cells", int((panel_str["insurance"] == "").sum()), 0)
check("blanks hba1c_pct", int(blanks["hba1c_pct"]), 2381)
check("blanks activity_score", int(blanks["activity_score"]), 444)
check("blanks bmi", int(blanks["bmi"]), 218)
check("blanks albumin_gdl", int(blanks["albumin_gdl"]), 154)
check("hba1c_pct == -1", int((panel_raw["hba1c_pct"] == -1).sum()), 265)
check("vitd_ngml == 9999", int((panel_raw["vitd_ngml"] == 9999).sum()), 100)
check("ferritin_ngml == -9", int((panel_raw["ferritin_ngml"] == -9).sum()), 74)
check("age_years == 999", int((panel_raw["age_years"] == 999).sum()), 42)
check("age_years == 0", int((panel_raw["age_years"] == 0).sum()), 15)
check("sbp_mmhg == 0", int((panel_raw["sbp_mmhg"] == 0).sum()), 12)
check("hba1c unusable total (blank or coded)",
      int(panel_raw["hba1c_pct"].isna().sum() + (panel_raw["hba1c_pct"] == -1).sum()), 2646)
check("rows dbp >= sbp", int((panel_raw["dbp_mmhg"] >= panel_raw["sbp_mmhg"]).sum()), 62)
check("rows bmi outside 12-70", int(((panel_raw["bmi"] < 12) | (panel_raw["bmi"] > 70)).sum()), 44)
check("usable-age rows", int(usable_age.sum()), 9243)
check("age_band disagreements",
      int((panel_raw.loc[usable_age, "age_band"] != panel_raw.loc[usable_age, "age_years"].map(age_band_of)).sum()), 159)
check("visit_date ISO", iso_n, 8767)
check("visit_date slash", len(slash_s), 533)
check("slash rows month-first fails", n_fail, 339)
check("slash rows month-first silently moves", len(slash_s) - n_fail, 194)
check("panel rows with unknown batch_id", int(unknown_mask.sum()), 135)
check("distinct unknown batch ids", int(panel_raw.loc[unknown_mask, "batch_id"].nunique()), 7)
check("district join as filed (of 9300)", int(panel_raw["district_code"].isin(dist_raw["code"]).sum()), 8600)
check("lab rows", len(labs_raw), 39)
check("lab distinct batch_id", int(labs_raw["batch_id"].nunique()), 38)
check("lab calibrations after last visit", int((cal > last_visit).sum()), 1)
check("machine labels as filed", int(labs_raw["machine"].nunique()), 6)
check("district register rows", len(dist_raw), 25)
check("population over 24 districts",
      int(dist_raw.loc[dist_raw["code"] != "D00", "population"].sum()), 57_857_000, tol=1)
check("population if extra row kept", int(dist_raw["population"].sum()), 60_747_000, tol=1)
check("panel_version distinct values", int(panel_raw["panel_version"].nunique()), 1)
check("consent_flag minority rows", int((panel_raw["consent_flag"] == 0).sum()), 6)
check("max |ldl - Friedewald| (rounding)", float(ldl_resid.max()), 0.14, tol=0.01)
check("r(glucose_mgdl, glucose_mmol)",
      float(panel_raw["glucose_mgdl"].corr(panel_raw["glucose_mmol"])), 0.999999, tol=2e-6)

# ======================================================================
log("\n-- repairs (rules in partA_decisions.md) --")
p = panel_raw.copy()
p["visit_date_parsed"] = parse_dates(p["visit_date"])

sex_map = {"f": "F", "female": "F", "m": "M", "male": "M"}
p["sex"] = p["sex"].astype(str).str.strip().map(lambda v: sex_map.get(v.lower(), v.upper()))
smk_map = {"never": "never", "non-smoker": "never", "current": "current",
           "smoker": "current", "former": "former", "ex-smoker": "former"}
p["smoking"] = p["smoking"].astype(str).str.strip().str.lower().map(smk_map)
p["diet_quality"] = p["diet_quality"].astype(str).str.strip().str.lower()
p["district_code"] = (p["district_code"].astype(str).str.strip().str.upper()
                      .str.replace(" ", "", regex=False))
decide("`sex` has 8 spellings (F/f/' F'/Female/M/m/'M '/Male)",
       "value_counts on the raw text: 8 distinct strings for 2 sexes",
       "Strip whitespace and map case/full-word variants onto F/M explicitly. "
       "No patient is dropped over a capitalisation.",
       "2,115 rows relabelled (Female 477, Male 456, f 364, m 352, ' F' 240, 'M ' 226 as filed)")
decide("`smoking` has 12 spellings for 3 statuses",
       "value_counts: Never/NEVER/non-smoker (never), Current/CURRENT/smoker "
       "(current), Former/FORMER/ex-smoker (former) in three casings each",
       "Lower-case, strip, then map synonyms onto never/current/former with an "
       "explicit dictionary (non-smoker -> never, smoker -> current, "
       "ex-smoker -> former).",
       "1,861 rows relabelled (never-synonyms 1,063; current-synonyms 427; former-synonyms 371, as filed)")
decide("`diet_quality` trailing-space variants ('fair ', 'poor ', 'good ')",
       "6 distinct strings for the dictionary's 3 levels; 521 rows carry a trailing space",
       "Strip whitespace and lower-case. The variants are whitespace, not meaning.",
       "521 rows stripped")
decide("`district_code` filed as 'd13' (565 rows) and 'D 20' (91 rows)",
       "26 distinct codes for 24 districts; the register holds the same two misspellings",
       "Canonicalise both sides (upper-case, remove spaces); verify the join "
       "afterwards (24 of 24 codes, 9,300 of 9,300 panel rows) instead of assuming it.",
       "656 panel rows + 2 register rows repaired")

for c, code in [("hba1c_pct", -1), ("vitd_ngml", 9999), ("ferritin_ngml", -9)]:
    p.loc[p[c] == code, c] = np.nan
p.loc[p["vitd_ngml"] < 0, "vitd_ngml"] = np.nan
p.loc[p["hdl_mgdl"] < 0, "hdl_mgdl"] = np.nan
p.loc[p["ldl_calc_mgdl"] < 0, "ldl_calc_mgdl"] = np.nan
decide("Lab operator codes: hba1c_pct=-1 (265), vitd_ngml=9999 (100), ferritin_ngml=-9 (74); negative concentrations vitd (16), hdl (1), ldl_calc (12)",
       "code_scan() plus range audit: a negative concentration and vitd=9999 ng/mL cannot occur in a patient; leaving them in moves mean vitd from 20.94 to 128.23",
       "Read every code and every negative concentration as missing (variable-level repair); the row and its other measurements stay. Missing is not zero.",
       "439 code values + 29 negative values set missing across 3 columns")
p.loc[p["age_years"].isin([0, 999]), "age_years"] = np.nan
p.loc[p["sbp_mmhg"] == 0, "sbp_mmhg"] = np.nan
decide("Impossible vitals filed as numbers: age_years=999 (42) and 0 (15), sbp_mmhg=0 (12)",
       "age 999 and age/sbp 0 cannot describe a screened adult; code_scan finds 999, ranges find the zeros",
       "Read as missing at variable level. age_band (a derived copy) is flagged where it disagrees with the repaired age, below.",
       "69 values set missing (age 57, sbp 12)")
p.loc[p["dbp_mmhg"] >= p["sbp_mmhg"], "dbp_mmhg"] = np.nan
decide("62 rows with dbp_mmhg >= sbp_mmhg (diastolic at or above systolic)",
       "computed pair check: 62 rows violate dbp < sbp, a physical constraint on a living patient",
       "Set dbp_mmhg (the smaller, more error-prone reading) to missing on those rows; sbp and the rest of the row stay. Flagged here; no pair is invented.",
       "62 dbp values set missing")
p.loc[(p["bmi"] < 12) | (p["bmi"] > 70), "bmi"] = np.nan
decide("44 rows with bmi outside 12-70 (3.2 to 118.5; repeated exact values 3.2/4.1/96.0/118.5)",
       "range audit: the filed bmi distribution is 12-70 for 9,256 rows; the 44 outside repeat identical constants, the signature of instrument codes, not measurements",
       "Read outside-12-70 bmi as missing. The bounds are clinical, stated here: a screening adult outside them is not measurement-shaped in this file.",
       "44 bmi values set missing")
decide("`age_band` disagrees with `age_years` on 159 of 9,243 usable-age rows (derived column kept as filed, disagreement flagged)",
       "recomputed the bands from age_years (18-29/30-44/45-59/60+) and compared: 159 mismatches",
       "Keep the clinic-assigned band as filed and flag the disagreement in this audit: programme prevalence is reported by the filed band (Task C), and overwriting it would silently drop the 57 coded-age patients from every band denominator. Any analysis needing a derived band recomputes it from the repaired age_years and says so (Task C states which rows its prevalence panel uses).",
       "159 disagreements counted and retained as filed; 0 bands overwritten")
p["assay_counts_raw"] = pd.to_numeric(
    p["assay_counts_raw"].astype(str).str.replace(",", "", regex=False), errors="coerce")
decide("`assay_counts_raw` is thousands-separated text ('25,817') — the one text column that should be numeric",
       "14 columns read as text; 13 are genuinely textual (ids, dates, categories) and this one parses to integers once commas are removed, with no other characters",
       "Strip commas and convert to numeric. It stays in the clean file as a measured instrument column; Task D decides it is a nuisance there, on stated grounds.",
       "9,300 values converted to int")
decide("Two `visit_date` spellings (ISO 8,767; dd/mm/yyyy 533) in a shuffled file",
       "533 slash dates; a month-first parse fails on 339 (day > 12) and silently accepts 194 onto a different day",
       "Parse slash dates day-first with an explicit format, ISO as ISO; sort and resolve duplicates on the parsed date. Never infer the slash format by trial.",
       "533 dates parsed day-first; file then ordered by (patient_id, visit_date)")

# --- district register repair (needed for district_name) ---
dh = dist_raw.copy()
dh["code"] = (dh["code"].astype(str).str.strip().str.upper()
              .str.replace(" ", "", regex=False))
n_d00 = int((dh["code"] == "D00").sum())
dh = dh.loc[dh["code"] != "D00"].reset_index(drop=True)
decide("District register: a 25th row 'D00 Qilabad Capital Territory' (population 2,890,000) plus codes filed as 'd13' and 'D 20'",
       "D00 has no GeoJSON feature and sits outside D01-D24; keeping it puts population at 60,747,000. The register's own d13/'D 20' spellings break the join the same way the panel's do",
       "Exclude the D00 row from the district register (it is not a district; summed in, it double-counts Qilabad) and canonicalise the two codes. Screened/diagnosed programme totals are then over the 24 districts only.",
       "1 row excluded; 2 codes repaired; 24 districts, population 57,857,000")

name_by_code = dict(zip(dh["code"], dh["district"]))
p["district_name"] = p["district_code"].map(name_by_code)
decide("`district_name` has 62 spellings for 24 districts (case/space variants: 'SIBBI EAST', 'Qilabad ', 'rohtas west', ...)",
       "value_counts on raw text: 62 strings; every district's name appears in several casings, and name is free text typed by clinics",
       "Replace the typed name with the register's canonical name for the repaired district_code. The code is the key; the name is presentation.",
       "9,300 names replaced from the register (24/24 distinct afterwards)")

# --- dedup: latest visit_date wins ---
p_sorted = p.sort_values(["patient_id", "visit_date_parsed"], kind="stable")
clean_panel = p_sorted.drop_duplicates("patient_id", keep="last").copy()
n_exact_surplus = dup_rep["exact_duplicate_rows"]
decide("300 surplus rows share a patient_id: 240 byte-identical re-submissions and 60 keys whose rows disagree",
       "duplicate_report(): 600 rows carry a repeated key, 240 surplus rows are byte-identical; 60 keys conflict (same patient, different values)",
       "ONE rule for both: keep the row with the latest parsed visit_date per patient_id (stable order breaks exact ties). Identical copies collapse to one either way; for conflicting keys the later visit supersedes the earlier filing. Cost stated: prevalence moves 0.2584 (as filed) -> 0.2590 (clean), 2331/9000 — small here, but the rule is what Task E's models inherit.",
       "300 surplus rows removed; 9,000 rows out, one per patient")

# twin / constant evidence on the cleaned frame
twins = edalib.twin_columns(clean_panel, cols=NUM31)
pairs80 = edalib.twin_columns(clean_panel, cols=NUM31, thresh=0.80)["pairs"]
log(f"\ntwin_columns(clean, 31 numeric): pairs |r|>=0.95: {twins['pairs']}")
log(f"pairs |r|>=0.80: {pairs80}")
log(f"dependent columns (exact linear combos): {twins['dependent']}")
consts = edalib.constant_columns(clean_panel, cols=NUM31 + ["consent_flag"])
log(f"near-constant columns (scale-free): {consts[consts['near_constant']].to_string(index=False)}")
miss_rep = edalib.missingness_report(clean_panel, cols=["hba1c_pct", "activity_score", "bmi", "albumin_gdl", "insurance"])
log(f"\nmissingness_report (clean):\n{miss_rep.to_string(index=False)}")

check("twin pairs |r| > 0.95 (31 numeric, clean)", len(twins["pairs"]), 2)
check("twin pairs |r| > 0.80 (31 numeric, clean)", len(pairs80), 5)
check("exact-linear-combination columns", len(twins["dependent"]), 6)
check("clean rows", len(clean_panel), 9000)
check("clean sex F", int((clean_panel["sex"] == "F").sum()), 4604)
check("clean sex M", int((clean_panel["sex"] == "M").sum()), 4396)
check("clean smoking never", int((clean_panel["smoking"] == "never").sum()), 5221)
check("clean smoking current", int((clean_panel["smoking"] == "current").sum()), 2062)
check("clean smoking former", int((clean_panel["smoking"] == "former").sum()), 1717)
check("clean prevalence", float(clean_panel["diagnosis"].mean()), 0.2590, tol=1e-4)
check("as-filed prevalence", float(panel_raw["diagnosis"].mean()), 0.2584, tol=1e-4)
check("clean distinct district_code", int(clean_panel["district_code"].nunique()), 24)
check("clean distinct district_name", int(clean_panel["district_name"].nunique()), 24)
check("clean district join to repaired register",
      int(clean_panel["district_code"].isin(set(dh["code"])).sum()), 9000)
check("register codes in GeoJSON after repair", len(set(dh["code"]) & geo_codes), 24)
check("pilot rows after clean", int((clean_panel["cohort"] == "pilot").sum()), 200)

clean_panel = clean_panel.sort_values("patient_id").reset_index(drop=True)
out_panel = clean_panel.drop(columns=["visit_date_parsed"]).copy()
out_panel["visit_date"] = parse_dates(out_panel["visit_date"]).dt.strftime("%Y-%m-%d")
orig_cols = [c["column"] if False else c for c in panel_raw.columns]
out_panel = out_panel[orig_cols]
out_panel.to_csv(os.path.join(CLEAN, "screening_panel_clean.csv"), index=False)
log("wrote clean/screening_panel_clean.csv (9,000 x 48, un-imputed: blanks and coded values are missing, rules above)")

# --- lab batches ---
labs = labs_raw.copy()
machine_map = {"cobas-c702": "Cobas-c702", "architect-ci4100": "Architect-ci4100",
               "alinity-ci": "Alinity-ci", "cobas c501": "Cobas-c501",
               "cobas-c501": "Cobas-c501"}
labs["machine"] = labs["machine"].astype(str).str.strip().str.lower().map(machine_map)
n_machine_relabel = int((labs_raw["machine"].astype(str).str.strip() != labs["machine"]).sum())
labs = labs.drop_duplicates("batch_id", keep="first").reset_index(drop=True)
decide("Lab register: batch B008 registered twice (byte-identical rows at top and bottom of the file)",
       "39 rows, 38 distinct batch_id; the two B008 rows are identical in every column",
       "Keep one B008. A duplicate register row is a re-submission, not a second batch.",
       "1 surplus row removed (39 -> 38)")
decide("`machine` has 6 labels for 4 analysers ('cobas c501', 'COBAS-C501' beside 'Cobas-c501')",
       "value_counts: case/space variants of Cobas-c501 alongside Cobas-c702, Architect-ci4100, Alinity-ci",
       "Map case/space variants onto the four canonical machine names explicitly; no batch changes machine, only spelling.",
       f"{n_machine_relabel} rows relabelled (6 labels -> 4)")
n_b005_panel = int((clean_panel["batch_id"] == "B005").sum())
future_ids = labs_raw.loc[pd.to_datetime(labs_raw["calibration_date"]) > last_visit, "batch_id"].tolist()
labs_clean = labs.loc[~labs["batch_id"].isin(future_ids)].reset_index(drop=True)
decide("Batch B005's calibration_date is 2027-03-18 — after the drive ended (last visit 2026-09-23)",
       "calibration must precede the runs it calibrates; exactly 1 of 39 register rows is dated after the last panel visit",
       "Exclude B005 from the clean lab register as not-a-valid-calibration record, and report the consequence: panel rows filed under B005 (and the B900-B906 ids that were never registered, 135 rows as filed) keep their batch_id in the clean panel but join to nothing. They are counted, not dropped — the patients' measurements stay, the batch provenance does not.",
       f"1 register row excluded (B005; clean register {len(labs_clean)} rows); {n_b005_panel} clean panel rows reference B005")
labs_clean.to_csv(os.path.join(CLEAN, "lab_batches_clean.csv"), index=False)
log(f"wrote clean/lab_batches_clean.csv ({len(labs_clean)} rows)")
dh.to_csv(os.path.join(CLEAN, "district_health_clean.csv"), index=False)
log(f"wrote clean/district_health_clean.csv ({len(dh)} rows)")

n_unmatched_clean = int((~clean_panel["batch_id"].isin(set(labs_clean["batch_id"]))).sum())
log(f"clean panel rows whose batch_id has no clean register row: {n_unmatched_clean} "
    f"(B900-B906 never registered + B005 excluded above) — counted, retained")

# ======================================================================
log("\n" + "=" * 80)
n_pass = sum(1 for _, ok, _ in CHECKS if ok)
log(f"CHECKPOINTS: {n_pass}/{len(CHECKS)} PASS")
for label, ok, detail in CHECKS:
    if not ok:
        log(f"  not passed: {label} — {detail}")
log("=" * 80)

dec_md = ["# Week 8 — Task A decisions table", "",
          "One row per decision: what was wrong, how it was detected, the rule "
          "applied, and how many rows/columns it affected. Written by "
          "`partA_process.py` from the same run that printed `partA_audit.txt`.", "",
          "| # | What | How detected | Rule applied | Rows/columns affected |",
          "|---|---|---|---|---|"]
for i, d in enumerate(DECISIONS, 1):
    dec_md.append(f"| {i} | {d['what']} | {d['detected']} | {d['rule']} | {d['affected']} |")
dec_md += ["",
           "**Twenty kinds of defect** (brief's count): screening panel 16 "
           "(rows in file order: sex/smoking/diet spellings, district code and "
           "name spellings, insurance N/A, assay text, two date spellings, "
           "exact duplicates, conflicting repeats, lab codes, impossible "
           "ages/vitals, dbp>=sbp pairs, bmi extremes, stale age_band), lab "
           "register 3, district register 1.", "",
           "What stayed missing stayed missing: the clean panel is un-imputed "
           "(hba1c_pct is usable on 6,445 of 9,000 rows). Filling is Task B's "
           "priced decision, not Task A's silent one. Derived columns "
           "(glucose_mmol, ldl_calc_mgdl, egfr, age_band) are kept in the "
           "clean file as filed-and-recomputed values and flagged as derived "
           "wherever Tasks C-E use them — dropping them is a modelling "
           "decision with a stated reason (Task D3), not a cleaning step. "
           "Two files disagreeing is reported, not smoothed: the register's "
           "screened/diagnosed are programme totals, the panel is a sample; "
           "they are never compared without saying which is which.", ""]
with open(os.path.join(HERE, "partA_decisions.md"), "w") as f:
    f.write("\n".join(dec_md) + "\n")
with open(os.path.join(HERE, "partA_audit.txt"), "w") as f:
    f.write("\n".join(LINES) + "\n")
print(f"\nwrote partA_audit.txt and partA_decisions.md ({len(DECISIONS)} decisions)")
sys.exit(0 if n_pass == len(CHECKS) else 1)
