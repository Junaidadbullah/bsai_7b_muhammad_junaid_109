"""
Week 8, Task B — the statistics table, and the hole you filled.

Reads clean/screening_panel_clean.csv (Task A output; un-imputed, codes
already missing). Writes partB_stats.csv (one row per usable numeric
column, with the quote rule and a per-column centre sentence) and
partB_imputation.md (missingness mechanism + imputation priced against
the Ministry's audit figure 6.48% / sd 0.81).

Seed: none (no randomness in Task B).
Student: Muhammad Junaid, 109, BSAI 7B.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import edalib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
vizlib.style_defaults()

STAT25 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
          "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
          "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
          "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
          "potassium_mmol", "income_household_pkr"]

CHECKS: list[tuple[str, bool]] = []


def check(label, got, expected, tol=0.0):
    if isinstance(expected, (int, float)):
        ok = abs(float(got) - float(expected)) <= tol
    else:
        ok = got == expected
    CHECKS.append((label, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:<58} got {got!r} expected {expected!r}")
    return ok


clean = pd.read_csv(os.path.join(HERE, "clean", "screening_panel_clean.csv"),
                    low_memory=False)
raw = pd.read_csv(os.path.join(HERE, "data", "screening_panel.csv"),
                  low_memory=False)

print("=" * 80)
print("WEEK 8 TASK B — statistics, missingness mechanism, imputation priced")
print("=" * 80)

# ------------------------------------------------------------ stats table
st = edalib.stat_table(clean, cols=STAT25)
st["advice"] = [edalib.centre_advice(clean[c], c) for c in STAT25]
st_out = st.reset_index()
st_out.to_csv(os.path.join(HERE, "partB_stats.csv"), index=False)
print(f"\nwrote partB_stats.csv ({len(st_out)} columns x {st_out.shape[1]} fields)")
top_skew = st.sort_values("skew", ascending=False)
print("\nfive most right-skewed columns:")
print(top_skew[["skew", "mean", "median", "quote"]].head(5).round(3).to_string())
check("skew #1 crp_mgl", float(st.loc["crp_mgl", "skew"]), 3.36, tol=0.02)
check("skew order top5", list(top_skew.head(5).index),
      ["crp_mgl", "income_household_pkr", "ferritin_ngml", "alt_u", "tsh_miu"])
check("income mean", float(st.loc["income_household_pkr", "mean"]), 828022, tol=50)
check("income median", float(st.loc["income_household_pkr", "median"]), 622250, tol=50)
check("crp mean", float(st.loc["crp_mgl", "mean"]), 3.08, tol=0.02)
check("crp median", float(st.loc["crp_mgl", "median"]), 2.28, tol=0.02)
med_cols = sorted(st.index[st["quote"] == "median + IQR"].tolist())
print(f"columns quoted as median+IQR (|skew|>1 rule): {med_cols}")
check("median+IQR column count", len(med_cols), 7)
check("median+IQR columns", med_cols,
      sorted(["trig_mgdl", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
              "ferritin_ngml", "income_household_pkr"]))
inc = st.loc["income_household_pkr"]
print(f"income mean/median ratio: {inc['mean'] / inc['median']:.2f}x — "
      f"quoting the mean alone for income would misdescribe the typical household.")

# ---------------------------------------------- what leaving codes in does
print("\nwhat leaving the operator codes in does (raw file, codes as numbers):")
for col, code in [("hba1c_pct", -1), ("vitd_ngml", 9999), ("age_years", 999)]:
    with_code = float(raw[col].mean())
    without = float(raw.loc[raw[col] != code, col].mean())
    if col == "age_years":
        without = float(raw.loc[~raw[col].isin([999, 0]), col].mean())
    print(f"  {col}: with code {with_code:,.3f} -> without {without:,.3f}")
check("hba1c mean with -1 left in", float(raw["hba1c_pct"].mean()), 6.358, tol=0.002)
check("hba1c mean with -1 removed",
      float(raw.loc[raw["hba1c_pct"] != -1, "hba1c_pct"].mean()), 6.650, tol=0.002)
check("vitd mean with 9999 left in", float(raw["vitd_ngml"].mean()), 128.23, tol=0.02)
check("vitd mean with 9999 removed",
      float(raw.loc[raw["vitd_ngml"] != 9999, "vitd_ngml"].mean()), 20.94, tol=0.02)
check("age mean with 999 left in", float(raw["age_years"].mean()), 48.48, tol=0.02)
check("age mean with codes removed",
      float(raw.loc[~raw["age_years"].isin([999, 0]), "age_years"].mean()), 44.24, tol=0.02)

# --------------------------------------------------- missingness mechanism
print("\nhba1c_pct blanks by glucose band (raw file as filed):")
# right-closed bins (pd.cut default): <=100, (100,126], >126 — the 20 rows at
# exactly 100.0 and 10 at exactly 126.0 land in the lower band, as published.
band_masks = [raw["glucose_mgdl"] <= 100,
              (raw["glucose_mgdl"] > 100) & (raw["glucose_mgdl"] <= 126),
              raw["glucose_mgdl"] > 126]
band_rows = []
for lab, msk in zip(["under 100", "100-125", "126 and over"], band_masks):
    d = raw[msk]
    n_blank = int(d["hba1c_pct"].isna().sum())
    band_rows.append((lab, len(d), n_blank, round(n_blank / len(d) * 100, 1)))
    print(f"  {lab:<12} n={len(d):,} blank={n_blank:,} ({n_blank / len(d) * 100:.1f}%)")
check("glucose<100 rows", band_rows[0][1], 4108)
check("glucose<100 blank %", band_rows[0][3], 46.2, tol=0.05)
check("glucose 100-125 blank %", band_rows[1][3], 12.7, tol=0.05)
check("glucose>=126 blank %", band_rows[2][3], 3.1, tol=0.05)

miss_clean = edalib.missingness_report(
    clean, cols=["hba1c_pct", "activity_score", "bmi", "albumin_gdl", "insurance"])
print("\nmissingness_report on cleaned rows:")
print(miss_clean.to_string(index=False))
hba_row = miss_clean.set_index("column").loc["hba1c_pct"]
present = clean.loc[clean["hba1c_pct"].notna(), "glucose_mgdl"]
blank = clean.loc[clean["hba1c_pct"].isna(), "glucose_mgdl"]
print(f"glucose mean where hba1c present {present.mean():.1f} vs blank {blank.mean():.1f}")
check("hba1c verdict not MCAR", str(hba_row["mechanism"]), "not MCAR")
check("hba1c depends most on glucose column", str(hba_row["depends_most_on"]), "glucose_mgdl")

# ------------------------------------------------------- imputation priced
imp = edalib.imputation_effect(clean, "hba1c_pct", on="glucose_mgdl")
print("\nimputation_effect(hba1c_pct on glucose_mgdl), cleaned rows:")
print(imp.round(4).to_string())
cc_row = imp.loc["complete-case"]
mean_row = imp.loc["mean"]
reg_row = imp.loc["regression"]
check("complete-case n", int(cc_row["n_used"]), 6445)
check("complete-case mean", float(cc_row["mean"]), 6.650, tol=0.002)
check("complete-case sd", float(cc_row["sd"]), 0.796, tol=0.002)
check("complete-case r(glucose)", float(cc_row["r"]), 0.9085, tol=0.001)
check("mean-fill sd", float(mean_row["sd"]), 0.674, tol=0.002)
check("mean-fill r(glucose)", float(mean_row["r"]), 0.7576, tol=0.001)
check("regression-fill mean", float(reg_row["mean"]), 6.485, tol=0.003)
check("regression-fill sd", float(reg_row["sd"]), 0.786, tol=0.003)
check("regression-fill r(glucose)", float(reg_row["r"]), 0.9337, tol=0.001)

audit_mean, audit_sd = 6.48, 0.81
md = f"""# Week 8 — Task B: the hole you filled, priced

## The mechanism (measured first, filled second)

`hba1c_pct` is blank on {int(miss_clean.set_index('column').loc['hba1c_pct', 'missing']):,} of
the 9,000 cleaned rows, and the blanks are **not at random**:
`missingness_report` returns verdict **not MCAR**, strongest dependence on
`glucose_mgdl` (standardised difference d = {float(hba_row['d']):.3f}). By glucose band
(raw file): under 100 mg/dL {band_rows[0][3]}% blank, 100-125 {band_rows[1][3]}%,
126+ {band_rows[2][3]}%. Mean glucose is {present.mean():.1f} mg/dL where HbA1c was
ordered and {blank.mean():.1f} where it was not. The clinic ordered the test when
fasting glucose gave it a reason to — so the untested are disproportionately
the healthy, and any statistic over the tested rows is biased upward. Other
columns' blanks (activity_score, bmi, albumin_gdl, insurance) are reported in
the script output; insurance's 338 'N/A' cells are a form code for missing,
not a fourth insurance type, and stay missing.

## The price of four ways to fill hba1c_pct

| Strategy | n | mean | sd | r with glucose_mgdl |
|---|---:|---:|---:|---:|
"""
for strat in ["complete-case", "mean", "median", "regression"]:
    r = imp.loc[strat]
    md += (f"| {strat} | {int(r['n_used']):,} | {r['mean']:.3f} | {r['sd']:.3f} | "
           f"{r['r']:+.4f} |\n")
md += f"""| **Ministry audit (re-test, following year)** | — | **{audit_mean:.2f}** | **{audit_sd:.2f}** | — |

Three findings, priced:

1. **The memo's 6.65% is the tested patients' mean, biased up by 0.17 points.**
   Complete-case reproduces it exactly (mean {float(cc_row['mean']):.3f}) — which is
   the diagnosis: the analyst averaged the rows that had a reason to be tested.
2. **Mean/median filling does not fix the bias and destroys the spread.**
   Filling 2,555 blanks with the biased mean returns the same mean
   ({float(mean_row['mean']):.3f}), shrinks sd {float(cc_row['sd']):.3f} -> {float(mean_row['sd']):.3f}
   (28% of the column becomes one repeated number) and cuts
   r(glucose) {float(cc_row['r']):.4f} -> {float(mean_row['r']):.4f}. Median filling is the same
   story one line down. A fill that cannot move the mean cannot correct a
   biased mean.
3. **Regression on glucose_mgdl — the column the blanks depend on — lands on
   the audit:** mean {float(reg_row['mean']):.3f} vs audited {audit_mean:.2f}, sd {float(reg_row['sd']):.3f} vs
   {audit_sd:.2f}. **Chosen** for estimating the drive's HbA1c distribution, with two
   stated costs: it invents values from a model (assumption: the
   glucose-HbA1c relation in the tested rows transfers to the untested), and
   its r = {float(reg_row['r']):+.4f} is inflated artefact — filled points lie on the fit
   by construction, so that correlation must never be quoted as evidence.

Scope note, declared: Tasks D and E use median filling inside their specified
pipelines (the brief's reference configurations), because a pipeline that must
run on future rows cannot regress-impute with a fit-line artefact either, and
their questions (components, honest scores) are not the drive-mean question.
For the Ministry's headline number, regression imputation on glucose is the
choice, and 6.65% should be retired in favour of ≈6.48-6.49%.
"""
with open(os.path.join(HERE, "partB_imputation.md"), "w") as f:
    f.write(md)
print("\nwrote partB_imputation.md")

n_pass = sum(1 for _, ok in CHECKS if ok)
print(f"\nCHECKPOINTS: {n_pass}/{len(CHECKS)} PASS")
sys.exit(0 if n_pass == len(CHECKS) else 1)
