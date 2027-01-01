"""
Week 9, Task A — the design matrix, before solving anything.

Builds the three matrices from clinic_costs.csv, audits each with my own
mylib.audit_design (cross-checked against reglib.condition_report),
finds the dummy-trap dependency with reglib.dependent_sets (SVD null
space), verifies Matrix 3's perfect fit with my QR solver, and reports
the scale spread Task B will suffer from.

Outputs: partA_audit.txt (report), partA_rules.md (the A3 rule + A2 prose,
written by hand alongside this script).

Deterministic; no seed needed (no randomness in this part).
Student: Muhammad Junaid (109), BSAI 7B.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import mylib
import reglib

HERE = os.path.dirname(os.path.abspath(__file__))
NUM9 = ["age_years", "bmi", "severity_index", "chronic_conditions",
        "visits_year", "days_inpatient", "distance_km", "insured",
        "income_household_pkr"]

cs = reglib.CheckSet("Task A — design audit")
lines = []


def say(s=""):
    print(s)
    lines.append(s)


say("WEEK 9 TASK A — design-matrix audit (clinic_costs.csv, n=1400)")
df = pd.read_csv(os.path.join(HERE, "data", "clinic_costs.csv"))
y = df["annual_cost_pkr"].to_numpy(float)

# ---- the three matrices ------------------------------------------------
X1, n1 = reglib.design_matrix(df, numeric=NUM9, categorical=["region"],
                              intercept=True, drop_first=True)
X2, n2 = reglib.design_matrix(df, numeric=NUM9, categorical=["region"],
                              intercept=True, drop_first=False)
X3, n3 = reglib.design_matrix(df, numeric=["cost_outpatient_pkr",
                                           "cost_inpatient_pkr",
                                           "cost_pharmacy_pkr"],
                              intercept=True)

for tag, X, names in [("Matrix 1 (9 numeric + intercept + region drop_first)", X1, n1),
                      ("Matrix 2 (same, ALL FOUR region dummies + intercept)", X2, n2),
                      ("Matrix 3 (intercept + 3 cost components)", X3, n3)]:
    aud = mylib.audit_design(X, names)
    rep = reglib.condition_report(X, names)
    say(f"\n{tag}")
    say(f"  shape {aud['n']} x {aud['p']}   rank {aud['rank']}   "
        f"deficiency {aud['rank_deficiency']}")
    say(f"  cond(X)   = {aud['cond_X']:.6g}")
    say(f"  cond(X'X) = {aud['cond_XtX']:.6g}   "
        f"digits of float64 consumed: {aud['digits_lost']:.1f} of ~16")
    say(f"  constant columns: {aud['constant_columns'] or 'none'}   "
        f"NaN columns: {aud['nan_columns'] or 'none'}")
    say(f"  my safe_to_invert (cond(X'X) < 1e12): {aud['safe_to_invert']}")
    say(f"  reglib.condition_report agrees on rank: "
        f"{rep.get('rank', rep.get('matrix_rank')) if isinstance(rep, dict) else rep}")

cs.check("M1 shape 1400x13", list(X1.shape), [1400, 13], tol=0)
cs.check("M1 rank 13", mylib.audit_design(X1, n1)["rank"], 13, tol=0)
cs.check("M1 cond(X) 2.5180e6", mylib.audit_design(X1, n1)["cond_X"], 2.5180e6, tol=2.5180e6 * 5e-4)
cs.check("M2 shape 1400x14", list(X2.shape), [1400, 14], tol=0)
cs.check("M2 rank 13 (deficient by 1)", mylib.audit_design(X2, n2)["rank"], 13, tol=0)
cs.check("M3 rank 4 of 4", mylib.audit_design(X3, n3)["rank"], 4, tol=0)

# ---- A2: the dependent set ---------------------------------------------
say("\nA2 · dependent set in Matrix 2 (SVD null space, reglib.dependent_sets):")
deps = reglib.dependent_sets(X2, n2)
say(f"  {deps}")
say("  i.e.  intercept - region=East - region=North - region=South - region=West = 0")
say("  The four dummies sum to the intercept column exactly, so X loses a rank.")
say("  (edalib.twin_columns cannot see this: each dummy correlates only ~-0.33")
say("   pairwise. A pairwise check cannot see a four-way dependency; the SVD can.)")

# inv(X'X) on the singular matrix — run it, do not catch anything
gram = X2.T @ X2
try:
    inv_gram_beta = np.linalg.inv(gram) @ X2.T @ y
    r2_inv = mylib.r2(y, X2 @ inv_gram_beta)
    say(f"\n  np.linalg.inv(X'X) on Matrix 2: NO exception. Returned beta with "
        f"max|beta| = {np.max(np.abs(inv_gram_beta)):.4g}, own-fit R^2 = {r2_inv:.4f}.")
    say("  Nothing stopped it because inv() only asks whether LAPACK's LU")
    say("  factorisation completes; a (numerically) singular Gram matrix still")
    say("  factorises in floating point. Silence here is not a certificate.")
except np.linalg.LinAlgError as exc:
    say(f"  np.linalg.inv(X'X) raised LinAlgError: {exc} (recorded either way)")

# ---- A3: Matrix 3 is the target wearing a name tag ----------------------
beta3 = mylib.ols_qr(X3, y)
r2_3 = mylib.r2(y, X3 @ beta3)
comp_sum = (df["cost_outpatient_pkr"] + df["cost_inpatient_pkr"]
            + df["cost_pharmacy_pkr"]).to_numpy(float)
say(f"\nA3 · Matrix 3: R^2 of annual_cost on the 3 components = {r2_3:.10f}")
say(f"  components sum to target on every row: {bool(np.allclose(comp_sum, y))} "
    f"(max abs diff {np.max(np.abs(comp_sum - y)):.3g})")
cs.check("M3 R2 = 1.0", r2_3, 1.0, tol=1e-9)

# ---- scale spread --------------------------------------------------------
sd_income = float(df["income_household_pkr"].std(ddof=1))
sd_bmi = float(df["bmi"].std(ddof=1))
say(f"\nsd(income_household_pkr) = {sd_income:,.2f}")
say(f"sd(bmi)                  = {sd_bmi:.4f}")
say(f"ratio widest/narrowest   = {sd_income / sd_bmi:,.0f}x")
cs.check("sd income 248695.00", sd_income, 248695.00, tol=0.05)
cs.check("sd bmi 4.6900", sd_bmi, 4.6900, tol=0.0005)
cs.check("ratio 53027x", sd_income / sd_bmi, 53027, tol=5)

with open(os.path.join(HERE, "partA_audit.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nwrote partA_audit.txt")

ok = cs.report(strict=True)
sys.exit(0 if ok else 1)
