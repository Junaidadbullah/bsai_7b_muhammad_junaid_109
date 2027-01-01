"""
Week 8, Task D — PCA by hand, then on the file.

D1: the five-patient derivation reproduced in code, then `edalib.pca_fit()`
    and sklearn PCA, all checked against partD_pca_byhand.md.
D2: the memo's "95% is one factor" reproduced both ways (raw / standardised)
    on the 31 numeric columns, median-filled, 9,000 cleaned rows.
D3: PCA on the 24 core measured columns (derived twins and the four
    instrument/income nuisance columns dropped), standardised.
    Outputs partD_scree.png, partD_scores.png, partD_loadings.md.

Seed: none in D1-D3 (PCA is deterministic; eigenvector signs are aligned by
a stated rule below, not by seed).
Student: Muhammad Junaid, 109, BSAI 7B. sklearn is used in D1/D3 only as a
cross-check of the hand/edalib arithmetic, never as the reported fit.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import edalib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
vizlib.style_defaults()

CORE24 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
          "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
          "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
          "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
          "potassium_mmol"]
NUISANCE4 = ["plate_well_noise", "machine_drift_units", "assay_counts_raw",
             "income_household_pkr"]
DERIVED3 = ["glucose_mmol", "ldl_calc_mgdl", "egfr"]
NUM31 = CORE24 + DERIVED3 + NUISANCE4

CHECKS: list[tuple[str, bool]] = []


def check(label, got, expected, tol=0.0):
    if isinstance(expected, (int, float)) and isinstance(got, (int, float, np.integer, np.floating)):
        ok = abs(float(got) - float(expected)) <= tol
    else:
        ok = got == expected
    CHECKS.append((label, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:<62} got {got!r} expected {expected!r}")
    return ok


def align_signs(components, reference_row):
    """Flip each component's sign so its dot with the reference row is >= 0."""
    out = np.array(components, dtype=float)
    for i in range(out.shape[0]):
        if float(out[i] @ reference_row) < 0:
            out[i] = -out[i]
    return out


print("=" * 80)
print("WEEK 8 TASK D — PCA by hand, then on the file")
print("=" * 80)

# ------------------------------------------------------------------- D1
print("\nD1 · five-patient derivation (pca_five.csv), reproduced in code")
five = pd.read_csv(os.path.join(HERE, "data", "pca_five.csv"))
bmi = five["bmi"].to_numpy(float)
sbp = five["sbp_mmhg"].to_numpy(float)
check("bmi mean", float(bmi.mean()), 28.0, tol=1e-12)
check("bmi sd ddof1", float(bmi.std(ddof=1)), 3.162278, tol=1e-6)
check("sbp mean", float(sbp.mean()), 126.0, tol=1e-12)
check("sbp sd ddof1", float(sbp.std(ddof=1)), 6.324555, tol=1e-6)
Z = np.column_stack([(bmi - bmi.mean()) / bmi.std(ddof=1),
                     (sbp - sbp.mean()) / sbp.std(ddof=1)])
check("z(bmi)", np.round(Z[:, 0], 5).tolist(),
      [-1.26491, -0.63246, 0.0, 0.63246, 1.26491])
check("z(sbp)", np.round(Z[:, 1], 5).tolist(),
      [-1.26491, 0.0, -0.63246, 0.63246, 1.26491])
S = np.cov(Z, rowvar=False)
check("S == [[1,.9],[.9,1]]", np.round(S, 10).tolist(), [[1.0, 0.9], [0.9, 1.0]])
vals, vecs = np.linalg.eigh(S)
order = np.argsort(-vals)
vals, vecs = vals[order], vecs[:, order]
check("eigenvalues", np.round(vals, 10).tolist(), [1.9, 0.1])
w1, w2 = vecs[:, 0], vecs[:, 1]
if w1[0] < 0:
    w1, w2 = -w1, -w2
check("w1", np.round(w1, 6).tolist(), [0.707107, 0.707107], tol=1e-6)
check("w1 . w2 == 0", float(w1 @ w2), 0.0, tol=1e-12)
scores_hand = Z @ np.column_stack([w1, w2])
check("PC1 scores", np.round(scores_hand[:, 0], 5).tolist(),
      [-1.78885, -0.44721, -0.44721, 0.89443, 1.78885])
check("PC2 scores", np.round(scores_hand[:, 1], 5).tolist(),
      [0.0, 0.44721, -0.44721, 0.0, 0.0])
check("EVR", np.round(vals / vals.sum(), 10).tolist(), [0.95, 0.05])
check("var(PC1 scores) == lambda1", float(scores_hand[:, 0].var(ddof=1)), 1.9, tol=1e-9)
check("var(PC2 scores) == lambda2", float(scores_hand[:, 1].var(ddof=1)), 0.1, tol=1e-9)
check("lambda sum == p == 2", float(vals.sum()), 2.0, tol=1e-9)

scores_e, comp_e, evr_e, _, _ = edalib.pca_fit(np.column_stack([bmi, sbp]),
                                               standardise=True)
comp_e = align_signs(comp_e, np.array([1.0, 1.0]))
scores_e = scores_e * np.sign((comp_e @ np.array([1.0, 1.0])) / 2)
check("edalib evr agrees", np.round(evr_e, 10).tolist(), [0.95, 0.05])
check("edalib PC1 scores agree (sign-aligned)",
      float(np.max(np.abs(np.abs(scores_e[:, 0]) - np.abs(scores_hand[:, 0])))), 0.0, tol=1e-9)

from sklearn.decomposition import PCA as SkPCA
sk = SkPCA().fit(Z)
check("sklearn evr agrees on Z", np.round(sk.explained_variance_ratio_, 10).tolist(),
      [0.95, 0.05])
sk_scores = sk.transform(Z)
if sk_scores[0, 0] > 0:
    sk_scores[:, 0] = -sk_scores[:, 0]
check("sklearn PC1 scores agree (sign-aligned)",
      float(np.max(np.abs(sk_scores[:, 0] - scores_hand[:, 0]))), 0.0, tol=1e-9)
print("D1: hand arithmetic, edalib.pca_fit and sklearn PCA all agree "
      "(eigenvector signs are arbitrary — aligned by rule, stated here).")

# ------------------------------------------------------------------- D2
print("\nD2 · the memo's 95% claim, both ways (31 numeric, median-filled, 9,000 rows)")
clean = pd.read_csv(os.path.join(HERE, "clean", "screening_panel_clean.csv"),
                    low_memory=False)
filled31 = clean[NUM31].copy()
filled31 = filled31.fillna(filled31.median())
sens = edalib.scale_sensitivity(filled31, cols=NUM31)
for tag in ["raw", "standardised"]:
    print(f"  {tag}: {sens[tag]}")
print(f"  note: {sens['note']}")
print(f"  largest raw variance {sens['largest_raw_variance']}, "
      f"max/min variance ratio {sens['variance_ratio_max_min']:.3g}")
check("D2 rows", sens["n"], 9000)
check("raw PC1 %", sens["raw"]["pc1_pct"], 99.997, tol=0.01)
check("raw k for 95%", sens["raw"]["k_for_95pct"], 1)
check("raw PC1 top column", sens["raw"]["pc1_top_column"], "income_household_pkr")
check("raw PC1 top |loading| ~1", abs(sens["raw"]["pc1_top_loading"]), 1.0, tol=0.001)
raw_var = filled31[NUM31].var(ddof=1)
check("income share of raw variance %",
      float(raw_var["income_household_pkr"] / raw_var.sum() * 100), 99.9968, tol=0.001)
check("variance ratio max/min ~1.1e13 (log10)",
      float(np.log10(sens["variance_ratio_max_min"])), float(np.log10(1.1e13)), tol=0.05)
check("std PC1 %", sens["standardised"]["pc1_pct"], 17.15, tol=0.05)
check("std PC2 %", sens["standardised"]["pc2_pct"], 11.43, tol=0.05)
_, comp_s, evr_s, _, _ = edalib.pca_fit(filled31[NUM31].to_numpy(float),
                                        standardise=True)
check("std PC3 %", float(evr_s[2] * 100), 10.80, tol=0.05)
cum_s = np.cumsum(evr_s)
check("std k80", int(np.searchsorted(cum_s, 0.80) + 1), 15)
check("std k90", int(np.searchsorted(cum_s, 0.90) + 1), 20)
check("std k95", int(np.searchsorted(cum_s, 0.95) + 1), 23)
comp_s1 = comp_s[0]
if comp_s1[NUM31.index("glucose_mgdl")] < 0:
    comp_s1 = -comp_s1
check("std PC1 loading glucose_mgdl", float(comp_s1[NUM31.index("glucose_mgdl")]), 0.381, tol=0.003)
check("std PC1 loading glucose_mmol (the twin, voting twice)",
      float(comp_s1[NUM31.index("glucose_mmol")]), 0.381, tol=0.003)
check("std PC1 loading bmi", float(comp_s1[NUM31.index("bmi")]), 0.343, tol=0.003)

# ------------------------------------------------------------------- D3
print("\nD3 · PCA on the 24 core measured columns (derived 3 + nuisance 4 dropped)")
filled24 = clean[CORE24].copy()
filled24 = filled24.fillna(filled24.median())
scores, comps, evr, centre, scale = edalib.pca_fit(filled24.to_numpy(float),
                                                   standardise=True)
evr_pct = evr * 100
print("PC1..PC10 %:", np.round(evr_pct[:10], 1).tolist())
print("cum PC1..PC5 %:", np.round(np.cumsum(evr_pct)[:5], 1).tolist())
for i, exp in enumerate([17.9, 14.0, 12.2, 8.6, 4.9, 4.3, 3.7, 3.6, 3.3, 2.9]):
    check(f"D3 scree PC{i+1} %", float(evr_pct[i]), exp, tol=0.06)
check("D3 cum PC5 % (brief prints 57.7 from rounded PC1-5; exact sum 57.5712)", float(np.cumsum(evr_pct)[4]), 57.57, tol=0.01)
cum24 = np.cumsum(evr)
check("D3 k80", int(np.searchsorted(cum24, 0.80) + 1), 12)
check("D3 k90", int(np.searchsorted(cum24, 0.90) + 1), 17)
check("D3 k95", int(np.searchsorted(cum24, 0.95) + 1), 19)
drops = -np.diff(evr_pct[:6])
print("first differences (drops) of first six:", np.round(drops, 1).tolist())
for i, exp in enumerate([4.0, 1.8, 3.6, 3.7, 0.6]):
    check(f"D3 drop {i+1}", float(drops[i]), exp, tol=0.12)

# sklearn cross-check of the same fit (sign-aligned comparison only)
sk3 = SkPCA().fit((filled24.to_numpy(float) - centre) / scale)
check("D3 sklearn evr PC1 agrees", float(sk3.explained_variance_ratio_[0] * 100),
      float(evr_pct[0]), tol=0.01)

# sign alignment for display: largest-|loading| entry positive
comps_disp = comps.copy()
for i in range(comps_disp.shape[0]):
    j = int(np.argmax(np.abs(comps_disp[i])))
    if comps_disp[i][j] < 0:
        comps_disp[i] = -comps_disp[i]

fig, ax = plt.subplots(figsize=(10.5, 5.4))
k_elbow, k_target = edalib.scree(ax, evr, target=0.95)
K_CHOSEN = 4  # elbow rule, stated on the figure; 95% rule would need k=19 of 24
ax.axvline(K_CHOSEN, color="#D55E00", lw=2.2, ls="-")
ax.annotate(f"CHOSEN k={K_CHOSEN} (elbow rule: keeps {np.cumsum(evr)[K_CHOSEN-1]*100:.1f}%)",
            (K_CHOSEN, evr_pct[K_CHOSEN - 1]), xytext=(10, 26),
            textcoords="offset points", fontsize=10, fontweight="bold",
            color="#D55E00",
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="#D55E00", pad=2.5))
ax.set_title("Scree, 24 core columns standardised: elbow at k=4 vs 95% at k=19 —\n"
             "k=4 chosen (elbow rule); k=19 keeps 95% and discards the reduction",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.07, 0.065,
         "Decision supported: report four named components (below), not nineteen anonymous axes.\n"
         "Rule stated: elbow (largest bend). The 95% rule gives k=19 of 24 — not a reduction by any honest definition. "
         "Task E prices both choices against a model. Median-filled (Task B scope note), standardised (ddof=1).",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.20, top=0.86)
out_scree = vizlib.save_fig(fig, os.path.join(HERE, "partD_scree.png"),
                            note="Source: screening_panel.csv via partA_process.py "
                                 "(clean/screening_panel_clean.csv), 24 core "
                                 "columns median-filled. Synthetic CDB601220 Week 8 data.")
plt.close(fig)
print(f"wrote partD_scree.png (elbow k={k_elbow}, 95% k={k_target}, chosen k={K_CHOSEN})")
check("edalib elbow k", int(k_elbow), 4)
check("edalib 95% k", int(k_target), 19)

fig, ax = plt.subplots(figsize=(9.5, 6.2))
s1 = scores[:, 0] * np.sign(comps_disp[0] @ comps[0])
s2 = scores[:, 1] * np.sign(comps_disp[1] @ comps[1])
for val, col, lab in [(0, "#5A6B7C", "diagnosis = 0"), (1, "#D55E00", "diagnosis = 1")]:
    m = clean["diagnosis"].to_numpy() == val
    ax.scatter(s1[m], s2[m], s=5, alpha=0.35, color=col, edgecolor="none", label=lab)
ax.axhline(0, color="#999999", lw=0.8)
ax.axvline(0, color="#999999", lw=0.8)
ax.set_xlabel(f"PC1 ({evr_pct[0]:.1f}% of standardised variance)")
ax.set_ylabel(f"PC2 ({evr_pct[1]:.1f}%)")
ax.set_title(f"PC1 vs PC2 scores ({evr_pct[0]:.1f}% + {evr_pct[1]:.1f}% = "
             f"{evr_pct[0] + evr_pct[1]:.1f}% of the variance): the diagnosed sit\n"
             "right on PC1, but the clouds overlap — this plane is a summary, not a diagnosis",
             loc="left", fontsize=12, fontweight="bold")
ax.legend(title="screening outcome (colour + label)", frameon=False, fontsize=9)
fig.text(0.07, 0.045,
         "Decision supported: none directly — a map of where patients sit on the first two metabolic/nutritional axes.\n"
         "Do not over-read: 68.1% of the variance is off this plane, distances are compressed projections, and the overlap is "
         "the honest part. Median-filled, standardised, 24 core columns.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.16, top=0.88)
out_scores = vizlib.save_fig(fig, os.path.join(HERE, "partD_scores.png"),
                             note="Source: screening_panel.csv via partA_process.py "
                                  "(clean/screening_panel_clean.csv). Synthetic "
                                  "CDB601220 Week 8 data.")
plt.close(fig)
print("wrote partD_scores.png")

lt = edalib.loading_table(comps_disp, CORE24, k=4, top=5)
print("\nloading_table (sign-aligned: largest |loading| positive):")
print(lt.to_string())
NAMES = {
    "PC1": ("Adiposity glycaemia lipids protective HDL",
            "Note the sign on hdl_mgdl: it loads against the metabolic block, so "
            "PC1 is not 'more of everything' — adiposity/glycaemia/triglycerides "
            "rise together while HDL falls."),
    "PC2": ("Iron vitamin-D nutrition protein status",
            "Ferritin + vitamin D + haemoglobin + platelets + albumin: a "
            "nutritional/iron axis PCA found without being told the columns were related."),
    "PC3": ("Kidney liver enzyme mineral panel",
            "Creatinine with AST/ALT: renal and hepatic markers moving together."),
    "PC4": ("Blood pressure vascular ageing load",
            "DBP/SBP/pulse with age: the haemodynamic axis, triglycerides opposing."),
}
md = ["# Week 8 — Task D3 loadings (PC1-PC4, 24 core columns, standardised)",
      "",
      "Dropped before fitting: derived twins `glucose_mmol`, `ldl_calc_mgdl`, "
      "`egfr` (Task A: exact linear combinations / unit conversions of kept "
      "parents) and the four nuisance columns `plate_well_noise`, "
      "`machine_drift_units`, `assay_counts_raw` (measurements of the analyser) "
      "and `income_household_pkr` (self-reported income; Task B quotes it "
      "descriptively, it is not a clinical measurement). 31 -> 24 columns, "
      "median-filled, 9,000 rows. Signs aligned so each component's largest "
      "loading is positive; a component and its negative are the same axis.",
      "",
      "| Component | % variance | Five largest loadings | Five-word name |",
      "|---|---:|---|---|"]
for pc in ["PC1", "PC2", "PC3", "PC4"]:
    md.append(f"| {pc} | {evr_pct[int(pc[2:])-1]:.1f} | {lt.loc[pc, 'top_columns']} | {NAMES[pc][0]} |")
md += ["", "Reading notes (one per component):"]
for pc in ["PC1", "PC2", "PC3", "PC4"]:
    md.append(f"- **{pc}** — {NAMES[pc][1]}")
md += ["",
       "Four components, four clinically coherent groups, and PCA was never told "
       "any of those columns were related — that is the point of the exercise. "
       "Chosen k = 4 by the elbow rule (scree figure); the 95% rule gives "
       "k = 19 of 24, which keeps 95% of the variance by discarding "
       "five-sixths of the reduction. Task E measures what each choice buys a model."]
with open(os.path.join(HERE, "partD_loadings.md"), "w") as f:
    f.write("\n".join(md) + "\n")
print("wrote partD_loadings.md")

n_pass = sum(1 for _, ok in CHECKS if ok)
print(f"\nCHECKPOINTS: {n_pass}/{len(CHECKS)} PASS")
sys.exit(0 if n_pass == len(CHECKS) else 1)
