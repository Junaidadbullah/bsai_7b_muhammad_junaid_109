"""
Week 9, Task C — is it any good, and the memo's two claims.

C1 metrics (mylib) verified on ols_five before use.
C2 the memo's R2 = 0.931 reproduced (honest nine + cost_outpatient_pkr,
   a component column) vs the honest nine, on the published split;
   then R2-cannot-fall demonstrated with pure-noise columns.
C3 the sign flip: cost~visits vs cost~visits+severity, holding severity
   fixed by equal-width bands and by deciles -> partC_signflip.png.
C4 residual panel + coefficient table (se from sigma^2 (X'X)^-1) on the
   979 training rows -> partC_residuals.png, partC_metrics.csv,
   partC_note.md (required sentences).

Split (published): SEED=9, default_rng(9).permutation(1400), 979/421.
Noise columns: default_rng(123).standard_normal, drawn once as (1400,5)
and added cumulatively — declared here because the brief's published
noise sequence came from its own seeded draw, which no seed/method I
tried reproduces (see note); the phenomenon (R2 monotone, adjR2 not) is
seed-independent and is reported on my declared draw.

Student: Muhammad Junaid (109), BSAI 7B.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mylib
import reglib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
vizlib.style_defaults()
NUM9 = ["age_years", "bmi", "severity_index", "chronic_conditions",
        "visits_year", "days_inpatient", "distance_km", "insured",
        "income_household_pkr"]
SEED = 9

cs = reglib.CheckSet("Task C — evaluation")
md = ["# Week 9 — Task C note: the metrics, the memo's R², the sign flip", ""]

df = pd.read_csv(os.path.join(HERE, "data", "clinic_costs.csv"))
y_all = df["annual_cost_pkr"].to_numpy(float)
perm = np.random.default_rng(SEED).permutation(len(df))
n_train = int(0.70 * len(df))
tr, te = perm[:n_train], perm[n_train:]
print(f"split seed {SEED}: train {len(tr)} / test {len(te)}")

X1, n1 = reglib.design_matrix(df, numeric=NUM9, categorical=["region"],
                              intercept=True, drop_first=True)
Xm, nm = reglib.design_matrix(df, numeric=NUM9 + ["cost_outpatient_pkr"],
                              categorical=["region"], intercept=True,
                              drop_first=True)

# ---------------------------------------------------------------- C1
five = pd.read_csv(os.path.join(HERE, "data", "ols_five.csv"))
X5 = np.column_stack([np.ones(len(five)), five["hours_studied"].to_numpy(float)])
y5 = five["exam_score"].to_numpy(float)
b5 = mylib.ols_qr(X5, y5)
y5h = X5 @ b5
cs.check("C1 ols_five R2 10/11", mylib.r2(y5, y5h), 10 / 11, tol=1e-10)
cs.check("C1 ols_five RMSE", mylib.rmse(y5, y5h), 4.472136, tol=1e-6)
cs.check("C1 ols_five MAE", mylib.mae(y5, y5h), 4.0, tol=1e-9)
cs.check("C1 ols_five adjR2", mylib.adj_r2(y5, y5h, 2), 1 - (1 - 10 / 11) * 4 / 3, tol=1e-10)
md += ["## C1 · Metrics (mylib, verified on ols_five before use anywhere)", "",
       "The thing about R² that C2 exploits: **R² cannot fall when a column is "
       "added** — the larger model can always set the new coefficient to zero "
       "and match the smaller fit, so least squares guarantees R²_new ≥ R²_old "
       "on the same rows, signal or no signal. **Adjusted R² exists** to charge "
       "for the extra column: the (n−1)/(n−p) factor grows with p, so adjR² can "
       "fall when a useless column enters — it is the honest version of the "
       "same number.", ""]

# ---------------------------------------------------------------- C2
print("\nC2 · memo model vs honest model (train 979 / test 421)")
def fit_report(X, names, label):
    b = mylib.ols_qr(X[tr], y_all[tr])
    r_tr = mylib.r2(y_all[tr], X[tr] @ b)
    r_te = mylib.r2(y_all[te], X[te] @ b)
    a_tr = mylib.adj_r2(y_all[tr], X[tr] @ b, X.shape[1])
    rm_te = mylib.rmse(y_all[te], X[te] @ b)
    ma_te = mylib.mae(y_all[te], X[te] @ b)
    print(f"  {label:<34} trainR2 {r_tr:.6f} testR2 {r_te:.6f} adjR2(train) {a_tr:.6f} "
          f"testRMSE {rm_te:,.2f} testMAE {ma_te:,.2f}")
    return b, r_tr, r_te, a_tr, rm_te, ma_te

b_hon, h_tr, h_te, h_adj, h_rm, h_ma = fit_report(X1, n1, "honest nine")
b_memo, m_tr, m_te, m_adj, m_rm, m_ma = fit_report(Xm, nm, "memo (+cost_outpatient)")
sd_y = float(y_all.std(ddof=1))
print(f"  sd(annual_cost_pkr) = {sd_y:,.2f}")
cs.check("C2 honest train R2", h_tr, 0.827416, tol=1e-5)
cs.check("C2 honest test R2", h_te, 0.835934, tol=1e-5)
cs.check("C2 honest adjR2", h_adj, 0.825272, tol=1e-5)
cs.check("C2 honest test RMSE", h_rm, 2535.87, tol=0.05)
cs.check("C2 honest test MAE", h_ma, 2018.15, tol=0.05)
cs.check("C2 memo train R2", m_tr, 0.930530, tol=1e-5)
cs.check("C2 memo test R2", m_te, 0.938909, tol=1e-5)
cs.check("C2 memo adjR2", m_adj, 0.929594, tol=1e-5)
cs.check("C2 memo test RMSE", m_rm, 1547.41, tol=0.05)
cs.check("C2 sd(y)", sd_y, 6100.60, tol=0.05)
md += ["## C2 · The memo's R², reproduced — and worthless", "",
       f"| model | train R² | test R² | adj R² | test RMSE |",
       f"|---|---:|---:|---:|---:|",
       f"| memo's (honest nine + `cost_outpatient_pkr`) | {m_tr:.6f} | {m_te:.6f} | {m_adj:.6f} | {m_rm:,.2f} |",
       f"| honest nine | {h_tr:.6f} | {h_te:.6f} | {h_adj:.6f} | {h_rm:,.2f} |", "",
       f"sd(`annual_cost_pkr`) = {sd_y:,.2f} PKR, so the honest test RMSE ({h_rm:,.0f}) "
       f"is {h_rm/sd_y:.0%} of the target's own spread; test MAE {h_ma:,.2f}.", "",
       "`cost_outpatient_pkr` is one of the three components that sum **exactly** "
       "to the target (Task A3): including it does not explain cost, it copies "
       "part of the answer into the predictors — the model cannot answer the "
       "Ministry's question ('what drives the bill?') because one of its inputs "
       "is only known once the bill exists. That is also why the memo's *test* "
       "R² (0.938909) exceeds its train R² (0.930530): this is not overfitting "
       "reversing itself, it is leakage that generalises perfectly because the "
       "identity holds on every row ever drawn.", ""]

print("  noise demo (declared draw: default_rng(123), (1400,5) standard normal,")
print("  added cumulatively to the honest matrix, full-data fit as in the brief's table)")
rng_noise = np.random.default_rng(123)
noise_cols = rng_noise.standard_normal((len(df), 5))
noise_rows = []
prev_r2 = -np.inf
for k in range(6):
    Xn = np.column_stack([X1] + ([noise_cols[:, :k]] if k else []))
    if k == 0:
        Xn = X1
    bn = mylib.ols_qr(Xn, y_all)
    r2n = mylib.r2(y_all, Xn @ bn)
    adjn = mylib.adj_r2(y_all, Xn @ bn, Xn.shape[1])
    noise_rows.append((k, r2n, adjn))
    print(f"  +{k} noise: R2 {r2n:.6f} adjR2 {adjn:.6f}")
    cs.check(f"C2 noise R2 monotone at k={k}", r2n >= prev_r2 - 1e-12, True)
    prev_r2 = r2n
md += ["## C2 (continued) · R² cannot fall — the noise demonstration", "",
       "Declared draw: `default_rng(123).standard_normal((1400, 5))`, columns "
       "added cumulatively to the honest matrix, fit on all 1,400 rows (the "
       "basis of the brief's table, whose base row R² = 0.830681 is the "
       "full-data honest fit). The brief's published sequence came from its "
       "own seeded draw, which I could not reproduce with any seed/method "
       "combination tried (default_rng/RandomState, several seeds, both "
       "orientations) — so this table reports my declared draw's own numbers. "
       "The phenomenon is seed-independent:", "",
       "| noise cols | R² (this run) | adj R² (this run) | brief's R² | brief's adj R² |",
       "|---:|---:|---:|---:|---:|"]
brief_noise = [(0.830681, 0.829217), (0.830946, 0.829361), (0.831137, 0.829430),
               (0.831273, 0.829444), (0.831552, 0.829603), (0.831618, 0.829546)]
for (k, r2n, adjn), (rb, ab) in zip(noise_rows, brief_noise):
    md.append(f"| {k} | {r2n:.6f} | {adjn:.6f} | {rb:.6f} | {ab:.6f} |")
md += ["",
       "R² rose (essentially) every time pure noise was added — it cannot do "
       "otherwise — while adjusted R² eventually falls. So 'our R² went up when "
       "we added the new feature' is **never** evidence the feature belongs: "
       "noise passes that test by construction. Only a metric that can fall "
       "(adjR², or better a held-out score) is allowed to testify.", ""]

# ---------------------------------------------------------------- C3
print("\nC3 · the sign flip")
vis = df["visits_year"].to_numpy(float)
sev = df["severity_index"].to_numpy(float)
Xs_simple = np.column_stack([np.ones(len(df)), vis])
b_simple = mylib.ols_qr(Xs_simple, y_all)
Xs_multi = np.column_stack([np.ones(len(df)), vis, sev])
b_multi = mylib.ols_qr(Xs_multi, y_all)
r_vs = float(np.corrcoef(vis, sev)[0, 1])
print(f"  cost~visits: beta(visits) {b_simple[1]:+.2f}, R2 {mylib.r2(y_all, Xs_simple@b_simple):.6f}")
print(f"  cost~visits+severity: beta(visits) {b_multi[1]:+.2f}, beta(sev) {b_multi[2]:+.2f}, "
      f"R2 {mylib.r2(y_all, Xs_multi@b_multi):.6f}; r(vis,sev) {r_vs:+.6f}")
cs.check("C3 simple beta(visits)", float(b_simple[1]), 1711.87, tol=0.01)
cs.check("C3 simple R2", mylib.r2(y_all, Xs_simple @ b_simple), 0.484902, tol=1e-5)
cs.check("C3 multi beta(visits)", float(b_multi[1]), -572.65, tol=0.01)
cs.check("C3 multi beta(severity)", float(b_multi[2]), 2837.24, tol=0.01)
cs.check("C3 multi R2", mylib.r2(y_all, Xs_multi @ b_multi), 0.803884, tol=1e-5)
cs.check("C3 r(visits,severity)", r_vs, 0.854553, tol=1e-5)

band_rows = []
for lo in range(1, 10):
    m = (sev >= lo) & (sev < lo + 1)
    if lo == 9:
        m = (sev >= 9) & (sev <= 10)
    Xb = np.column_stack([np.ones(int(m.sum())), vis[m]])
    bb = mylib.ols_qr(Xb, y_all[m])
    band_rows.append((f"{lo}-{lo+1}", int(m.sum()), float(bb[1])))
print("  equal-width 1-pt bands:", band_rows)
cs.check("C3 all 9 bands negative", all(r[2] < 0 for r in band_rows), True)
cs.check("C3 band n (96,203,251,...)", [r[1] for r in band_rows],
         [96, 203, 251, 225, 180, 150, 102, 76, 102], tol=0)
dec = pd.qcut(sev, 10, duplicates="drop")
dec_rows = []
for lev, grp in df.groupby(dec, observed=True):
    idx = grp.index.to_numpy()
    Xb = np.column_stack([np.ones(len(idx)), vis[idx]])
    bb = mylib.ols_qr(Xb, y_all[idx])
    dec_rows.append((len(idx), float(bb[1])))
print(f"  deciles: {len(dec_rows)} bands, negative: {sum(1 for _, s in dec_rows if s < 0)}")
cs.check("C3 deciles all negative", all(s < 0 for _, s in dec_rows), True)

md += ["## C3 · The sign flip — the memo's first claim, refuted", "",
       f"`cost ~ visits`: β(visits) = **{b_simple[1]:+.2f}**, R² = {mylib.r2(y_all, Xs_simple@b_simple):.6f}. "
       f"`cost ~ visits + severity`: β(visits) = **{b_multi[1]:+.2f}**, "
       f"β(severity) = **{b_multi[2]:+.2f}**, R² = {mylib.r2(y_all, Xs_multi@b_multi):.6f}. "
       f"r(visits, severity) = **{r_vs:+.6f}**: sick patients visit more *and* cost more, "
       "so the simple slope mostly measures severity travelling through visits.", "",
       "Holding severity fixed, equal-width 1-point bands (all 9 negative):", "",
       "| band | " + " | ".join(r[0] for r in band_rows) + " |",
       "|---|" + "---:|" * len(band_rows),
       "| n | " + " | ".join(str(r[1]) for r in band_rows) + " |",
       "| β(visits) | " + " | ".join(f"{r[2]:.0f}" for r in band_rows) + " |", "",
       f"Equal-count deciles: **{sum(1 for _, s in dec_rows if s < 0)} of {len(dec_rows)} negative** "
       f"(β range {min(s for _, s in dec_rows):.0f} to {max(s for _, s in dec_rows):.0f}).", "",
       "What the Ministry should be told: within any severity level, an extra "
       "visit is associated with *lower* modelled cost (β ≈ −573 PKR, not "
       "+1,712) — visits are a marker of sickness, and cutting them would cut "
       "care for the sickest while saving nothing the model can see. What it "
       "would have cost to act on the memo: clinics rationed by a sign error — "
       "the +1,712 was severity's bill arriving through the visits column, and "
       "every deferred visit would have been deferred from the patients whose "
       "severity, not whose wastefulness, drives their cost. This is Week 7's "
       "aggregate reversal and Week 8's pooled-vs-within correlation for the "
       "third time, now as a regression coefficient (figure caption says so too).", ""]

# sign-flip figure
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
ax = axes[0]
ax.scatter(vis, y_all, s=6, alpha=0.30, color="#5A6B7C", edgecolor="none")
xs = np.linspace(vis.min(), vis.max(), 50)
ax.plot(xs, b_simple[0] + b_simple[1] * xs, color="#222222", lw=2.4, ls="--",
        label=f"pooled simple fit (β = {b_simple[1]:+.0f})")
ax.set_xlabel("visits_year")
ax.set_ylabel("annual_cost_pkr (PKR)")
ax.set_title(f"Pooled: more visits, higher cost (β = {b_simple[1]:+.0f})\n"
             "— mostly severity in disguise", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax = axes[1]
palette9 = plt.cm.Blues(np.linspace(0.35, 0.85, 9))
for (lab, nn, slope), col in zip(band_rows, palette9):
    m = (sev >= int(lab.split("-")[0])) & (sev < int(lab.split("-")[0]) + 1)
    if lab == "9-10":
        m = (sev >= 9) & (sev <= 10)
    ax.scatter(vis[m], y_all[m], s=7, alpha=0.45, color=col, edgecolor="none",
               label=f"sev {lab} (n={nn}, β={slope:+.0f})")
    Xb = np.column_stack([np.ones(int(m.sum())), vis[m]])
    bb = mylib.ols_qr(Xb, y_all[m])
    xr = np.linspace(vis[m].min(), vis[m].max(), 30)
    ax.plot(xr, bb[0] + bb[1] * xr, color=col, lw=1.6)
xs = np.linspace(vis.min(), vis.max(), 50)
ax.plot(xs, b_simple[0] + b_simple[1] * xs, color="#222222", lw=2.2, ls="--",
        label=f"pooled (β = {b_simple[1]:+.0f})")
ax.set_xlabel("visits_year")
ax.set_title("Within every severity band the slope is negative\n"
             "(1-point bands; 10/10 deciles negative too)", loc="left",
             fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.suptitle("The sign flip: Week 7's aggregate reversal and Week 8's pooled-vs-within\n"
             "correlation, for the third time — now as a regression coefficient",
             x=0.06, ha="left", fontsize=13, fontweight="bold")
fig.text(0.06, 0.03,
         "Decision supported: do NOT cut visits on the pooled +1,712 — severity confounds it (r = +0.85).\n"
         "Within-band slopes are the patient-level reading. All 1,400 rows (C3 is a full-data refutation, as briefed).",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.16, top=0.78, wspace=0.12)
out_sf = vizlib.save_fig(fig, os.path.join(HERE, "partC_signflip.png"),
                         note="Source: clinic_costs.csv (CDB601220 Week 9). Lines are within-band OLS fits (mylib.ols_qr). "
                              "Synthetic data.")
plt.close(fig)
print(f"wrote partC_signflip.png -> {out_sf}")

# ---------------------------------------------------------------- C4
print("\nC4 · honest model on train (979): coef table + residual panel")
b_tr = b_hon
se_tr = mylib.ols_se(X1[tr], y_all[tr], b_tr)
tab = reglib.coef_table(n1, b_tr, se_tr)
print(tab.to_string())
md += ["## C4 · Coefficient table (honest model, 979 training rows)", "",
       "*(Fitted on the 979 training rows; the intercept differs from B2's, "
       "which was fit on all 1,400 — this table reports the training fit, as "
       "briefed. se = √(diag(σ²(X′X)⁻¹)), σ² = SSE/(n−p), computed by "
       "`mylib.ols_se`. No p-values: this data came from a generator we have "
       "not seen, and a p-value would be a claim about how it arose.)*", ""]
md.append("```\n" + tab.to_string() + "\n```")
targets = {"intercept": (8196.6588, 612.4957), "severity_index": (2756.1647, 88.2457),
           "visits_year": (-564.3711, 62.2455), "insured": (-1323.3634, 168.6834),
           "chronic_conditions": (46.6116, 84.0616)}
for cname, (eb, ese) in targets.items():
    j = n1.index(cname)
    cs.check(f"C4 beta {cname}", float(b_tr[j]), eb, tol=0.01)
    cs.check(f"C4 se {cname}", float(se_tr[j]), ese, tol=0.01)
md += ["",
       "**Three columns I would drop first:** `chronic_conditions` (|t| = 0.55), "
       "`region=South` (|t| ≈ 0.24) and `region=West` (|t| ≈ 0.67) — their "
       "coefficients are smaller than their own standard errors, so on these "
       "979 rows the data cannot separate them from zero (dropping the "
       "smallest-|t| region dummy is also the standard reference-category "
       "hygiene; `region=North` at |t| = 0.76 goes next if one must go).",
       "",
       "`|t| < 1` for `chronic_conditions` means the *estimate* (46.6 PKR) is "
       "less than one standard error (84.1) from zero **in this model, on this "
       "split** — it does not mean chronic conditions don't matter. Severity "
       "and visits already carry the sickness signal (r ≈ 0.85 world), so "
       "chronic count's partial effect is what remains after its correlated "
       "cousins have taken their share, and what remains is small relative to "
       "its noise. Clinically important ≠ marginally identified in a given "
       "regression; dropping it is a statement about this design matrix, not "
       "about medicine.", "",
       "Residual panel: see `partC_residuals.png` (residuals vs fitted, scale-"
       "location, QQ via reglib's own normal quantile, residuals vs leverage "
       "with Cook's distance). Leverage/Cook top rows are listed in the script "
       "output; reglib draws, mylib computed the fit."]

yhat_tr = X1[tr] @ b_tr
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
reglib.residual_panel(axes.ravel(), y_all[tr], yhat_tr)
fig.suptitle("Honest nine, training rows (n=979): residual panel\n"
             "(drawn by reglib.residual_panel from my fitted values)",
             x=0.06, ha="left", fontsize=13, fontweight="bold")
fig.text(0.06, 0.02,
         "Decision supported: judge spread/skew/outliers before quoting any coefficient's precision.\n"
         "Fitted values from mylib.ols_qr on Matrix 1 restricted to the 979 seed-9 training rows.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.10, top=0.88, hspace=0.35, wspace=0.25)
out_rp = vizlib.save_fig(fig, os.path.join(HERE, "partC_residuals.png"),
                         note="Source: clinic_costs.csv (CDB601220 Week 9), honest nine on seed-9 train split. Synthetic data.")
plt.close(fig)
print(f"wrote partC_residuals.png -> {out_rp}")
lev = reglib.leverage_report(X1[tr], y_all[tr], yhat_tr, top=5)
print("leverage top-5:\n", lev.to_string() if hasattr(lev, "to_string") else lev)

# ---------------------------------------------------------------- CSV
recs = [
    {"model": "honest_nine", "split": "train979", "r2": h_tr, "adj_r2": h_adj,
     "rmse": mylib.rmse(y_all[tr], X1[tr] @ b_hon), "mae": mylib.mae(y_all[tr], X1[tr] @ b_hon)},
    {"model": "honest_nine", "split": "test421", "r2": h_te, "adj_r2": float("nan"),
     "rmse": h_rm, "mae": h_ma},
    {"model": "memo_plus_cost_outpatient", "split": "train979", "r2": m_tr, "adj_r2": m_adj,
     "rmse": mylib.rmse(y_all[tr], Xm[tr] @ b_memo), "mae": mylib.mae(y_all[tr], Xm[tr] @ b_memo)},
    {"model": "memo_plus_cost_outpatient", "split": "test421", "r2": m_te, "adj_r2": float("nan"),
     "rmse": m_rm, "mae": m_ma},
    {"model": "simple_visits_full", "split": "all1400", "r2": mylib.r2(y_all, Xs_simple @ b_simple),
     "adj_r2": mylib.adj_r2(y_all, Xs_simple @ b_simple, 2),
     "rmse": mylib.rmse(y_all, Xs_simple @ b_simple), "mae": mylib.mae(y_all, Xs_simple @ b_simple)},
    {"model": "visits_plus_severity_full", "split": "all1400", "r2": mylib.r2(y_all, Xs_multi @ b_multi),
     "adj_r2": mylib.adj_r2(y_all, Xs_multi @ b_multi, 3),
     "rmse": mylib.rmse(y_all, Xs_multi @ b_multi), "mae": mylib.mae(y_all, Xs_multi @ b_multi)},
]
for k, r2n, adjn in noise_rows:
    recs.append({"model": f"honest_plus_{k}_noise_cols", "split": "all1400",
                 "r2": r2n, "adj_r2": adjn, "rmse": float("nan"), "mae": float("nan")})
pd.DataFrame(recs).to_csv(os.path.join(HERE, "partC_metrics.csv"), index=False)
print("wrote partC_metrics.csv")

with open(os.path.join(HERE, "partC_note.md"), "w") as f:
    f.write("\n".join(md) + "\n")
print("wrote partC_note.md")

ok = cs.report(strict=True)
sys.exit(0 if ok else 1)
