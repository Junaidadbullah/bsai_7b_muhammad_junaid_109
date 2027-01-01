"""
Week 9, Task E — the honest number.

E1 classification metrics from scratch (mylib) on the 720 test rows at
   t = 0.50, vs the do-nothing baseline -> partE_confusion.png.
E2 ROC/AUC three ways (hand 10-patient check on the brief's published
   table; trapezoid; concordant pairs; sklearn oracle) -> partE_roc.png,
   partE_pr.png, partE_calibration.png.
E3 threshold sweep + Ministry costs (FP PKR 4,000, FN PKR 180,000),
   chosen threshold defended -> partE_threshold.png; the meds_dispensed
   leak priced by refitting with it.

Model: mylib.irls_logistic on the seed-9 train split (1680/720), raw
columns (IRLS needs no scaling). Threshold chosen from costs.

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
NUM = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg", "family_history",
       "smoker", "activity_hrs_week"]
SEED = 9
FP_COST, FN_COST = 4000, 180000

cs = reglib.CheckSet("Task E — the honest number")
md = ["# Week 9 — Task E note: the honest number", ""]

scr = pd.read_csv(os.path.join(HERE, "data", "screening_outcomes.csv"))
y_all = scr["diagnosis"].to_numpy(float)
perm = np.random.default_rng(SEED).permutation(len(scr))
n_train = int(0.70 * len(scr))
tr, te = perm[:n_train], perm[n_train:]
X, names = reglib.design_matrix(scr, numeric=NUM, categorical=["sex"],
                                intercept=True, drop_first=True)
beta, _, _ = mylib.irls_logistic(X[tr], y_all[tr], max_iter=100, tol=1e-10)
p_te = mylib.predict_proba_logistic(X[te], beta)
y_te = y_all[te]
prev = float(y_te.mean())
print(f"E1 · test n={len(y_te)}, prevalence {prev:.6f}")

# ---------------------------------------------------------------- E1
pred50 = (p_te >= 0.50).astype(int)
tp, fn, fp, tn = mylib.confusion(y_te, pred50)
acc = mylib.accuracy(y_te, pred50)
baseline = 1 - prev
print(f"  t=0.50: TP {tp} FN {fn} FP {fp} TN {tn} | acc {acc:.6f} | "
      f"prec {mylib.precision(y_te, pred50):.6f} rec {mylib.recall(y_te, pred50):.6f} "
      f"F1 {mylib.f1(y_te, pred50):.6f} spec {mylib.specificity(y_te, pred50):.6f}")
print(f"  do-nothing (all clear): acc {baseline:.6f}")
cs.check("E1 prevalence", prev, 0.076389, tol=1e-6)
cs.check("E1 baseline acc", baseline, 0.923611, tol=1e-6)
cs.check("E1 TP", tp, 1, tol=0); cs.check("E1 FN", fn, 54, tol=0)
cs.check("E1 FP", fp, 5, tol=0); cs.check("E1 TN", tn, 660, tol=0)
cs.check("E1 accuracy", acc, 0.918056, tol=1e-6)
cs.check("E1 precision", mylib.precision(y_te, pred50), 0.166667, tol=1e-5)
cs.check("E1 recall", mylib.recall(y_te, pred50), 0.018182, tol=1e-5)
cs.check("E1 F1", mylib.f1(y_te, pred50), 0.032787, tol=1e-5)
cs.check("E1 specificity", mylib.specificity(y_te, pred50), 0.992481, tol=1e-5)
md += ["## E1 · The metrics, and the model that beats yours", "",
       f"Test prevalence {prev:.6f} (55 of 720). At t = 0.50: TP {tp}, FN {fn}, "
       f"FP {fp}, TN {tn} — accuracy {acc:.6f}, precision "
       f"{mylib.precision(y_te, pred50):.6f}, recall {mylib.recall(y_te, pred50):.6f}, "
       f"F1 {mylib.f1(y_te, pred50):.6f}, specificity "
       f"{mylib.specificity(y_te, pred50):.6f}.", "",
       f"**What the memo's '91.8% accurate' actually described:** this model's "
       f"accuracy at the default 0.50 threshold ({acc:.4f} ≈ 91.8%) — a real "
       f"number about a useless operating point that flags one of the 55 "
       f"diagnosed patients. **What a do-nothing model scores:** predicting "
       f"'clear' for everybody scores {baseline:.4f} — *higher* — because at "
       f"7.6% prevalence accuracy mostly rewards silence. The fitted, converged "
       f"model scores {baseline-acc:.4f} *below* the baseline it must beat. "
       "Accuracy without the prevalence next to it is how 91.8% passed review.", "",
       "Orientation: `partE_confusion.png` uses reglib.confusion_plot's layout "
       "(actual-positive top row, predicted-positive left column) — the "
       "*opposite* corner arrangement to sklearn.metrics.confusion_matrix "
       "(which puts TN top-left). Counts are mine (mylib.confusion); reglib "
       "only draws.", ""]

fig, ax = plt.subplots(figsize=(8.5, 6.2))
reglib.confusion_plot(ax, tp, fn, fp, tn)
ax.set_title("Test confusion at t = 0.50 (n=720): 1 of 55 diagnosed found\n"
             "reglib orientation — actual-positive TOP row (opposite sklearn)",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.08, 0.03,
         "Decision supported: none at t=0.50 — this operating point is indefensible (E3 picks by cost).\n"
         "Counts computed by mylib.confusion from my IRLS probabilities; drawn by reglib.confusion_plot.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.15, top=0.88)
out = vizlib.save_fig(fig, os.path.join(HERE, "partE_confusion.png"),
                      note="Source: screening_outcomes.csv (CDB601220 Week 9), seed-9 test split. Synthetic data.")
plt.close(fig)
print(f"wrote partE_confusion.png -> {out}")

# ---------------------------------------------------------------- E2
print("\nE2 · ROC/AUC three ways")
hand = pd.DataFrame({
    "pid": ["Q00005","Q01578","Q00204","Q00841","Q00444","Q00678","Q00484","Q00250","Q00641","Q01644"],
    "y":   [0,1,1,1,0,1,0,0,1,0],
    "p":   [0.600578,0.557679,0.212158,0.123537,0.114367,0.074773,0.061313,0.032861,0.016037,0.004317]})
auc_hand = mylib.auc_pairs(hand["y"].to_numpy(), hand["p"].to_numpy())
n_conc = int(round(auc_hand * 25))
print(f"  hand table (brief's published p): concordant {n_conc}/25, AUC {auc_hand:.4f}")
cs.check("E2 hand AUC 0.64", auc_hand, 0.64, tol=1e-9)
cs.check("E2 hand concordant 16", n_conc, 16, tol=0)

ths, fpr, tpr = mylib.roc_sweep(y_te, p_te)
auc_trap = mylib.auc_trapezoid(fpr, tpr)
auc_pair = mylib.auc_pairs(y_te, p_te)
from sklearn.metrics import roc_auc_score
auc_sk = float(roc_auc_score(y_te, p_te))
print(f"  sweep points {len(ths)} (721 expected incl. inf anchor), trap {auc_trap:.8f}, "
      f"pairs {auc_pair:.8f}, sklearn {auc_sk:.8f}")
cs.check("E2 thresholds 721", len(ths), 721, tol=0)
cs.check("E2 AUC trapezoid", auc_trap, 0.73834586, tol=1e-6)
cs.check("E2 AUC pairs", auc_pair, 0.73834586, tol=1e-6)
cs.check("E2 AUC sklearn", auc_sk, 0.73834586, tol=1e-6)
md += ["## E2 · ROC and AUC, three ways", "",
       f"Hand check on the brief's published 10-patient table: **{n_conc} of 25** "
       f"concordant pairs, AUC = **{auc_hand:.2f}**. On all 720 test rows the "
       f"sweep has {len(ths)} thresholds (720 distinct probabilities + the "
       f"(0,0) anchor) and all three routes agree: trapezoid {auc_trap:.8f}, "
       f"pair-counting {auc_pair:.8f}, sklearn {auc_sk:.8f}.", "",
       "Why trapezoid = pair-counting exactly: each concordant (positive above "
       "negative) pair contributes a 1/(P·N) rectangle under the ROC "
       "staircase, each discordant pair contributes nothing, each tie half — "
       "the trapezoid sum over the empirical ROC *is* the Mann-Whitney U "
       "statistic divided by P·N, computed two ways. Not a coincidence, an "
       "identity (with ties handled by the diagonal segments).", ""]

fig, ax = plt.subplots(figsize=(9.5, 5.8))
reglib.roc_plot(ax, fpr, tpr, auc=auc_trap)
ax.set_title(f"ROC on the 720 test rows: AUC = {auc_trap:.4f} (all three routes agree)\n"
             "AUC says the ranking is informative — E1 says the 0.50 cutpoint wastes it",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.08, 0.03,
         "Decision supported: keep the model, move the threshold (E3) — ranking ≠ operating point.\n"
         "Curve from my sweep (mylib.roc_sweep); diagonal is chance (AUC 0.5).",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.17, top=0.88)
out = vizlib.save_fig(fig, os.path.join(HERE, "partE_roc.png"),
                      note="Source: screening_outcomes.csv (CDB601220 Week 9), seed-9 test split. Synthetic data.")
plt.close(fig)
print(f"wrote partE_roc.png -> {out}")

prec_s, rec_s = [], []
for t in ths:
    pr = (p_te >= t).astype(int) if np.isfinite(t) else np.zeros(len(p_te), int)
    _tp, _fn, _fp, _tn = mylib.confusion(y_te, pr)
    prec_s.append(_tp / (_tp + _fp) if (_tp + _fp) else 1.0)
    rec_s.append(_tp / (_tp + _fn) if (_tp + _fn) else 0.0)
ap = float(np.sum(np.diff([0.0] + [-r for r in rec_s][::-1]) * 0))  # placeholder replaced below
# average precision by the step integral mylib-style: sum over thresholds of (R_k - R_{k-1}) * P_k
rec_arr = np.array(rec_s); prec_arr = np.array(prec_s)
ap = float(np.sum(np.diff(rec_arr[::-1]) * prec_arr[::-1])) if False else None
# simpler exact AP: iterate thresholds descending, AP += P_k * (R_k - R_{k-1})
ap = 0.0; prev_r = 0.0
for t in ths:
    if not np.isfinite(t):
        continue
    pr = (p_te >= t).astype(int)
    _tp, _fn, _fp, _tn = mylib.confusion(y_te, pr)
    P = _tp / (_tp + _fp) if (_tp + _fp) else 0.0
    R = _tp / (_tp + _fn) if (_tp + _fn) else 0.0
    ap += P * (R - prev_r)
    prev_r = R
fig, ax = plt.subplots(figsize=(9.5, 5.8))
reglib.pr_plot(ax, rec_arr, prec_arr, baseline=prev, ap=ap)
ax.set_title(f"Precision-recall: baseline is the prevalence {prev:.4f}, not 0.5\n"
             "at 7.6% positives the PR curve is the honest one ROC hides behind",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.08, 0.03,
         "Decision supported: judge this screening model by PR + costs (E3), not ROC alone.\n"
         "AP from my threshold sweep; baseline = test prevalence.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.17, top=0.88)
out = vizlib.save_fig(fig, os.path.join(HERE, "partE_pr.png"),
                      note="Source: screening_outcomes.csv (CDB601220 Week 9), seed-9 test split. Synthetic data.")
plt.close(fig)
print(f"wrote partE_pr.png -> {out} (AP={ap:.4f})")

fig, ax = plt.subplots(figsize=(9.5, 5.8))
cal = reglib.calibration_plot(ax, p_te, y_te, bins=10)
ax.set_title("Calibration: mean predicted vs observed frequency (equal-count bins)\n"
             "ROC cannot say this — ranking perfect, probabilities meaningless, still AUC 0.74",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.08, 0.03,
         "Decision supported: quote probabilities only where this curve hugs the diagonal.\n"
         "Bins are equal-count (reglib); points are my test probabilities vs outcomes.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.17, top=0.88)
out = vizlib.save_fig(fig, os.path.join(HERE, "partE_calibration.png"),
                      note="Source: screening_outcomes.csv (CDB601220 Week 9), seed-9 test split. Synthetic data.")
plt.close(fig)
print(f"wrote partE_calibration.png -> {out}")
print("calibration table:\n", cal.to_string())
md += ["## E2 (continued) · PR and calibration", "",
       f"PR baseline = prevalence {prev:.4f} (a model that says 'diagnosed' at "
       f"random has precision {prev:.4f} at every recall — the line the curve "
       f"must beat, not 0.5). Average precision (step integral over the "
       f"sweep) = {ap:.4f}.", "",
       "What calibration says that ROC cannot: ROC/AUC is purely ordinal — it "
       "would be unchanged by any monotone squashing of the probabilities — "
       "while the calibration curve checks whether 'p = 0.3' actually means "
       "30% (table in script output). A ministry booking confirmatory tests "
       "*by probability* needs the second fact, not the first.", ""]

# ---------------------------------------------------------------- E3
print("\nE3 · thresholds and costs")
rows = []
for t in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90]:
    pr = (p_te >= t).astype(int)
    _tp, _fn, _fp, _tn = mylib.confusion(y_te, pr)
    rows.append({"t": t, "tp": _tp, "fn": _fn, "fp": _fp, "tn": _tn,
                 "prec": mylib.precision(y_te, pr), "rec": mylib.recall(y_te, pr),
                 "f1": mylib.f1(y_te, pr), "acc": mylib.accuracy(y_te, pr),
                 "cost": _fp * FP_COST + _fn * FN_COST})
    print(f"  t={t:.2f} TP {_tp} FN {_fn} FP {_fp} TN {_tn} prec {rows[-1]['prec']:.4f} "
          f"rec {rows[-1]['rec']:.4f} F1 {rows[-1]['f1']:.4f} acc {rows[-1]['acc']:.4f} "
          f"cost {_fp*FP_COST+_fn*FN_COST:>10,}")
exp_t = {0.05:(50,5,392,273),0.10:(37,18,195,470),0.15:(22,33,115,550),
         0.20:(14,41,65,600),0.30:(8,47,22,643),0.50:(1,54,5,660),
         0.70:(0,55,0,665),0.90:(0,55,0,665)}
for r in rows:
    e = exp_t[r["t"]]
    cs.check(f"E3 t={r['t']} counts", [r["tp"],r["fn"],r["fp"],r["tn"]], list(e), tol=0)
cs.check("E3 best F1 at 0.10", max(rows, key=lambda r: r["f1"])["t"], 0.10, tol=0)

grid = np.unique(np.round(p_te, 6))
best = None
for t in grid:
    pr = (p_te >= t).astype(int)
    _tp, _fn, _fp, _tn = mylib.confusion(y_te, pr)
    c = _fp * FP_COST + _fn * FN_COST
    if best is None or c < best[1]:
        best = (float(t), int(c), _tp, _fn, _fp, _tn)
print(f"  cost-optimal threshold on the full sweep: t={best[0]:.6f} cost {best[1]:,} "
      f"(TP {best[2]} FN {best[3]} FP {best[4]} TN {best[5]})")
for t in [0.01, 0.02, 0.03, 0.04, 0.05]:
    pr = (p_te >= t).astype(int)
    _tp, _fn, _fp, _tn = mylib.confusion(y_te, pr)
    print(f"    t={t:.2f}: cost {_fp*FP_COST+_fn*FN_COST:,} (TP {_tp} FN {_fn} FP {_fp})")
CHOSEN = best[0]
md += ["## E3 · A threshold chosen from costs", "",
       "| t | TP | FN | FP | TN | precision | recall | F1 | accuracy | cost (PKR) |",
       "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    md.append(f"| {r['t']:.2f} | {r['tp']} | {r['fn']} | {r['fp']} | {r['tn']} | "
              f"{r['prec']:.4f} | {r['rec']:.4f} | {r['f1']:.4f} | {r['acc']:.4f} | {r['cost']:,} |")
md += ["",
       f"Best F1 is at t = 0.10 (F1 = {max(r['f1'] for r in rows):.6f}), but F1 is "
       "not the Ministry's loss function. At FP = PKR 4,000 and FN = PKR "
       f"180,000, total cost over the 720 test rows is minimised at "
       f"**t = {CHOSEN:.4f}** (cost PKR {best[1]:,}: TP {best[2]}, FN {best[3]}, "
       f"FP {best[4]}) — defended as follows: a missed diagnosis costs 45× a "
       "confirmatory test, so the cost-optimal rule flags aggressively and "
       "buys false alarms cheaply; and note that at t = 0.70 the model "
       "predicts 'clear' for all 720 and scores its *best accuracy of the "
       "sweep* (0.9236) while missing every case — accuracy and usefulness "
       "part company completely at this prevalence. The chosen t is marked "
       "on `partE_threshold.png`; it is a cost decision about the Ministry's "
       "4000:180000 asymmetry, stated so it can be argued with.", ""]

ts_grid = np.linspace(0.0, 1.0, 201)
curves = {"precision": [], "recall": [], "F1": [], "accuracy": []}
for t in ts_grid:
    pr = (p_te >= t).astype(int)
    curves["precision"].append(mylib.precision(y_te, pr))
    curves["recall"].append(mylib.recall(y_te, pr))
    curves["F1"].append(mylib.f1(y_te, pr))
    curves["accuracy"].append(mylib.accuracy(y_te, pr))
fig, ax = plt.subplots(figsize=(10.5, 5.8))
reglib.threshold_plot(ax, ts_grid, curves, chosen=CHOSEN)
ax.set_title(f"Metrics vs threshold (720 test rows): chosen t = {CHOSEN:.4f} by cost\n"
             "FP PKR 4,000 vs FN PKR 180,000 — not the default 0.50, not max-F1",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.07, 0.03,
         "Decision supported: ship t at the cost minimum (dashed), re-cost it if the 4,000/180,000 figures change.\n"
         "Accuracy peaks at t>=0.70 by predicting clear for everyone — the curve to ignore.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.17, top=0.88)
out = vizlib.save_fig(fig, os.path.join(HERE, "partE_threshold.png"),
                      note="Source: screening_outcomes.csv (CDB601220 Week 9), seed-9 test split. Synthetic data.")
plt.close(fig)
print(f"wrote partE_threshold.png -> {out}")

# leak
print("\nE3 leak · refit with meds_dispensed (kind = after)")
Xl, nl = reglib.design_matrix(scr, numeric=NUM + ["meds_dispensed"],
                              categorical=["sex"], intercept=True, drop_first=True)
beta_l, _, _ = mylib.irls_logistic(Xl[tr], y_all[tr], max_iter=100, tol=1e-10)
p_l = mylib.predict_proba_logistic(Xl[te], beta_l)
pred_l = (p_l >= 0.50).astype(int)
acc_l = mylib.accuracy(y_te, pred_l)
f1_l = mylib.f1(y_te, pred_l)
auc_l = mylib.auc_pairs(y_te, p_l)
b_med = float(beta_l[nl.index("meds_dispensed")])
print(f"  acc@0.5 {acc_l:.6f} F1 {f1_l:.6f} AUC {auc_l:.6f} beta(meds) {b_med:+.5f} OR {np.exp(b_med):.2f}")
cs.check("E3 leak acc", acc_l, 0.966667, tol=1e-5)
cs.check("E3 leak F1", f1_l, 0.796610, tol=1e-5)
cs.check("E3 leak AUC", auc_l, 0.968530, tol=1e-5)
cs.check("E3 leak beta(meds)", b_med, 6.42007, tol=1e-4)
cs.check("E3 leak OR", float(np.exp(b_med)), 614.05, tol=0.05)
md += ["## E3 (continued) · The price of the leaked column", "",
       f"Adding `meds_dispensed` (dictionary `kind = after`) and refitting: "
       f"accuracy@0.5 {acc_l:.6f}, F1 {f1_l:.6f}, AUC {auc_l:.6f}, "
       f"β(meds) = {b_med:+.5f}, odds ratio **{np.exp(b_med):.2f}**. An odds "
       "ratio of 614 is not a risk factor; it is the same event written twice "
       "— the column is dispensed *because* the diagnosis was made, so the "
       "model has learned to read the treatment decision as a predictor of "
       "the diagnosis that caused it.", "",
       "How I would have found it without the dictionary: by the Task A "
       "mechanical tests — a column more predictable from the target than the "
       "target is from everything else, an odds ratio in the hundreds, and "
       "the workflow question ('when is this recorded, relative to the "
       "diagnosis?') that no statistic can answer for you. What deployment "
       "would have cost: a screening model that requires, as input, a column "
       "that exists only after screening has already produced the answer — "
       "at prediction time the column is empty, the model is unusable "
       "exactly where it was sold to help, and every 'success' in validation "
       "was the leak applauding itself.", ""]

with open(os.path.join(HERE, "partE_note.md"), "w") as f:
    f.write("\n".join(md) + "\n")
print("wrote partE_note.md")

ok = cs.report(strict=True)
sys.exit(0 if ok else 1)
