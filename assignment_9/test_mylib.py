"""
test_mylib.py — mylib checked against every published hand checkpoint.

ols_six (B1), ols_five (B1/C1), logit_four first step + separability
(D1), classifier metrics on a hand example (E1 definitions), AUC
trapezoid==pairs identity on toy data (E2). The big-matrix anchors live
in the part scripts' CheckSets, where the matrices are built.

Run: python3 test_mylib.py   (exit 0 iff all pass)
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
cs = reglib.CheckSet("test_mylib")

# ---------------- ols_six (B1) ----------------
six = pd.read_csv(os.path.join(HERE, "data", "ols_six.csv"))
X6 = np.column_stack([np.ones(len(six)), six["x1_staff_delta"].to_numpy(float),
                      six["x2_shift_delta"].to_numpy(float)])
y6 = six["y_throughput"].to_numpy(float)
cs.check("ols_six X'X diag(6,4,6)", np.diag(X6.T @ X6).tolist(), [6.0, 4.0, 6.0], tol=1e-12)
cs.check("ols_six X'X off-diag 0", float((X6.T @ X6)[0, 1] + (X6.T @ X6)[0, 2] + (X6.T @ X6)[1, 2]), 0.0, tol=1e-12)
cs.check("ols_six X'y (300,32,18)", (X6.T @ y6).tolist(), [300.0, 32.0, 18.0], tol=1e-12)
for name, fn in [("inv", mylib.ols_normal_inv), ("solve", mylib.ols_normal_solve),
                 ("cholesky", mylib.ols_cholesky), ("qr", mylib.ols_qr),
                 ("pinv", mylib.ols_pinv)]:
    cs.check(f"ols_six beta via {name}", fn(X6, y6).tolist(), [50.0, 8.0, 3.0], tol=1e-9)
beta6 = mylib.ols_qr(X6, y6)
e6 = y6 - X6 @ beta6
cs.check("ols_six residuals (+1,-1,-2,+2,+1,-1)", np.round(e6, 9).tolist(),
         [1.0, -1.0, -2.0, 2.0, 1.0, -1.0], tol=1e-9)
cs.check("ols_six SSE 12", float(e6 @ e6), 12.0, tol=1e-9)
cs.check("ols_six R2 155/161", mylib.r2(y6, X6 @ beta6), 155 / 161, tol=1e-10)
cs.check("ols_six sigma2 = 4", mylib.residual_se(y6, X6 @ beta6, 3) ** 2, 4.0, tol=1e-9)
se6 = mylib.ols_se(X6, y6, beta6)
cs.check("ols_six se (0.816497,1,0.816497)", np.round(se6, 6).tolist(),
         [0.816497, 1.0, 0.816497], tol=1e-6)
cs.check("ols_six t(beta1) = 8", float(beta6[1] / se6[1]), 8.0, tol=1e-9)

# ---------------- ols_five (B1/C1) ----------------
five = pd.read_csv(os.path.join(HERE, "data", "ols_five.csv"))
X5 = np.column_stack([np.ones(len(five)), five["hours_studied"].to_numpy(float)])
y5 = five["exam_score"].to_numpy(float)
b5 = mylib.ols_qr(X5, y5)
cs.check("ols_five beta (20,10)", np.round(b5, 9).tolist(), [20.0, 10.0], tol=1e-9)
y5h = X5 @ b5
cs.check("ols_five R2 10/11", mylib.r2(y5, y5h), 10 / 11, tol=1e-10)
cs.check("ols_five RMSE 4.472136", mylib.rmse(y5, y5h), 4.472136, tol=1e-6)
cs.check("ols_five MAE 4.0", mylib.mae(y5, y5h), 4.0, tol=1e-9)
cs.check("ols_five adjR2", mylib.adj_r2(y5, y5h, 2), 1 - (1 - 10 / 11) * 4 / 3, tol=1e-10)
cs.check("ols_five residual_se", mylib.residual_se(y5, y5h, 2),
         float(np.sqrt(float(np.sum((y5 - y5h) ** 2)) / 3)), tol=1e-9)

# ---------------- logit_four (D1) ----------------
four = pd.read_csv(os.path.join(HERE, "data", "logit_four.csv"))
x4 = four["hours_studied"].to_numpy(float)
y4 = four["passed"].to_numpy(float)
X4 = np.column_stack([np.ones(len(four)), x4])
cs.check("logit_four p at 0 = 0.5", mylib.sigmoid(np.zeros(4)).tolist(), [0.5] * 4, tol=1e-15)
cs.check("logit_four J0 = ln2", mylib.logloss(X4, y4, np.zeros(2)),
         0.6931471806, tol=1e-10)
grad0 = X4.T @ (mylib.sigmoid(X4 @ np.zeros(2)) - y4) / len(y4)
cs.check("logit_four dJ/db = 0", float(grad0[0]), 0.0, tol=1e-15)
cs.check("logit_four dJ/dw = -0.5", float(grad0[1]), -0.5, tol=1e-15)
b1 = np.zeros(2) - 1.0 * grad0
cs.check("logit_four one step w=0.5 b=0", np.round(b1, 12).tolist(), [0.0, 0.5], tol=1e-12)
cs.check("logit_four p after step", np.round(mylib.predict_proba_logistic(X4, b1), 6).tolist(),
         [0.622459, 0.731059, 0.817574, 0.880797], tol=1e-6)
cs.check("logit_four J after step", mylib.logloss(X4, y4, b1), 0.6539199902, tol=1e-9)
beta40, hist40, n40 = mylib.irls_logistic(X4, y4, max_iter=40, tol=0)  # tol=0: force 40
cs.check("logit_four IRLS40 boundary 2.5", float(-beta40[0] / beta40[1]), 2.5, tol=1e-6)
cs.check("logit_four IRLS40 beta0 -118.29", float(beta40[0]), -118.29, tol=0.01)
cs.check("logit_four IRLS40 beta1 +47.32", float(beta40[1]), 47.32, tol=0.01)
cs.check("logit_four IRLS40 logloss ~2.86e-11 (order)", hist40[-1] < 1e-9, True)
print(f"  [note] IRLS40 logloss = {hist40[-1]:.3g} (brief 2.86e-11; same order,")
print("         beta matches to 3 decimals — see partD_byhand.md on the W-floor)")

# ---------------- classification metrics (E1 definitions) ----------------
yt = np.array([1, 1, 0, 0, 1, 0, 0, 0])
yp = np.array([1, 0, 1, 0, 1, 0, 0, 1])
tp, fn, fp, tn = mylib.confusion(yt, yp)
cs.check("metrics confusion (2,1,2,3)", (tp, fn, fp, tn), (2, 1, 2, 3))
cs.check("metrics accuracy 5/8", mylib.accuracy(yt, yp), 5 / 8, tol=1e-12)
cs.check("metrics precision 2/4", mylib.precision(yt, yp), 0.5, tol=1e-12)
cs.check("metrics recall 2/3", mylib.recall(yt, yp), 2 / 3, tol=1e-12)
cs.check("metrics specificity 3/5", mylib.specificity(yt, yp), 0.6, tol=1e-12)
cs.check("metrics f1", mylib.f1(yt, yp), 4 / 7, tol=1e-12)

# ---------------- AUC identity (E2) ----------------
rng = np.random.default_rng(0)
y_toy = (rng.random(200) < 0.4).astype(int)
p_toy = rng.random(200)
_th, fpr_t, tpr_t = mylib.roc_sweep(y_toy, p_toy)
cs.check("AUC trapezoid == pairs (toy)", mylib.auc_trapezoid(fpr_t, tpr_t),
         mylib.auc_pairs(y_toy, p_toy), tol=1e-12)
cs.check("AUC perfect = 1", mylib.auc_pairs(np.array([0, 0, 1, 1]),
         np.array([0.1, 0.2, 0.8, 0.9])), 1.0, tol=1e-12)
cs.check("AUC reversed = 0", mylib.auc_pairs(np.array([0, 0, 1, 1]),
         np.array([0.9, 0.8, 0.2, 0.1])), 0.0, tol=1e-12)

# ---------------- audit_design (A1 behaviour) ----------------
Xs = np.column_stack([np.ones(10), np.arange(10.0), np.arange(10.0) * 2])
aud = mylib.audit_design(Xs, ["intercept", "a", "b"])
# (string-valued results: plain asserts, reglib.check is numeric-only)
assert aud["rank_deficiency"] == 1 and aud["nan_columns"] == []
Xn = Xs.copy(); Xn[0, 1] = np.nan
assert mylib.audit_design(Xn, ["i", "a", "b"])["nan_columns"] == ["a"]
print("  [PASS] audit_design rank/NaN detection (asserts)")

ok = cs.report()
sys.exit(0 if ok else 1)
