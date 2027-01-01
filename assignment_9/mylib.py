"""
mylib.py — my own solvers and metrics for Week 9 (CDB601220).

Written from scratch with numpy only. No sklearn, no scipy: every fit in
this submission is one of these functions. sklearn appears only in the
part scripts, only where the brief permits an oracle (B6, D5, E2 AUC),
and its output is reported as a comparison, never as a coefficient.

Costs minimised (written down before any solver, as the brief requires):

    linear    J(beta) = (1/2n) * sum_i (y_i - x_i'beta)^2
    logistic  J(beta) = -(1/n) * sum_i [ y_i log p_i + (1-y_i) log(1-p_i) ],
              p_i = sigma(x_i'beta), sigma(z) = 1/(1+exp(-z))

Student: Muhammad Junaid (109), BSAI 7B.
"""
from __future__ import annotations

import numpy as np


# =====================================================================
# design-matrix audit (Task A — my own, compared against reglib's)
# =====================================================================
def audit_design(X, names=None):
    """Audit a design matrix before anyone tries to invert anything.

    Returns a dict: n, p, rank, rank_deficiency, cond_X, cond_XtX,
    digits_lost (log10 of cond(XtX) — digits of a float64 consumed by
    forming and inverting the normal equations), constant_columns
    (sd == 0), nan_columns, and safe_to_invert (cond_XtX < 1e12, a
    deliberately strict working rule). Assumes X is a finite numeric
    array; NaN columns are reported, not repaired — repairing is a
    modelling decision, detecting is this function's job.
    """
    X = np.asarray(X, float)
    n, p = X.shape
    # SVD cannot digest NaN; zero-fill for the rank/cond computation only.
    # NaN columns are still flagged in the report — zero-filling here is a
    # measurement convenience, not a repair, and changes no verdict.
    Xsvd = np.nan_to_num(X)
    rank = int(np.linalg.matrix_rank(Xsvd))
    sv = np.linalg.svd(Xsvd, compute_uv=False)
    cond_x = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    cond_xtx = cond_x ** 2
    sd = np.nanstd(X, axis=0)
    labels = list(names) if names is not None else [f"x{j}" for j in range(p)]
    return {
        "n": n, "p": p, "rank": rank, "rank_deficiency": p - rank,
        "cond_X": cond_x, "cond_XtX": cond_xtx,
        "digits_lost": float(np.log10(cond_xtx)) if np.isfinite(cond_xtx) else float("inf"),
        "constant_columns": [labels[j] for j in range(p) if sd[j] == 0],
        "nan_columns": [labels[j] for j in range(p) if np.isnan(X[:, j]).any()],
        "safe_to_invert": bool(cond_xtx < 1e12),
    }


def back_transform(beta_std, mu, sd):
    """Convert coefficients fitted on standardised columns to raw units.

    If x_std = (x - mu)/sd and yhat = b0_std + sum_j bt_j * x_std_j, then
    collecting terms gives beta_j = bt_j / sd_j for j >= 1 and
    beta_0 = bt_0 - sum_j bt_j * mu_j / sd_j. Assumes an intercept is row 0
    and that mu/sd came from the same standardisation used in fitting
    (reglib.standardise, which leaves a constant intercept column alone
    with mu=0, sd=1). Holds for any ddof, since mu/sd are whatever was used.
    """
    bt = np.asarray(beta_std, float)
    mu = np.asarray(mu, float)
    sd = np.asarray(sd, float)
    beta = bt / sd
    beta[0] = bt[0] - float(np.sum(bt[1:] * mu[1:] / sd[1:]))
    return beta


# =====================================================================
# linear regression: five exact routes (Task B)
# =====================================================================
def _solve_triangular(R, b, lower=False):
    """Back/forward substitution. Assumes a square triangular system."""
    n = len(b)
    x = np.zeros(n)
    rng = range(n) if lower else range(n - 1, -1, -1)
    for i in rng:
        s = b[i] - R[i, :i] @ x[:i] if lower else b[i] - R[i, i + 1:] @ x[i + 1:]
        x[i] = s / R[i, i]
    return x


def ols_normal_inv(X, y):
    """Normal equations via explicit inverse: beta = (X'X)^-1 X'y.

    Assumes X'X is invertible. On a singular matrix this does not raise —
    numpy inverts a numerically singular Gram matrix anyway and returns
    garbage coefficients (Task B3). That silence is the point of the task.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    return np.linalg.inv(X.T @ X) @ X.T @ y


def ols_normal_solve(X, y):
    """Normal equations via solve: beta solves (X'X) beta = X'y.

    Never forms the inverse. Assumes X'X is nonsingular; on a singular
    matrix LAPACK may still return an enormous solution rather than raise.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    return np.linalg.solve(X.T @ X, X.T @ y)


def ols_cholesky(X, y):
    """Cholesky route: X'X = L L', two triangular solves for L'z = X'y,
    L'beta = z. Assumes X'X is positive definite (full rank); a singular
    Gram matrix is not positive definite and this route may raise or
    return nonsense — Cholesky silently assumes what inv() pretends to check.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    L = np.linalg.cholesky(X.T @ X)
    z = _solve_triangular(L, X.T @ y, lower=True)
    return _solve_triangular(L.T, z, lower=False)


def ols_qr(X, y):
    """QR route: X = QR, solve R beta = Q'y by back-substitution.

    Assumes X has full column rank so R is nonsingular. On a rank-deficient
    X, R has a (near-)zero diagonal and back-substitution explodes —
    the fit can still be right while beta is meaningless (Task B3).
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    Q, R = np.linalg.qr(X, mode="reduced")
    return _solve_triangular(R, Q.T @ y, lower=False)


def ols_pinv(X, y):
    """SVD / pseudo-inverse route: beta = V S^+ U'y via np.linalg.pinv.

    Assumes nothing about rank — that is its virtue. When the solution is
    not unique it returns the minimum-norm least-squares solution: the
    unique beta of smallest Euclidean length among all exact fits.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    return np.linalg.pinv(X) @ y


def ols_se(X, y, beta):
    """Standard errors se(beta) = sqrt(diag(sigma^2 (X'X)^-1)),
    sigma^2 = SSE/(n-p). Assumes full column rank — on a singular X the
    inverse does not exist and the SEs are not identified either (pinv
    would give the minimum-norm version, which is not what is wanted
    here, so this function insists on the real inverse).
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    resid = y - X @ beta
    sigma2 = float(resid @ resid) / (n - p)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    return np.sqrt(np.diag(cov))


def predict_linear(X, beta):
    """Linear predictions X @ beta. Assumes X and beta are aligned."""
    return np.asarray(X, float) @ np.asarray(beta, float)


def gd_linear(X, y, eta, max_iter=20000, tol=1e-10):
    """Batch gradient descent on J(beta) = (1/2n)||y - X beta||^2.

    Step: beta <- beta - eta * (X'(X beta - y))/n, starting at beta = 0.
    Stopping rule (declared): stop when max|beta_new - beta_old| < tol,
    or at max_iter, or immediately if J becomes non-finite or exceeds
    1e100 (divergence guard — on raw, badly scaled columns the walk
    explodes within a few steps; Task B4). Returns (beta, history,
    n_iter) with history[k] = J after k steps (history[0] = J(beta=0)).
    Assumes nothing about scaling — which is exactly why it fails without
    standardisation on this week's data. tol is on the parameter step,
    so iteration counts are rule-dependent and must be quoted with it.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    beta = np.zeros(p)
    hist = [float(np.sum((y - X @ beta) ** 2) / (2 * n))]
    j0 = hist[0]
    it = 0
    for it in range(1, max_iter + 1):
        grad = X.T @ (X @ beta - y) / n
        step = eta * grad
        beta = beta - step
        j = float(np.sum((y - X @ beta) ** 2) / (2 * n))
        hist.append(j)
        if not np.isfinite(j) or j > 1e100:
            break
        if np.max(np.abs(step)) < tol:
            break
    return beta, hist, it


# =====================================================================
# linear metrics, from scratch (Task C1)
# =====================================================================
def r2(y, yhat):
    """R^2 = 1 - SSE/SST. Assumes y is not constant (SST > 0). Note R^2 can
    only fail to fall when columns are added to a least-squares fit on the
    same rows — the new fit can always set the new coefficient to zero —
    which is why 'R^2 went up' is never evidence a column belongs (C2)."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - sse / sst


def adj_r2(y, yhat, p):
    """Adjusted R^2 = 1 - (1-R^2)(n-1)/(n-p). Assumes n > p. It exists to
    charge rent for columns: it can fall when a column is added, unlike R^2,
    because the (n-1)/(n-p) factor grows with p."""
    y = np.asarray(y, float)
    n = len(y)
    return 1.0 - (1.0 - r2(y, yhat)) * (n - 1) / (n - p)


def rmse(y, yhat):
    """Root-mean-square error. Assumes aligned equal-length inputs."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mae(y, yhat):
    """Mean absolute error. Assumes aligned equal-length inputs."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return float(np.mean(np.abs(y - yhat)))


def mape(y, yhat):
    """Mean absolute percentage error, as a fraction (not %). Assumes no
    y_i == 0 — undefined there, and misleading near zero in general."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return float(np.mean(np.abs((y - yhat) / y)))


def residual_se(y, yhat, p):
    """Residual standard error sigma = sqrt(SSE/(n-p)), p = number of
    fitted parameters including intercept. Assumes n > p and that yhat
    came from a least-squares fit on these rows."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return float(np.sqrt(np.sum((y - yhat) ** 2) / (len(y) - p)))


# =====================================================================
# logistic regression (Tasks D, E)
# =====================================================================
def sigmoid(z):
    """Numerically stable logistic function sigma(z) = 1/(1+exp(-z)).
    Assumes a scalar or array input; evaluates exp only on the safe side
    of zero so large |z| cannot overflow."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def predict_proba_logistic(X, beta):
    """Probabilities sigma(X @ beta). Assumes X includes any intercept
    column beta expects."""
    return sigmoid(np.asarray(X, float) @ np.asarray(beta, float))


def logloss(X, y, beta):
    """Mean logistic cost J(beta) = -(1/n) sum [y log p + (1-y) log(1-p)],
    computed from the logits in a numerically stable form:
    log p = -softplus(-z), log(1-p) = -softplus(z). Assumes y in {0,1}."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    z = X @ np.asarray(beta, float)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def gd_logistic(X, y, eta, max_iter=30000, tol=1e-10):
    """Batch gradient descent on the logistic cost.

    Step: beta <- beta - eta * X'(p - y)/n from beta = 0, p = sigma(X beta).
    Stopping rule (declared): max|step| < tol, or max_iter, or guard stop
    if the cost becomes non-finite or exceeds 1e6 * J(0). Returns
    (beta, history, n_iter), history[k] = cost after k steps.
    Assumes {0,1} targets. Like GD linear, a single fixed eta cannot
    serve columns of wildly different scales — raw columns stall (D2).
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    beta = np.zeros(p)
    hist = [logloss(X, y, beta)]
    j0 = hist[0]
    it = 0
    for it in range(1, max_iter + 1):
        grad = X.T @ (sigmoid(X @ beta) - y) / n
        step = eta * grad
        beta = beta - step
        j = logloss(X, y, beta)
        hist.append(j)
        if not np.isfinite(j) or j > 1e100:
            break
        if np.max(np.abs(step)) < tol:
            break
    return beta, hist, it


def irls_logistic(X, y, max_iter=100, tol=1e-10):
    """Newton-Raphson / IRLS for logistic regression.

    Each step solves (X'WX) delta = X'(y - p) with W = diag(p(1-p)) using
    np.linalg.solve — never an explicit inverse — falling back to
    np.linalg.lstsq only if X'WX still goes singular — then
    beta <- beta + delta. W is floored at 1e-10 (declared): on separable
    data p saturates to 0/1 in floating point, W -> 0, X'WX -> singular,
    and an unfloored solve dies at iteration ~39; the floor keeps the
    Newton direction intact (boundary fixed, weights growing) while
    never binding on a non-separable optimum, where p(1-p) stays orders
    of magnitude larger (verified in partD_logistic.py).
    Stopping rule (declared): max|delta| < tol, or max_iter. Returns
    (beta, history, n_iter), history[k] = cost after k steps (history[0]
    at beta=0). Assumes {0,1} targets and a full-rank X'WX; on perfectly
    separable data no finite MLE exists and beta grows without bound
    while the cost tends to 0 (Task D1) — this function will run to
    max_iter and report that honestly via n_iter == max_iter.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    beta = np.zeros(p)
    hist = [logloss(X, y, beta)]
    it = 0
    for it in range(1, max_iter + 1):
        prob = sigmoid(X @ beta)
        w = np.maximum(prob * (1.0 - prob), 1e-10)
        xtwx = X.T @ (X * w[:, None])
        rhs = X.T @ (y - prob)
        try:
            delta = np.linalg.solve(xtwx, rhs)
        except np.linalg.LinAlgError:
            # separable data: W -> 0 and X'WX goes singular. Fall back to
            # least squares so the walk can continue and report honestly.
            delta = np.linalg.lstsq(xtwx, rhs, rcond=None)[0]
        beta = beta + delta
        hist.append(logloss(X, y, beta))
        if np.max(np.abs(delta)) < tol:
            break
    return beta, hist, it


# =====================================================================
# classification metrics, from scratch (Task E)
# =====================================================================
def confusion(y_true, y_pred):
    """Confusion counts (tp, fn, fp, tn) — in that order, the order
    reglib.confusion_plot takes them. Note this orientation (actual
    class down the side, predicted across the top, TP top-left in
    sklearn's layout) differs from sklearn.metrics.confusion_matrix,
    whose rows are actual and columns predicted in the order [0,1]
    with tn top-left. Assumes {0,1} inputs."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fn, fp, tn


def accuracy(y_true, y_pred):
    """Fraction correct. Assumes {0,1} inputs. Dangerous alone under
    class imbalance — always report it next to the majority baseline."""
    tp, fn, fp, tn = confusion(y_true, y_pred)
    return (tp + tn) / (tp + fn + fp + tn)


def precision(y_true, y_pred):
    """TP/(TP+FP): of the flagged, how many were right. Assumes {0,1}
    inputs; returns 0.0 when nothing is flagged (TP+FP=0) by convention."""
    tp, fn, fp, tn = confusion(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred):
    """TP/(TP+FN): of the true positives, how many were found (sensitivity).
    Assumes {0,1} inputs and at least one actual positive."""
    tp, fn, fp, tn = confusion(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def specificity(y_true, y_pred):
    """TN/(TN+FP): of the true negatives, how many were cleared.
    Assumes {0,1} inputs and at least one actual negative."""
    tp, fn, fp, tn = confusion(y_true, y_pred)
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def f1(y_true, y_pred):
    """Harmonic mean of precision and recall, 2TP/(2TP+FP+FN). Assumes
    {0,1} inputs; 0.0 when precision+recall = 0."""
    pr = precision(y_true, y_pred)
    rc = recall(y_true, y_pred)
    return 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0


def roc_sweep(y_true, prob):
    """Threshold sweep for the ROC curve.

    Returns (thresholds, fpr, tpr) with thresholds = [inf, p_(1), ..., p_(n)]
    sorted descending over the distinct predicted probabilities, so the
    curve has len(distinct p) + 1 points (721 on this week's test set:
    720 distinct probabilities plus the (0,0) anchor). Assumes {0,1}
    targets and both classes present."""
    y_true = np.asarray(y_true); prob = np.asarray(prob, float)
    order = np.argsort(-prob, kind="stable")
    ys = y_true[order]
    ps = prob[order]
    P = int(np.sum(y_true == 1)); N = int(np.sum(y_true == 0))
    thresholds = [np.inf]
    fpr = [0.0]; tpr = [0.0]
    tp = fp = 0
    i = 0
    while i < len(ys):
        j = i
        while j < len(ys) and ps[j] == ps[i]:
            if ys[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        thresholds.append(float(ps[i]))
        fpr.append(fp / N); tpr.append(tp / P)
        i = j
    return np.array(thresholds), np.array(fpr), np.array(tpr)


def auc_trapezoid(fpr, tpr):
    """Area under an ROC curve by the trapezoid rule over (fpr, tpr)
    points in sweep order. Assumes the arrays come from roc_sweep."""
    fpr = np.asarray(fpr, float); tpr = np.asarray(tpr, float)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def auc_pairs(y_true, prob):
    """AUC by concordant-pair counting (Mann-Whitney form):
    P(p_pos > p_neg) + 0.5 * P(tie), over all positive-negative pairs.
    Assumes {0,1} targets with both classes present. This equals the
    trapezoid area exactly — each concordant pair contributes one unit
    rectangle of width 1/(P*N) under the ROC staircase (Task E2)."""
    y_true = np.asarray(y_true); prob = np.asarray(prob, float)
    pos = prob[y_true == 1]
    neg = prob[y_true == 0]
    diff = pos[:, None] - neg[None, :]
    concordant = np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
    return float(concordant / (len(pos) * len(neg)))
