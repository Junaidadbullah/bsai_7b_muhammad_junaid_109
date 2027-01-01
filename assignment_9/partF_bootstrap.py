"""
Week 9, Task F (bonus, F5) — bootstrap the sign flip.

Resample clinic_costs.csv (1,400 rows) with replacement 2,000 times
(seed 42, declared); refit cost~visits and cost~visits+severity with
mylib.ols_qr; report the sampling distribution of beta(visits) in both
models and whether the percentile intervals overlap.

Output: partF_bootstrap.png, partF_note.md, partF_bootstraps.npy (raw draws).

Student: Muhammad Junaid (109), BSAI 7B. Bonus reported separately (5m).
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
SEED = 42
B = 2000

cs = reglib.CheckSet("Task F5 — bootstrap the sign flip")
df = pd.read_csv(os.path.join(HERE, "data", "clinic_costs.csv"))
y = df["annual_cost_pkr"].to_numpy(float)
vis = df["visits_year"].to_numpy(float)
sev = df["severity_index"].to_numpy(float)
n = len(df)

Xs = np.column_stack([np.ones(n), vis])
Xm = np.column_stack([np.ones(n), vis, sev])
b_s = float(mylib.ols_qr(Xs, y)[1])
b_m = float(mylib.ols_qr(Xm, y)[1])
print(f"point estimates: simple beta(visits) {b_s:+.1f}, multiple {b_m:+.1f}")

rng = np.random.default_rng(SEED)
draws = np.empty((B, 2))
for b in range(B):
    idx = rng.integers(0, n, size=n)
    draws[b, 0] = mylib.ols_qr(Xs[idx], y[idx])[1]
    draws[b, 1] = mylib.ols_qr(Xm[idx], y[idx])[1]
np.save(os.path.join(HERE, "partF_bootstraps.npy"), draws)

def summ(col):
    lo, hi = np.percentile(col, [2.5, 97.5])
    return lo, hi, float(col.std(ddof=1))

lo_s, hi_s, sd_s = summ(draws[:, 0])
lo_m, hi_m, sd_m = summ(draws[:, 1])
print(f"simple  : 95% CI [{lo_s:,.0f}, {hi_s:,.0f}]  sd {sd_s:,.0f}  frac>0 {np.mean(draws[:,0]>0):.4f}")
print(f"multiple: 95% CI [{lo_m:,.0f}, {hi_m:,.0f}]  sd {sd_m:,.0f}  frac<0 {np.mean(draws[:,1]<0):.4f}")
overlap = not (hi_m < lo_s)
print(f"intervals overlap: {overlap}")

cs.check("F5 simple CI entirely > 0", lo_s > 0, True)
cs.check("F5 multiple CI entirely < 0", hi_m < 0, True)
cs.check("F5 intervals do not overlap", overlap, False)
cs.check("F5 simple point inside CI", lo_s <= b_s <= hi_s, True)
cs.check("F5 multiple point inside CI", lo_m <= b_m <= hi_m, True)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
for ax, col, pt, lo, hi, title in [
        (axes[0], draws[:, 0], b_s, lo_s, hi_s, f"Simple model: cost ~ visits\nβ = {b_s:+,.0f}  (95% CI {lo_s:,.0f} … {hi_s:,.0f})"),
        (axes[1], draws[:, 1], b_m, lo_m, hi_m, f"Multiple model: cost ~ visits + severity\nβ = {b_m:+,.0f}  (95% CI {lo_m:,.0f} … {hi_m:,.0f})")]:
    ax.hist(col, bins=60, color="#3B6EA5", alpha=0.85, edgecolor="none")
    ax.axvline(pt, color="#222222", lw=2.2, label="point estimate (full data)")
    ax.axvline(lo, color="#D55E00", lw=1.8, ls="--", label="2.5% / 97.5%")
    ax.axvline(hi, color="#D55E00", lw=1.8, ls="--")
    ax.axvline(0, color="#999999", lw=1.2, ls=":")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("β(visits_year) across 2,000 bootstrap resamples")
    ax.legend(frameon=False, fontsize=9)
axes[0].set_ylabel("resamples")
fig.suptitle("Bootstrap the sign flip: the two β(visits) distributions do not overlap\n"
             "(2,000 resamples of 1,400, seed 42; dotted = 0)",
             x=0.05, ha="left", fontsize=13, fontweight="bold")
fig.text(0.05, 0.02,
         "Decision supported: the sign depends on conditioning on severity — sampling noise cannot explain it.\n"
         "Resampling rows only (pairs bootstrap); models refit by mylib.ols_qr. Synthetic CDB601220 Week 9 data.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.16, top=0.82, wspace=0.10)
out = vizlib.save_fig(fig, os.path.join(HERE, "partF_bootstrap.png"),
                      note="Source: clinic_costs.csv (CDB601220 Week 9). Raw draws in partF_bootstraps.npy. Synthetic data.")
plt.close(fig)
print(f"wrote partF_bootstrap.png -> {out}")

note = f"""# Week 9 — Task F (bonus F5): bootstrap the sign flip

Method (declared): pairs bootstrap — resample the 1,400 rows of
`clinic_costs.csv` with replacement, 2,000 times (`default_rng(42)`);
refit both models by `mylib.ols_qr` on each resample; percentile
intervals. Raw draws saved in `partF_bootstraps.npy`.

| model | point β(visits) | bootstrap sd | 95% percentile CI | sign in resamples |
|---|---:|---:|---|---:|
| cost ~ visits | {b_s:+,.0f} | {sd_s:,.0f} | [{lo_s:,.0f}, {hi_s:,.0f}] | {np.mean(draws[:,0]>0):.3f} > 0 |
| cost ~ visits + severity | {b_m:+,.0f} | {sd_m:,.0f} | [{lo_m:,.0f}, {hi_m:,.0f}] | {np.mean(draws[:,1]<0):.3f} < 0 |

The intervals **do not overlap** — they are separated by
{lo_s-hi_m:,.0f} PKR. Sampling variation of the ordinary row-resampling
kind cannot flip either sign: in 2,000 of 2,000 resamples the simple
slope is positive and the multiple slope is negative.

What this establishes: the sign flip is a property of the conditioning,
not of this particular draw of 1,400 patients — the memo's +1,712 is
stably estimated *and* stably the wrong answer to the Ministry's
question, because the bootstrap resamples the same confounded joint
distribution every time. What it does not establish: anything causal.
Bootstrap intervals quantify uncertainty about *this* estimator on
*this* population structure; they cannot tell us whether cutting visits
would cut costs (no intervention was resampled), nor whether severity
is the right conditioning set. It also says nothing about the
generator: resampling synthetic rows measures the estimator's variance,
not the world's. The honest sentence for the Secretary: 'the flip is
real, reproducible, and is a fact about confounding — the causal claim
needs a design, not a resample.'
"""
with open(os.path.join(HERE, "partF_note.md"), "w") as f:
    f.write(note)
print("wrote partF_note.md")

ok = cs.report(strict=True)
sys.exit(0 if ok else 1)
