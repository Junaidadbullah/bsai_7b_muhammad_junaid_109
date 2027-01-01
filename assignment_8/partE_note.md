# Week 8 — Task E note: what reduction buys, what leakage costs

All numbers from `partE_reduce.py` (stratified seed-42 70/30 split; median
imputation and scaling fitted on train only, inside each pipeline; majority
baseline always printed). Brief anchors from its reference pipeline are
quoted where they differ from this run's declared config — differences are
config differences, stated, never fudged (the repo's standing rule from
Weeks 6-7).

## E1 — reducers on the 24 core columns

| model | acc | AUC |
|---|---:|---:|
| majority baseline (predict all-clear) | 0.7410 | — |
| full 24 → LR | 0.8715 | 0.9295 |
| SelectKBest(MI, k=10) → LR | 0.8733 | 0.9304 |
| PCA k=2 → LR | 0.8396 | 0.8893 |
| PCA k=4 → LR | 0.8607 | 0.9116 |
| PCA k=6 → LR | 0.8663 | 0.9201 |
| PCA k=10 → LR | 0.8674 | 0.9213 |
| PCA k=19 → LR | 0.8719 | 0.9274 |
| LDA(1) → LR | 0.8693 | 0.9276 |
| **leak demo only:** meds_dispensed alone | 0.9678 | 0.9676 |
| **leak demo only:** core24 + meds_dispensed | 0.9774 | 0.9936 |

Brief anchors: full 0.8707/0.9260, PCA k19 0.8686/0.9226, LDA 0.8706/0.9242,
+meds 0.9754/0.9937. This run sits ~0.001-0.005 above them — a declared
config difference (impute/scale inside the split, LR C=1.0), not a fudge.

**MI ranking** (train rows, median-filled): glucose block, bmi, blood
pressures, hba1c, hdl, triglycerides, crp lead — the metabolic block Task D
found unsupervised. **VarianceThreshold trap, demonstrated:** on raw
columns every core column has variance > 0, so threshold 0 keeps 24/24 —
but the raw variances span ~10^10 (income-scale) to ~10^-1, so any raw
threshold separates *units*, not importance; standardised, every column
has variance ≈ 1 and the filter can only remove a constant. Threshold on
standardised data or not at all.

**Reading:** reduction costs nothing here because the signal is
low-dimensional (Task D's PC1 is the metabolic block) and the correlated
blocks vote together. PCA at k=19 has rotated, not reduced. One supervised
axis (LDA) carries what nineteen unsupervised ones carry. What reduction
buys is not accuracy — it is a model a clinician can read.

The two `meds_dispensed` rows are printed to size the leak (`after`
column, Task A), never as candidate models: 0.968 acc from a column
recorded after the diagnosis it "predicts".

## E2 — t-SNE honesty check

Standardised 24 core columns, 1,500-row subsample (seed 42), PCA
initialisation. Spearman between t-SNE-plane and PCA-2D pairwise
distances: **+0.700** at perplexity 30 (brief +0.695); perplexity 5 →
+0.670, 50 → +0.749; repeat seed 7 → +0.700 (stable to 3 dp — the plane is
reproducible, its meaning is the caveat). Pure-noise control (Gaussian
data, no structure): **+0.179** — t-SNE still draws blob-like structure
from nothing. The four warnings are printed in full in the script output:
sizes/distances not quantitative, perplexity changes the picture, axes
meaningless and runs seed-dependent, apparent clusters arise in noise.
Use t-SNE to hypothesise, never to conclude.

## E3 — the leak demo

Declared method (script): balanced 200-row subsample (100+100, seed 42),
labels permuted (seed 42) so the target is pure noise; SelectKBest(MI,
k=10)+LR on a 70/30 split. **Chance 0.5000 · honest 0.4333 · leaked
0.5667 · gap +0.1333.** Brief's own seeded run: 0.5275 / 0.6610 / +0.1335.
Same setup, near-identical gap, different seed/selector — stated, own
numbers reported. On noise, honest selection sits at chance; leaked
selection manufactures +0.13 accuracy from the test rows it was allowed
to see. At n=200 that is the difference between chance and publishable;
at n=9,000 the same mistake is smaller per row and identical in kind —
and in this file `meds_dispensed` is that mistake wearing a lab coat.
