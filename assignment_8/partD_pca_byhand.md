# Week 8 — Task D1: the five-patient PCA derivation, by hand

`data/pca_five.csv`: bmi = (24, 26, 28, 30, 32), sbp_mmhg = (118, 126, 122, 130, 134), n = 5, p = 2.

**Means and sds (ddof = 1).** mean(bmi) = 140/5 = **28.0**; squared deviations
16+4+0+4+16 = 40, so var = 40/4 = 10, sd = √10 = **3.162278**.
mean(sbp) = 630/5 = **126.0**; squared deviations 64+0+16+16+64 = 160, var = 160/4 = 40, sd = √40 = **6.324555**.

**Steps 1-2 — standardise.** z = (x − mean)/sd:

| patient | z(bmi) | z(sbp) |
|---|---:|---:|
| 1 | −4/√10 = −1.26491 | −8/√40 = −1.26491 |
| 2 | −2/√10 = −0.63246 | 0/√40 = 0 |
| 3 | 0 | −4/√40 = −0.63246 |
| 4 | +0.63246 | +0.63246 |
| 5 | +1.26491 | +1.26491 |

**Step 3 — covariance of the standardised columns.**
var(z) = Σz²/(n−1) = (1.6+0.4+0+0.4+1.6)/4 = 1.0 on the diagonal (by construction).
Cross term: Σ z_bmi·z_sbp = 1.6 + 0 + 0 + 0.4 + 1.6 = 3.6; ÷4 = 0.9.

S = [[1.0, 0.9], [0.9, 1.0]] — exactly.

**Steps 4-6 — eigenvalues.** det(S − λI) = (1−λ)² − 0.81 = 0 ⇒ 1−λ = ±0.9 ⇒
**λ₁ = 1.9, λ₂ = 0.1**, exactly.

**Step 7 — eigenvectors.** For λ₁ = 1.9: (S − 1.9I)w = 0 gives −0.9w₁ + 0.9w₂ = 0, so
w₁ = w₂; unit length ⇒ **w₁ = (0.707107, 0.707107)**. For λ₂ = 0.1: w₁ = −w₂ ⇒
**w₂ = (−0.707107, 0.707107)** (up to sign, which is arbitrary in every implementation).

**Step 8 — perpendicular?** w₁·w₂ = (0.707107)(−0.707107) + (0.707107)(0.707107) = −0.5 + 0.5 = **0**.
It had to be true: S is symmetric, and the spectral theorem says eigenvectors of a real
symmetric matrix belonging to distinct eigenvalues are orthogonal — PCA's axes are
perpendicular by algebra, not by choice.

**Step 9 — scores** (z · w, file order):

PC1 = 0.707107(z_bmi + z_sbp): **−1.78885, −0.44721, −0.44721, +0.89443, +1.78885**
PC2 = 0.707107(−z_bmi + z_sbp): **0, +0.44721, −0.44721, 0, 0**

**Step 10 — explained variance ratio.** λ₁/(λ₁+λ₂) = 1.9/2 = **0.95**; λ₂/2 = **0.05**, exactly.

**Check.** var(PC1 scores, ddof=1) = (3.2+0.2+0.2+0.8+3.2)/4 = 7.6/4 = **1.9**;
var(PC2) = (0+0.2+0.2+0+0)/4 = **0.1** — the eigenvalues again, as they must be: each
component's variance *is* its eigenvalue.

**Two required sentences.**
λ₁ + λ₂ = 2 = the number of columns, because the eigenvalues sum to the trace of S,
and after standardisation every diagonal entry of S is a variance of 1, so the trace
equals p — the total standardised variance is exactly one unit per column.
The standardised covariance matrix came out as [[1, 0.9], [0.9, 1]] — the correlation
matrix — because covariance of standardised columns *is* correlation by definition
(each sd is 1, so cov = Σz₁z₂/(n−1) carries no scale to remove); had I skipped
step 2, S would have been the raw covariance [[10, 18], [18, 40]] with eigenvalues
≈43.4 and ≈6.6 (86.8% / 13.2%) — a true fact about sbp being written in larger
numbers than bmi, and nothing about the patients. That is Task D2 in miniature.

Reproduction: `partD_pca.py` recomputes every quantity above in numpy, then with
`edalib.pca_fit()` and with `sklearn.decomposition.PCA`, and checks all three agree
(scores up to the arbitrary sign of each axis).
