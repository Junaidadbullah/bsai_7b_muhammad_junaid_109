# Week 9 — Task B by-hand derivations and required sentences

## B1 · `ols_six.csv` — the hand derivation, reproduced in code

X (with intercept) is 6×3. X′X = diag(6, 4, 6) exactly; X′y = (300, 32, 18); (X′X)⁻¹ = diag(1/6, 1/4, 1/6); β = (50, 8, 3) exactly — every one of the five mylib solvers returns (50, 8, 3) here (B2's solvers, checked before they touch 1,400 rows).

Residuals e = [1.0, -1.0, -2.0, 2.0, 1.0, -1.0] (expected +1, −1, −2, +2, +1, −1). SSE = 12, SST = 322, SSR = 310; R² = 0.9627329193 = 155/161; σ² = SSE/(n−p) = 4, σ = 2; se(β) = [0.816497, 1.0, 0.816497]; t(β₁) = 8.000000 = 8.

Σe = Σx₁e = Σx₂e = 0 had to hold: those three sums are X′e, and the normal equations X′Xβ = X′y rearranged give X′(y − Xβ) = X′e = 0 — least squares forces the residuals orthogonal to every column of X, intercept included.

X′X diagonal means x₁ and x₂ are **orthogonal** (after the intercept, their centred cross-product is 0): neither can steal explanatory power from the other, which is why regressing y on x₁ alone also gives β₁ = 8 — confirmed in code below. On `clinic_costs.csv` the predictors are emphatically not orthogonal (r(visits, severity) = +0.85), so a coefficient there is a *partial* effect and single-variable readings will mislead — Task C3 is exactly that failure, measured.

se(β₁) = 1 comes from σ·√(X′X)⁻¹₁₁ = 2·√(1/4) = 2·(1/2) = 1: the (2,2) entry of the inverse is 1/4 because the diagonal Gram matrix inverts entrywise, and σ = 2 exactly. t = 8/1 = 8 follows.

ols_five: β = [20.0, 10.0] (expected (20, 10)) — checked.

## B2 · Five solvers on Matrix 1 — boring, as advertised

Worst pairwise disagreement 7.39e-10 (< 4×10⁻⁹). β(severity) = 2817.22, β(visits) = -591.49, β(insured) = -1353.04. Timings: normal_inv 0.1 ms, normal_solve 0.1 ms, cholesky 0.1 ms, qr 0.7 ms, pinv (SVD) 0.6 ms.

All five agreed here, yet QR is still the one to prefer: Matrix 1's cond(X′X) ≈ 6×10¹² already eats ~13 of float64's ~16 digits (Task A), and the normal-equation routes square the condition number before solving — QR works on X itself (cond ≈ 2.5×10⁶) and never forms X′X, so it keeps ~3 more digits and gives up gracefully later (B3).

## B3 · The same five on the singular matrix

| solver | max|β| (this run) | own-fit R² (this run) | brief's table |
|---|---:|---:|---|
| normal_inv | 22607.8 | -38.175568 | 2.130×10⁵ / −111.023525 |
| normal_solve | 12746.1 | 0.830681 | 2.105×10⁵ / 0.830681 |
| cholesky | 7200.59 | 0.830681 | — / — |
| qr | 1.08158e+17 | 0.830621 | 4.375×10¹⁶ / 0.830681 |
| pinv (SVD) | 6605.58 | 0.830681 | 6.606×10³ / 0.830681 |

The max|β| column is LAPACK/BLAS-path-dependent (the brief's own numbers came from its reference machine) and is reported here as computed; the R² column is the invariant part, and it matches where it must.

1. **Three routes fit identically (R² = 0.830681) on a matrix with no unique solution.** The fitted values Xβ are unique even when β is not: every solution differs from every other by a multiple of the null vector (intercept − East − North − South − West), and X annihilates that direction — X·(null) = 0 — so all solutions project y onto the same column space and produce identical predictions. R² is a property of the projection, not of the coefficient vector; a definite R² with non-identified coefficients is exactly what rank deficiency looks like.

2. **`inv(X′X)` does not even fit (R² < 0).** R² < 0 means the model's in-sample SSE exceeds the total sum of squares: the 'fit' is worse than predicting ȳ on the training data itself. Only this route produces it because only this route materialises (X′X)⁻¹: with cond(X′X) ~10²¹ the computed inverse is rounding noise amplified by the near-zero pivots, and multiplying it through destroys the projection the other routes preserve. `solve` and QR never form the inverse, so their (wild but valid) β still lands in the column space.

3. **Only pinv's coefficients are showable.** QR's reach ~10¹⁶. The pseudo-inverse returns the **minimum-norm** least-squares solution — the unique exact fit with the smallest ‖β‖, i.e. the one orthogonal to the null space, with the unidentified direction set to zero rather than to whatever rounding noise preferred. That is the defensible choice *if* you must report numbers from a singular matrix at all; the honest report is still that the individual coefficients are not identified. **Fix chosen for this submission: drop_first=True** (drop one dummy, keep the intercept) — see Task A.

## B4 · Gradient descent: what was actually unsuitable

Back-transform derivation: with x_std = (x−mu)/sd, ŷ = β̃₀ + Σβ̃ⱼ(xⱼ−muⱼ)/sdⱼ = [β̃₀ − Σβ̃ⱼmuⱼ/sdⱼ] + Σ(β̃ⱼ/sdⱼ)xⱼ, so βⱼ = β̃ⱼ/sdⱼ and β₀ = β̃₀ − Σⱼβ̃ⱼmuⱼ/sdⱼ — implemented as `mylib.back_transform` and verified numerically against QR above (max diff ~10⁻⁸ or better).

Raw-column verdicts (this run, guard-stopped): see script output; the two tiny-η runs stall with β still essentially at its start (max|β−β_QR| is the intercept, 8374.56 — β never left zero).

**The sentence that earns the mark:** gradient descent did not fail on this data — it failed on this data's *units* (sd ratio 53,027×, Task A), because one fixed learning rate cannot serve income (Pkr 10⁵) and bmi (10¹) at once; standardised, the same algorithm converges in 536 steps to J* to eight decimals. This is Week 8's lesson verbatim — scale is a modelling choice, not a property of the world — and the memo's 'data unsuitable for modelling' was its author's learning rate wearing a lab coat.

## B5 · The two-parameter picture

The path zig-zags across a narrow valley (figure): the loss curve shows steady progress and hides that almost every step is spent bouncing between the valley walls — ill-conditioning made visible — whereas a well-scaled problem walks the valley floor in a few steps.

## B6 · Oracle — including the trap in the brief's own instruction

LinearRegression(fit_intercept=False) on Matrix 1 exactly as built (intercept column included) returns R² = 0.7956 and max|sklearn − QR| = 8408 on sklearn 1.9.1 — wrong, silently. sklearn's gelsd least-squares truncates singular values relative to the largest one (income's ~10⁷ dwarfs the rest), and on the raw ill-scaled matrix that cutoff removes real signal directions; the same call on the standardised matrix, raw `np.linalg.lstsq`, and fit_intercept=True on the non-intercept columns all agree with my QR to ~10⁻⁹ (max diff 3.49e-10 for the last). The oracle used here is that last form. Comparison only — no reported coefficient anywhere in this submission comes from sklearn.

