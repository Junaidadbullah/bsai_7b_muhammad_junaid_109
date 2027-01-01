# Week 9 — Task D by-hand derivation and readings

## D1 · `logit_four.csv` by hand (start w = b = 0, η = 1)

1. p at (0,0) = (0.5, 0.5, 0.5, 0.5) — σ(0) = 1/2 for every row.
2. J = 0.6931471806 = ln 2 (each row contributes −log 0.5).
3. ∂J/∂b = 0.0 exactly — because Σ(y−p) = (0−.5)+(0−.5)+(1−.5)+(1−.5) = 0: two passes, two fails, and at p=0.5 the intercept gradient is the mean error, which is zero.
4. ∂J/∂w = -0.5 exactly.
5. After one step at η=1: w = 0.5, b = -0.0.
6. p after the step = [0.622459, 0.731059, 0.817574, 0.880797] (expected 0.622459, 0.731059, 0.817574, 0.880797).
7. J after the step = 0.6539199902 (expected 0.6539199902) — down from ln 2, as a descent step must be.

## D1 (continued) · separability: the MLE does not exist

| iterations | β0 | β1 | boundary −β0/β1 | log-loss |
|---:|---:|---:|---:|---:|
| 10 | -46.68 | 18.67 | 2.5000000 | 4.41e-05 |
| 100 | -125.50 | 50.20 | 2.5000000 | 6.29e-12 |
| 1000 | -138.06 | 55.22 | 2.5000000 | 5.1e-13 |

At 40 iterations: β = (-118.29, 47.32) — the brief's reference (−118.29, +47.32) to two decimals — boundary 2.5000000, log-loss 2.66e-11 (brief 2.86×10⁻¹¹, same order). Reaching iteration 40 at all requires care: p saturates to 0/1 in floating point, W → 0, X′WX goes singular and a bare solve dies at iteration ~39. `mylib.irls_logistic` floors W at 1e-10 (declared in its docstring): the floor never binds on a non-separable optimum — on the screening fit below, min p(1−p) at the IRLS solution is > 1e-3 — but on separated data it keeps the Newton direction (and hence the boundary) intact while ‖β‖ grows. An unfloored lstsq fallback, by contrast, truncates the small singular direction each step and the boundary drifts to ≈2.66 — tested, rejected, and the reason the floor is there.

Why separability kills the MLE: the four points split perfectly at x = 2.5, so scaling any separating (b, w) by a larger positive factor strictly lowers the loss — the infimum 0 is approached as ‖β‖→∞ but attained by no finite β; the 'solution' is a direction, not a point. Why −β₀/β₁ is still what you report: it is the decision boundary p = 0.5, the only functionally meaningful quantity the fit determines — it converges (2.5000000 from iteration ~10 onward) while the weights' scale, which carries no information once separation holds, runs away.

## D3 · IRLS result (raw columns, 8 iterations at tol 1e-10; brief's reference: 9 at its tol)

Train log-loss 0.28036271 (brief 0.28036271). β(intercept) = -10.861764, β(glucose_mgdl) = 0.031866, β(family_history) = 0.769996, β(activity_hrs_week) = -0.173354 — all matching the brief to its printed precision (iteration *count* is stopping-rule dependent and quoted with the rule).

## D2 · Gradient descent, raw vs standardised

Raw GD after 30,000 steps is still stalled at every η tried (η = 0.1 reaches a log-loss far above ln 2 = 0.693 — worse than predicting 0.5 for everybody; η = 1e-4 and 1e-6 crawl). Standardised, η = 0.5 converges in 1046 steps (brief 1,055 at its stopping rule) to the IRLS log-loss, and the back-transformed β matches IRLS to 4.07e-08. Exact raw-η log-losses are stopping/guard artefacts and are reported in the script output, not checkpointed — the verdict (stalled, orders of magnitude from converged) is the finding.

**Why Newton didn't care about scale (the comparison that earns the mark):** IRLS converged in ~9 iterations on the raw columns where GD needed standardising *and* ~10³ steps. Each Newton step premultiplies the gradient by (X′WX)⁻¹ — the inverse curvature — which rescales every direction by its own local scale (a column measured in 10⁵ gets a 10⁻⁵-sized step along it automatically) and rotates into the valley; a fixed η·gradient step applies one scalar to all directions and must either crawl along the stiff ones or explode along the loose ones. What IRLS costs that GD does not: forming and solving a p×p system every iteration — O(p³) time and O(p²) memory, a full-batch Hessian, and fragility when X′WX is singular (separable data, D1). Choose GD when p is huge, data stream in, or only first-order information is affordable; choose IRLS when p is modest and you want the answer now, in raw units, without a scaling ceremony.

## D4 · Reading the coefficients (odds ratios, not probabilities)

| column | β | odds ratio |
|---|---:|---:|
| intercept | -10.861764 | — |
| age_years | +0.036499 | 1.03717 |
| bmi | +0.069677 | 1.07216 |
| glucose_mgdl | +0.031866 | 1.03238 |
| sbp_mmhg | +0.014166 | 1.01427 |
| family_history | +0.769996 | 2.15976 |
| smoker | +0.451873 | 1.57125 |
| activity_hrs_week | -0.173354 | 0.84084 |
| sex=M | +0.238005 | 1.26872 |

- baseline log-odds when every covariate is 0 (not an odds ratio to quote);
- each additional year of age multiplies the odds of diagnosis by ~1.037 (about +3.7% in odds, not probability);
- each +1 kg/m² of BMI multiplies the odds by ~1.072;
- each +1 mg/dL of fasting glucose multiplies the odds by ~1.032;
- each +1 mmHg systolic multiplies the odds by ~1.014;
- a first-degree relative diagnosed multiplies the odds by ~2.16, other covariates held fixed;
- current smokers' odds are ~1.57× non-smokers', other covariates held fixed;
- each extra hour/week of activity multiplies the odds by ~0.841 (about 16% lower odds);
- males' odds are ~1.27× females', other covariates held fixed.

An odds ratio of 2.16 (family history) at baseline p = 0.05 gives odds 0.0526 → 0.1136 → **p = 0.102**; at p = 0.40 the same multiplier gives odds 0.667 → 1.440 → **p = 0.590**. The same odds ratio moves the two patients by +0.052 and +0.190 — because it multiplies odds, not probability, and probability is a nonlinear squash of odds. '+0.77 → 77% more likely' (the memo-writer's version) is wrong at every baseline, and by a different amount at each.

## D5 · Oracle

LogisticRegression(fit_intercept=False, C=1e12, max_iter=5000, tol=1e-10): max|sklearn − my IRLS| = 1.67e-05. C must be huge because sklearn's default C=1 places an L2 penalty on the coefficients — the comparison is against the *unpenalised* MLE that IRLS computes, so the penalty must be switched off (C→∞) for the two to be estimating the same quantity at all. Comparison only; no reported coefficient comes from sklearn.

