# Week 9 — The model you wrote yourself (CDB601220)

Student: Muhammad Junaid (109), BSAI 7B. All solvers/metrics are mine (`mylib.py`, numpy only, no sklearn import); sklearn appears only as oracle in B6/D5/E2, as comparison, never as a reported coefficient.

Run in order (each script self-checks against the brief's published checkpoints and exits non-zero on failure):

1. `python3 test_mylib.py` — mylib vs every hand checkpoint (ols_six, ols_five, logit_four, metrics, AUC identity).
2. `python3 partA_design.py` — design audit of three matrices → `partA_audit.txt`; hand-written `partA_rules.md` (dummy trap + what may enter X).
3. `python3 partB_linear.py` — five OLS routes, GD raw/standardised, path plot, oracle → `partB_solvers.csv`, `partB_byhand.md`, `partB_convergence.png`, `partB_path.png`.
4. `python3 partC_evaluate.py` — seed-9 split (979/421); memo R² refuted, noise columns, sign flip bands → `partC_metrics.csv`, `partC_note.md`, `partC_signflip.png`, `partC_residuals.png`.
5. `python3 partD_logistic.py` — logit_four by hand, GD vs IRLS (1680/720), odds ratios → `partD_byhand.md`, `partD_coefficients.csv`, `partD_convergence.png`.
6. `python3 partE_honest.py` — test metrics at 0.50 vs baseline, ROC/PR/calibration, cost-chosen threshold t≈0.042, meds leak priced → `partE_note.md` + 5 PNGs.
7. `python3 partF_bootstrap.py` — bonus F5: 2,000 resamples, β(visits) CIs [+1,618,+1,804] vs [−679,−461] → `partF_note.md`, `partF_bootstrap.png`, `partF_bootstraps.npy`.

Toolkits `vizlib/edalib/reglib/selfcheck.py` and `data/` copied from the reference repo (data unmodified). Declared deviations, each stated where it bites: reference `edalib.py` line-790 syntax error fixed locally (one line); Matrix-2 cond and B3 max|β| are BLAS-dependent (own values reported, invariants match); GD/IRLS iteration counts quoted with my declared stopping rules; C2 noise sequence on my declared seed-123 draw (brief's draw irreproducible — R²-monotone phenomenon is seed-independent); B6 uses fit_intercept=True-on-non-intercept-columns because the brief's literal call hits sklearn's gelsd truncation trap (R² 0.7956 — documented in `partB_byhand.md`); `mylib.irls_logistic` floors W at 1e-10 (declared; never binds on non-separable fits). See `selfmark.md`.
