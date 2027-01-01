# Week 9 — Task C note: the metrics, the memo's R², the sign flip

## C1 · Metrics (mylib, verified on ols_five before use anywhere)

The thing about R² that C2 exploits: **R² cannot fall when a column is added** — the larger model can always set the new coefficient to zero and match the smaller fit, so least squares guarantees R²_new ≥ R²_old on the same rows, signal or no signal. **Adjusted R² exists** to charge for the extra column: the (n−1)/(n−p) factor grows with p, so adjR² can fall when a useless column enters — it is the honest version of the same number.

## C2 · The memo's R², reproduced — and worthless

| model | train R² | test R² | adj R² | test RMSE |
|---|---:|---:|---:|---:|
| memo's (honest nine + `cost_outpatient_pkr`) | 0.930530 | 0.938909 | 0.929594 | 1,547.41 |
| honest nine | 0.827416 | 0.835934 | 0.825272 | 2,535.87 |

sd(`annual_cost_pkr`) = 6,100.60 PKR, so the honest test RMSE (2,536) is 42% of the target's own spread; test MAE 2,018.15.

`cost_outpatient_pkr` is one of the three components that sum **exactly** to the target (Task A3): including it does not explain cost, it copies part of the answer into the predictors — the model cannot answer the Ministry's question ('what drives the bill?') because one of its inputs is only known once the bill exists. That is also why the memo's *test* R² (0.938909) exceeds its train R² (0.930530): this is not overfitting reversing itself, it is leakage that generalises perfectly because the identity holds on every row ever drawn.

## C2 (continued) · R² cannot fall — the noise demonstration

Declared draw: `default_rng(123).standard_normal((1400, 5))`, columns added cumulatively to the honest matrix, fit on all 1,400 rows (the basis of the brief's table, whose base row R² = 0.830681 is the full-data honest fit). The brief's published sequence came from its own seeded draw, which I could not reproduce with any seed/method combination tried (default_rng/RandomState, several seeds, both orientations) — so this table reports my declared draw's own numbers. The phenomenon is seed-independent:

| noise cols | R² (this run) | adj R² (this run) | brief's R² | brief's adj R² |
|---:|---:|---:|---:|---:|
| 0 | 0.830681 | 0.829217 | 0.830681 | 0.829217 |
| 1 | 0.830877 | 0.829290 | 0.830946 | 0.829361 |
| 2 | 0.831579 | 0.829877 | 0.831137 | 0.829430 |
| 3 | 0.831579 | 0.829754 | 0.831273 | 0.829444 |
| 4 | 0.831593 | 0.829645 | 0.831552 | 0.829603 |
| 5 | 0.831676 | 0.829606 | 0.831618 | 0.829546 |

R² rose (essentially) every time pure noise was added — it cannot do otherwise — while adjusted R² eventually falls. So 'our R² went up when we added the new feature' is **never** evidence the feature belongs: noise passes that test by construction. Only a metric that can fall (adjR², or better a held-out score) is allowed to testify.

## C3 · The sign flip — the memo's first claim, refuted

`cost ~ visits`: β(visits) = **+1711.87**, R² = 0.484902. `cost ~ visits + severity`: β(visits) = **-572.65**, β(severity) = **+2837.24**, R² = 0.803884. r(visits, severity) = **+0.854553**: sick patients visit more *and* cost more, so the simple slope mostly measures severity travelling through visits.

Holding severity fixed, equal-width 1-point bands (all 9 negative):

| band | 1-2 | 2-3 | 3-4 | 4-5 | 5-6 | 6-7 | 7-8 | 8-9 | 9-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n | 96 | 203 | 251 | 225 | 180 | 150 | 102 | 76 | 102 |
| β(visits) | -406 | -420 | -443 | -745 | -351 | -546 | -256 | -207 | -190 |

Equal-count deciles: **10 of 10 negative** (β range -806 to -14).

What the Ministry should be told: within any severity level, an extra visit is associated with *lower* modelled cost (β ≈ −573 PKR, not +1,712) — visits are a marker of sickness, and cutting them would cut care for the sickest while saving nothing the model can see. What it would have cost to act on the memo: clinics rationed by a sign error — the +1,712 was severity's bill arriving through the visits column, and every deferred visit would have been deferred from the patients whose severity, not whose wastefulness, drives their cost. This is Week 7's aggregate reversal and Week 8's pooled-vs-within correlation for the third time, now as a regression coefficient (figure caption says so too).

## C4 · Coefficient table (honest model, 979 training rows)

*(Fitted on the 979 training rows; the intercept differs from B2's, which was fit on all 1,400 — this table reports the training fit, as briefed. se = √(diag(σ²(X′X)⁻¹)), σ² = SSE/(n−p), computed by `mylib.ols_se`. No p-values: this data came from a generator we have not seen, and a p-value would be a claim about how it arose.)*

```
                      coefficient   std_error          t
intercept             8196.658836  612.495727  13.382393
age_years               29.573998    5.484608   5.392180
bmi                     99.121116   17.498599   5.664517
severity_index        2756.164678   88.245661  31.232864
chronic_conditions      46.611607   84.061608   0.554493
visits_year           -564.371082   62.245535  -9.066852
days_inpatient         135.613052   94.028618   1.442253
distance_km             29.716159    9.276096   3.203520
insured              -1323.363438  168.683350  -7.845252
income_household_pkr     0.000491    0.000342   1.435893
region=North          -167.472316  220.204571  -0.760531
region=South            54.756941  227.532556   0.240655
region=West           -165.466960  245.896931  -0.672912
```

**Three columns I would drop first:** `chronic_conditions` (|t| = 0.55), `region=South` (|t| ≈ 0.24) and `region=West` (|t| ≈ 0.67) — their coefficients are smaller than their own standard errors, so on these 979 rows the data cannot separate them from zero (dropping the smallest-|t| region dummy is also the standard reference-category hygiene; `region=North` at |t| = 0.76 goes next if one must go).

`|t| < 1` for `chronic_conditions` means the *estimate* (46.6 PKR) is less than one standard error (84.1) from zero **in this model, on this split** — it does not mean chronic conditions don't matter. Severity and visits already carry the sickness signal (r ≈ 0.85 world), so chronic count's partial effect is what remains after its correlated cousins have taken their share, and what remains is small relative to its noise. Clinically important ≠ marginally identified in a given regression; dropping it is a statement about this design matrix, not about medicine.

Residual panel: see `partC_residuals.png` (residuals vs fitted, scale-location, QQ via reglib's own normal quantile, residuals vs leverage with Cook's distance). Leverage/Cook top rows are listed in the script output; reglib draws, mylib computed the fit.
