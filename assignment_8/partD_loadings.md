# Week 8 — Task D3 loadings (PC1-PC4, 24 core columns, standardised)

Dropped before fitting: derived twins `glucose_mmol`, `ldl_calc_mgdl`, `egfr` (Task A: exact linear combinations / unit conversions of kept parents) and the four nuisance columns `plate_well_noise`, `machine_drift_units`, `assay_counts_raw` (measurements of the analyser) and `income_household_pkr` (self-reported income; Task B quotes it descriptively, it is not a clinical measurement). 31 -> 24 columns, median-filled, 9,000 rows. Signs aligned so each component's largest loading is positive; a component and its negative are the same axis.

| Component | % variance | Five largest loadings | Five-word name |
|---|---:|---|---|
| PC1 | 17.9 | glucose_mgdl +0.41, bmi +0.38, trig_mgdl +0.36, hdl_mgdl -0.35, hba1c_pct +0.35 | Adiposity glycaemia lipids protective HDL |
| PC2 | 14.0 | vitd_ngml +0.43, hb_gdl +0.43, platelets_k +0.42, ferritin_ngml +0.42, albumin_gdl +0.37 | Iron vitamin-D nutrition protein status |
| PC3 | 12.2 | creatinine_mgdl +0.47, ast_u +0.46, alt_u +0.38, wbc_k +0.27, potassium_mmol +0.27 | Kidney liver enzyme mineral panel |
| PC4 | 8.6 | dbp_mmhg +0.59, sbp_mmhg +0.56, pulse_bpm +0.40, age_years +0.24, trig_mgdl -0.15 | Blood pressure vascular ageing load |

Reading notes (one per component):
- **PC1** — Note the sign on hdl_mgdl: it loads against the metabolic block, so PC1 is not 'more of everything' — adiposity/glycaemia/triglycerides rise together while HDL falls.
- **PC2** — Ferritin + vitamin D + haemoglobin + platelets + albumin: a nutritional/iron axis PCA found without being told the columns were related.
- **PC3** — Creatinine with AST/ALT: renal and hepatic markers moving together.
- **PC4** — DBP/SBP/pulse with age: the haemodynamic axis, triglycerides opposing.

Four components, four clinically coherent groups, and PCA was never told any of those columns were related — that is the point of the exercise. Chosen k = 4 by the elbow rule (scree figure); the 95% rule gives k = 19 of 24, which keeps 95% of the variance by discarding five-sixths of the reduction. Task E measures what each choice buys a model.
