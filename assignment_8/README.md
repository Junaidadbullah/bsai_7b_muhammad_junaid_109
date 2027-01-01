# Week 8 — EDA discipline on the screening panel (CDB601220)

Student: Muhammad Junaid (109), BSAI 7B. Synthetic CDB601220 Week 8 data.

| file | what it is |
|---|---|
| `partA_process.py` | Task A pipeline: dedup, sentinel/blank repair, canonical registers, dates, derived-column flags → `clean/` (64 checkpoints) |
| `partA_audit.txt`, `partA_decisions.md` | defect census + one decision row per fix |
| `clean/screening_panel_clean.csv` | 9,000 patients × 48 (un-imputed; blanks retained) |
| `clean/lab_batches_clean.csv` (37), `clean/district_health_clean.csv` (24) | repaired registers (D00 row excluded; B008 duplicate removed) |
| `partB_stats.py` | Task B: skew/centre table, sentinel distortion, HbA1c missingness mechanism, imputation experiment (29 checkpoints) → `partB_stats.csv`, `partB_imputation.md` |
| `partC_figures.py` | Task C: 4 figures, ≥300 dpi, toolkit only (27 checkpoints) |
| `partC_1.png` | C1 CRP hist+box (IQR fence 520 vs z 161) over prevalence-by-age-band with calibration values |
| `partC_2.png` | C2 activity↔cholesterol pooled +0.25 vs within −0.74 (Simpson reversal) |
| `partC_3.png` | C3 24-core correlation heatmap, |r|≥0.80 cells labelled |
| `partC_4.png` | C4 choropleth: diagnosed per 100 screened, pooled 25.93%, top-3 labelled (D04/D07/D01) |
| `partD_pca_byhand.md` | D1 five-patient derivation by hand (S=[[1,.9],[.9,1]], λ=1.9/0.1, 95/5) |
| `partD_pca.py` | D1 reproduction + D2 scale sensitivity + D3 PCA(24 core) (58 checkpoints) |
| `partD_scree.png`, `partD_scores.png`, `partD_loadings.md` | scree (chosen k=4, elbow rule; k=19 = 95%), PC1-PC2 scores, named loadings PC1-PC4 |
| `partE_reduce.py` | Task E: reducers, baselines, t-SNE fidelity, leak demo (17 checkpoints) |
| `partE_note.md` | E1 table + readings, E2 four warnings, E3 leak demo with declared method |
| `edalib.py`, `vizlib.py`, `geolib.py`, `dashlib.py`, `selfcheck.py` | Week 8 toolkits (copied from the reference repo) |
| `data/` | brief-supplied inputs (`screening_panel.csv`, `lab_batches.csv`, `district_health.csv`, `regions.geojson`, `pca_five.csv`, dictionary) |

## Findings in one breath

9,300 rows carry 9,000 patients (240 byte-identical surplus, 300
repeated-key surplus, 60 conflicting keys — latest visit wins, stated).
Clean prevalence 25.90% (filed bands). HbA1c blanks track glucose
(46.2% / 12.7% / 3.1% across glucose bands) — not MCAR, so mean-fill is
for pipelines only and the headline mean uses the declared
regression estimate, flagged as r-inflating. CRP is a tail with a spike
(bin 1 hides it; box hides everything but quartiles — both drawn).
Activity vs cholesterol reverses pooled (+0.25) vs within-group (−0.74).
PCA unscaled is 99.997% income; standardised 31-col PC1 is 17.1%; on 24
core columns PC1-4 (52.6%) are four named clinical axes, chosen by elbow
over the 95% rule's k=19. Reduction to k=10/LDA-1 costs no accuracy;
`meds_dispensed` (an `after` column) buys 0.968 alone — leakage, sized,
never used. At n=200 with a permuted target, leaked selection invents
+0.13 accuracy over honest selection.

## Declared deviations from the brief (each stated where it bites)

1. **Reference `edalib.py` ships a syntax error at line 790** (unterminated
   string). Fixed in the local copy only — one-line single-quote fix —
   otherwise the toolkit cannot be imported at all. Reference untouched.
2. **`age_band` kept as filed**, disagreement with `age_years` (159 rows)
   flagged, not overwritten — programme prevalence is reported by the
   filed band (Task C states this); overwriting would silently drop
   57 coded-age patients from band denominators. (Task A decision row.)
3. **Task B glucose bands are right-closed** (`≤100`, `(100,126]`, `>126`):
   the brief's published counts (46.2% / 12.7% / 3.1%) require it —
   20 rows sit at exactly 100.0. Stated in `partB_imputation.md`.
4. **Task D cum-PC5 printed as 57.57** (exact sum); the brief's 57.7 is
   the sum of rounded components. Checkpoints use the exact value.
5. **Task E headline numbers are this run's** (0.8715 acc / 0.9295 AUC,
   stratified seed-42, impute+scale inside the split, LR C=1.0), ~0.001/
   +0.004 above the brief's reference-pipeline anchors — declared in the
   script and note. Baselines (0.7410) and leak-demo anchors
   (0.9686/0.9937) match.
6. **Bonus Task F not attempted** (A–E complete; F is bonus-only).
7. Checkpoints: A 64/64, B 29/29, C 27/27, D 58/58, E 17/17 — all four
   figure PNGs inspected; C3 heatmap shows full column names (no
   invented abbreviations).

Run order: `partA_process.py` → `partB_stats.py` → `partC_figures.py` →
`partD_pca.py` → `partE_reduce.py`. See `requirements.txt`.
