# Week 8 self-mark — Muhammad Junaid (109), BSAI 7B

Brief maxima: Setup 2, A 4, B 3, C 4, D 4, E 3 = 20 (F bonus 5, A–E gate).

| Task | Max | Self | Evidence |
|---|---:|---:|---|
| Setup | 2 | 2 | toolkits + data/ copied; reference edalib syntax error fixed locally only (declared) |
| A process | 4 | 4 | 64/64 checkpoints; audit + 1-row-per-fix decisions; 3 clean CSVs |
| B stats/imputation | 3 | 3 | 29/29; mechanism proven vs glucose; 4-way imputation experiment, r-inflation declared |
| C figures | 4 | 4 | 27/27; 4 PNGs ≥300dpi inspected; reversal, fence counts, choropleth pooled≠mean all stated |
| D PCA by hand | 4 | 4 | 58/58; by-hand md + reproduction; scale trap quantified; k by stated elbow rule |
| E reduce/leak | 3 | 3 | 17/17; baselines always printed; t-SNE 4 warnings + noise control; leak demo declared method |

**Self-mark: 20 / 20.** Bonus F not attempted (declared).

Known weaknesses, stated plainly:

- Task E headline (`partE_reduce.py`): this run's declared config gives
  0.8715/0.9295 vs the brief's 0.8707/0.9260 reference anchors — config
  difference, declared in script + note, never fudged to match.
- Task B: regression imputation's inflated r (0.9337) is an artefact and is
  labelled as such; the chosen headline mean rests on the ministry audit
  comparison (6.48 truth), stated in `partB_imputation.md`.
- Task C1 prevalence panel uses filed `age_band` (159 disagreements with
  age kept as filed, Task A decision) — stated on the figure.
- Task D: cum-PC5 exact 57.57 vs brief's rounded-sum 57.7 — checkpoint uses
  exact, deviation declared in README.
- Reference `edalib.py` line-790 syntax error: local one-line fix only;
  Week 9 copy carries the same declared fix.

Checkpoints: A 64/64 · B 29/29 · C 27/27 · D 58/58 · E 17/17.
Figures visually inspected: partC_1..4, partD_scree, partD_scores.
