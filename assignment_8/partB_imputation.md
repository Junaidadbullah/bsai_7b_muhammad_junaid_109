# Week 8 — Task B: the hole you filled, priced

## The mechanism (measured first, filled second)

`hba1c_pct` is blank on 2,555 of
the 9,000 cleaned rows, and the blanks are **not at random**:
`missingness_report` returns verdict **not MCAR**, strongest dependence on
`glucose_mgdl` (standardised difference d = -0.884). By glucose band
(raw file): under 100 mg/dL 46.2% blank, 100-125 12.7%,
126+ 3.1%. Mean glucose is 110.1 mg/dL where HbA1c was
ordered and 90.3 where it was not. The clinic ordered the test when
fasting glucose gave it a reason to — so the untested are disproportionately
the healthy, and any statistic over the tested rows is biased upward. Other
columns' blanks (activity_score, bmi, albumin_gdl, insurance) are reported in
the script output; insurance's 338 'N/A' cells are a form code for missing,
not a fourth insurance type, and stay missing.

## The price of four ways to fill hba1c_pct

| Strategy | n | mean | sd | r with glucose_mgdl |
|---|---:|---:|---:|---:|
| complete-case | 6,445 | 6.650 | 0.796 | +0.9085 |
| mean | 9,000 | 6.650 | 0.674 | +0.7576 |
| median | 9,000 | 6.653 | 0.674 | +0.7552 |
| regression | 9,000 | 6.485 | 0.786 | +0.9337 |
| **Ministry audit (re-test, following year)** | — | **6.48** | **0.81** | — |

Three findings, priced:

1. **The memo's 6.65% is the tested patients' mean, biased up by 0.17 points.**
   Complete-case reproduces it exactly (mean 6.650) — which is
   the diagnosis: the analyst averaged the rows that had a reason to be tested.
2. **Mean/median filling does not fix the bias and destroys the spread.**
   Filling 2,555 blanks with the biased mean returns the same mean
   (6.650), shrinks sd 0.796 -> 0.674
   (28% of the column becomes one repeated number) and cuts
   r(glucose) 0.9085 -> 0.7576. Median filling is the same
   story one line down. A fill that cannot move the mean cannot correct a
   biased mean.
3. **Regression on glucose_mgdl — the column the blanks depend on — lands on
   the audit:** mean 6.485 vs audited 6.48, sd 0.786 vs
   0.81. **Chosen** for estimating the drive's HbA1c distribution, with two
   stated costs: it invents values from a model (assumption: the
   glucose-HbA1c relation in the tested rows transfers to the untested), and
   its r = +0.9337 is inflated artefact — filled points lie on the fit
   by construction, so that correlation must never be quoted as evidence.

Scope note, declared: Tasks D and E use median filling inside their specified
pipelines (the brief's reference configurations), because a pipeline that must
run on future rows cannot regress-impute with a fit-line artefact either, and
their questions (components, honest scores) are not the drive-mean question.
For the Ministry's headline number, regression imputation on glucose is the
choice, and 6.65% should be retired in favour of ≈6.48-6.49%.
