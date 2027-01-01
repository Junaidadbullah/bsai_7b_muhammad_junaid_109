# Week 9 — Task E note: the honest number

## E1 · The metrics, and the model that beats yours

Test prevalence 0.076389 (55 of 720). At t = 0.50: TP 1, FN 54, FP 5, TN 660 — accuracy 0.918056, precision 0.166667, recall 0.018182, F1 0.032787, specificity 0.992481.

**What the memo's '91.8% accurate' actually described:** this model's accuracy at the default 0.50 threshold (0.9181 ≈ 91.8%) — a real number about a useless operating point that flags one of the 55 diagnosed patients. **What a do-nothing model scores:** predicting 'clear' for everybody scores 0.9236 — *higher* — because at 7.6% prevalence accuracy mostly rewards silence. The fitted, converged model scores 0.0056 *below* the baseline it must beat. Accuracy without the prevalence next to it is how 91.8% passed review.

Orientation: `partE_confusion.png` uses reglib.confusion_plot's layout (actual-positive top row, predicted-positive left column) — the *opposite* corner arrangement to sklearn.metrics.confusion_matrix (which puts TN top-left). Counts are mine (mylib.confusion); reglib only draws.

## E2 · ROC and AUC, three ways

Hand check on the brief's published 10-patient table: **16 of 25** concordant pairs, AUC = **0.64**. On all 720 test rows the sweep has 721 thresholds (720 distinct probabilities + the (0,0) anchor) and all three routes agree: trapezoid 0.73834586, pair-counting 0.73834586, sklearn 0.73834586.

Why trapezoid = pair-counting exactly: each concordant (positive above negative) pair contributes a 1/(P·N) rectangle under the ROC staircase, each discordant pair contributes nothing, each tie half — the trapezoid sum over the empirical ROC *is* the Mann-Whitney U statistic divided by P·N, computed two ways. Not a coincidence, an identity (with ties handled by the diagonal segments).

## E2 (continued) · PR and calibration

PR baseline = prevalence 0.0764 (a model that says 'diagnosed' at random has precision 0.0764 at every recall — the line the curve must beat, not 0.5). Average precision (step integral over the sweep) = 0.1818.

What calibration says that ROC cannot: ROC/AUC is purely ordinal — it would be unchanged by any monotone squashing of the probabilities — while the calibration curve checks whether 'p = 0.3' actually means 30% (table in script output). A ministry booking confirmatory tests *by probability* needs the second fact, not the first.

## E3 · A threshold chosen from costs

| t | TP | FN | FP | TN | precision | recall | F1 | accuracy | cost (PKR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 50 | 5 | 392 | 273 | 0.1131 | 0.9091 | 0.2012 | 0.4486 | 2,468,000 |
| 0.10 | 37 | 18 | 195 | 470 | 0.1595 | 0.6727 | 0.2578 | 0.7042 | 4,020,000 |
| 0.15 | 22 | 33 | 115 | 550 | 0.1606 | 0.4000 | 0.2292 | 0.7944 | 6,400,000 |
| 0.20 | 14 | 41 | 65 | 600 | 0.1772 | 0.2545 | 0.2090 | 0.8528 | 7,640,000 |
| 0.30 | 8 | 47 | 22 | 643 | 0.2667 | 0.1455 | 0.1882 | 0.9042 | 8,548,000 |
| 0.50 | 1 | 54 | 5 | 660 | 0.1667 | 0.0182 | 0.0328 | 0.9181 | 9,740,000 |
| 0.70 | 0 | 55 | 0 | 665 | 0.0000 | 0.0000 | 0.0000 | 0.9236 | 9,900,000 |
| 0.90 | 0 | 55 | 0 | 665 | 0.0000 | 0.0000 | 0.0000 | 0.9236 | 9,900,000 |

Best F1 is at t = 0.10 (F1 = 0.257840), but F1 is not the Ministry's loss function. At FP = PKR 4,000 and FN = PKR 180,000, total cost over the 720 test rows is minimised at **t = 0.0418** (cost PKR 2,112,000: TP 53, FN 2, FP 438) — defended as follows: a missed diagnosis costs 45× a confirmatory test, so the cost-optimal rule flags aggressively and buys false alarms cheaply; and note that at t = 0.70 the model predicts 'clear' for all 720 and scores its *best accuracy of the sweep* (0.9236) while missing every case — accuracy and usefulness part company completely at this prevalence. The chosen t is marked on `partE_threshold.png`; it is a cost decision about the Ministry's 4000:180000 asymmetry, stated so it can be argued with.

## E3 (continued) · The price of the leaked column

Adding `meds_dispensed` (dictionary `kind = after`) and refitting: accuracy@0.5 0.966667, F1 0.796610, AUC 0.968530, β(meds) = +6.42007, odds ratio **614.05**. An odds ratio of 614 is not a risk factor; it is the same event written twice — the column is dispensed *because* the diagnosis was made, so the model has learned to read the treatment decision as a predictor of the diagnosis that caused it.

How I would have found it without the dictionary: by the Task A mechanical tests — a column more predictable from the target than the target is from everything else, an odds ratio in the hundreds, and the workflow question ('when is this recorded, relative to the diagnosis?') that no statistic can answer for you. What deployment would have cost: a screening model that requires, as input, a column that exists only after screening has already produced the answer — at prediction time the column is empty, the model is unusable exactly where it was sold to help, and every 'success' in validation was the leak applauding itself.

