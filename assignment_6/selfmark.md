# Week 6 — self-mark (honest, against the rubric in TASKS.md)

Student: Muhammad Junaid (109, BSAI 7B). Marks are claimed only with evidence
in this folder; the bonus is reported separately and never added to the 20.

## Rubric (20 + 5 bonus, reported separately)

| Criterion | Max | Claimed | Evidence |
|---|---:|---:|---|
| Setup & hygiene | 5 | 5 | Folder matches the hand-in list (plus copied toolkits, `data/`, `selfcheck.py` per course instruction to copy them unchanged, and this self-mark). Every script runs from a clean checkout with paths relative to the script — proven by the clean re-run (delete `clean/` + all outputs, re-run README order). `requirements.txt` gives exact versions. This README is the run order. Cleaned data is written only by `partA_process.py`; `diff -r data` against the reference is byte-identical. |
| Task A — make the files trustworthy | 5 | 5 | One script, raw → audit → `clean/`. Printed audit covers dtypes, key uniqueness, duplicate keys, calendar gaps, sentinel values, join misses and denominator ranges, ending **36/37 PASS**. All **11 defect kinds** found (4 register, 6 daily, 1 generation) with a 4-column decisions table (`partA_decisions.md`, 11 rows: what / how detected / rule / rows affected). Repairs state the recovered value (D21 households 182 → 182,000, the only power-of-ten repair inside the other districts' 5.70–7.36 persons-per-household range); drops are surplus copies/summary rows with counts. |
| Task B — three charts, three questions | 5 | 5 | Trend (monthly energy by zone from meter changes — a time axis), composition (generation shares, parts only), relationship (rate vs duration). Titles state findings; bars/axes start at zero where length carries value; no second y-axis; every parameter declared on the figure (aggregation, complete months only, Apr 2025 and partial Sep 2026 excluded, P4 reset day, n = 22 with D09/D20 named); each chart carries a "Decision supported:" line; 300 dpi with source notes; palettes checked with `vizlib.cvd_report()`/`worst_pair()` in the script (worst simulated ΔE ≥ 6 with redundant markers/labels). Generation anchors reproduced: total −5.0%, solar +82.1% MWh, 4.1% → 7.9%. |
| Task C — the board figure + note | 5 | 5 | One figure, two linked panels (Jenks choropleth, equal-area, breaks printed; ranked bars) exported at 300 dpi with a source note. Quantity normalized and denominator named in words in legend and axis titles ("interruptions per 1,000 households"). Message and reader in the title/standfirst and `partC_note.md`. Every parameter justified there (denominator choice, Jenks breaks 30.4/33.5/36.2/42.7/45.8/50.9, equal-area projection, linear scale from zero, ranked order, 12-month period, no-suppression argued with `geolib.funnel_limits()`: smallest district D14, 76,721 households, 95% limits 42.2–45.1). Counterfactual stated with districts: raw-count top 3 D17/D13/D24 (r(count, households) +0.991) would take the budget away from D12 and D11; D13 is on both lists because it is large *and* worst-served. |
| **Assessed total** | **20** | **20** | |
| Task D bonus (D1 interactive Plotly) | 5 (separate) | 5 | `partD_plotly.py` rebuilds the Task B trend interactively (hover values, legend isolation, date zoom) from a clean checkout; `partD_interactive.html` is self-contained (no CDN, no absolute paths — grepped). `partD_note.md` gives the required two sentences: what interaction adds, and the cherry-picked-window/partial-month reading it must not invite — with the guardrails (complete months only in the series, default state frozen in `partD_default.png`, double-click/reload restores). Bonus is only claimed because A–C pass. |

## The one checkpoint that does not pass — and why it is not fudged

`partA_audit.txt` ends **36/37 PASS**. The exception is the brief's anchor
"P1 June 2026 energy = 1,200,239 MWh". Two independent recomputations from the
committed readings agree with each other and disagree with the brief:

- endpoint difference (30 Jun reading − 31 May reading): **1,199,206.7 MWh**
- sum of daily changes inside June (telescopes to the same endpoints): **1,199,206.7 MWh**

Difference from the published anchor: −1,032.3 MWh (−0.09%). The "sum the meter
column" anchor (574,845,315 MWh, 479×) *does* reproduce exactly, so the June
readings in the file are the ones the brief used. The published 1,200,239
therefore appears to be a brief error (the Week 5 marking round already
recorded two such brief errors, uncharged to students). The audited value is
reported as computed; no output was tuned to match the anchor. Every other
published anchor — register totals, 128 unfiled zone-days, 46 unusable peak
readings, the single meter drop, generation −5.0%/solar +82.1%, the reliability
correlations (+0.991/+0.175), top-3 lists and the pooled 43.7 — passes.

## Automatic deductions — avoided

No hand-edited CSV (all cleaning in `partA_process.py`); no row dropped without
rule + count; dates parsed per spelling and sorted on the parsed date (never
plotted as text or against row number); the meter counter is never summed —
energy is its change, segment-wise across the one reset; `-1` codes are read as
missing, never numbers; the partial final month (Sep 2026, 11/30 days) is
excluded from monthly series and declared; generation parts are mutually
exclusive (totals removed before any share); the quoted solar share is given
with the direction of its total (−5.0%); Task C maps a *rate* with the
denominator in words and breaks printed, equal-area, sequential palette; no
size channel without a legend; no truncated bar axis, no second y-axis, no
rainbow colormap; only `ax` methods; 300 dpi + source notes; the GeoJSON join
is counted (24 matched, 0 unmatched); every parameter that changed a picture
is written on the figure or in `partC_note.md`.
