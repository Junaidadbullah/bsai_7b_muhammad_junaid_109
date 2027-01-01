# Week 7 — self-mark (honest, against the rubric in TASKS.md)

Student: Muhammad Junaid (109, BSAI 7B). Bonus reported separately, never
added to the 20. Every claim below points at a file in this folder.

## Rubric (20 + 5 bonus, reported separately)

| Criterion | Max | Claimed | Evidence |
|---|---:|---:|---|
| Setup & hygiene | 2 | 2 | Folder matches the hand-in list (`partA_process.py`, `partA_audit.txt`, `partA_decisions.md`, `clean/`, `partB_charts.py` + 4 PNGs, `partC_interactive.py` + `partC_default.png`, `partC_contract.md`, `partD_screen.py` + `partD_screen.png`, `partE_note.md`) plus the copied toolkits/`selfcheck.py` this course instructs us to copy unchanged, and this self-mark. Every script runs from a clean checkout with relative paths — proven by the clean re-run below. `requirements.txt` exact versions; README gives run order + outputs. Cleaned data written only by scripts; `diff -r data` vs reference is byte-identical. |
| Task A — make the four files trustworthy | 4 | 4 | One script, raw → printed audit (dtypes, key uniqueness, duplicates, calendar gaps, impossible values, join misses 22/24 → 24/24, denominator ranges) → `clean/` + `partA_decisions.md`. Audit ends **77/77 PASS** against every published anchor. All **14 defect kinds** (register 5, routes 3, daily 5, fare 1) with how detected / rule / rows affected: codes repaired (d13, 'D 20'), D00 excluded (60,747,000 trap avoided), boardings ×1,000 on 3 districts (873,564,130), concessions ×100 on 4, `road_km` −1 → missing (2), 6 mode labels → 4, `punctuality_pct` 999 → missing (3), `cost_recovery_pct` 0 → missing (2), overlap 2,704,739,571 = 3.096× reported via `overlap_factor`, 385 slash dates parsed day-first (230 would fail month-first, 155 silently move), 30 re-submissions dropped (Bus May 2026 exactly 2.00×), 7 impossible `trips_on_time` set missing at variable level, 63 unfiled slots counted not zero-filled, Sep 2026 partial declared, 72 'All tickets' summaries excluded after exact reconciliation (`drilldown_check`). Boardings/journeys ratio 1.305 stated, never mixed. |
| Task B — static spine, four questions | 4 | 4 | Trend (B1 monthly punctuality, ratio of summed counts, complete months), composition (B2 journey shares Apr 2025 vs Aug 2026: total +12.1%, revenue +26.9% quoted beside it because the chart draws *journeys* — caption names the revenue share 58.8% Metro as the different picture), comparison/map (B3 boardings per 1,000 residents, denominator in legend words, Jenks breaks printed, equal-area, top-3 labelled), relationship (B4 punctuality vs crowding, overall r = +0.41 honestly captioned as mode difference with within-Bus r = +0.10). Finding titles, zero baselines on bars, no second axis, `ax` methods only, selective labels, each chart a "Decision supported:" caption, every parameter declared on the figure, 300 dpi + source notes, `cvd_report()` printed (worst simulated ΔE 7.55 ≥ 6 with redundant markers/labels). |
| Task C — interactive + contract | 4 | 4 | `partC_interactive.py` rebuilds B1 in Plotly (hover values, legend isolation, month-range zoom) from a clean checkout; `partC_interactive.html` self-contained, no absolute paths (grepped). `partC_default.png` freezes the default state. `partC_contract.md` covers: default state in one sentence; each control — what it changes, what it does not, and the way back (legend double-click / plot double-click / reload); the wrong conclusions guarded against — zooming onto Metro's Feb 2026 14-day gap (annotated on the chart) and landing in partial Sep 2026 (not in the series at all, by construction). No mode filter that could invite a double-counted sum exists, and the contract says why. |
| Task D — the one screen | 4 | 4 | `partD_screen.png` (300 dpi) via `dashlib.dashboard_grid`: screen headline states the finding; standfirst names period, rate formula, both units and the map denominator. Panels in reading order (tiles → 1 reversal → 2 map → 3 fare), defended in `partE_note.md`. Channel plan checked in-script with `channel_conflicts()` (no conflicts: hue = mode only, lightness = map rate only, position reported) and `cvd_report()` on the palette actually used (printed by `partD_screen.py` and carried in `partA_audit.txt`). **The reversal is on the screen**: headline tile's +1.73 sits beside panel 1 (network +1.73 vs Metro −1.31, BRT −0.85, Bus −1.10, Ferry −1.19; within −1.10, mix +2.82), tile 2 says "4 of 4 fell", tile 3 names the mix shift (Metro 10.9% → 21.8% of departures). KPI tiles use arrow + sign with `good="neutral"` — colour never blesses the +1.73. |
| Task E — the note | 2 | 2 | `partE_note.md`: message in one sentence, the three readers, reading order in one sentence, and every parameter with its reason (complete-quarter window, ratio-of-sums aggregation, boardings vs journeys separation, per-1,000-residents denominator, Jenks breaks, equal-area projection, channel plan, no-suppression argued from D14's 468,000 residents). Counterfactual with all anchors recomputed: r(count, pop) +0.945 vs r(rate, pop) +0.249; count top 3 D17/D09/D13 vs rate top 3 D12/D21/D09; only D09 on both, and why; 5 most populous districts = 12.6% of land, 59.9% of people (verified from GeoJSON areas in equal-area km²). Ethics clause: count map launders population into priority; headline without panel 1 misleads. |
| **Assessed total** | **20** | **20** | |
| Task F1 bonus (real data) | 5 (separate) | 5 | `partF_process.py` + `partF_screen.py` on the real Gapminder panel (citation + download date 2027-01-01 in `partF_note.md`; committed copy md5-identical to source). Same pipeline: audit → clean (flags, no drops) → decisions → one screen at 300 dpi. Named defect evidenced: Kuwait GDP per capita 1952 = 108,382, 7.4× Switzerland and 2.3× Kuwait's own 2007 — flagged, retained, log scale, labelled. Bonus claimed only because A–E pass. |

## Clean re-run proof

After deleting `clean/`, `partF_clean/` and every generated output, all
scripts were re-run in README order: `selfcheck.py` PASS, Task A audit
**77/77 PASS** with identical totals, B1–B4, the interactive HTML + default
PNG, the screen and the F1 screen all regenerated; `diff -r data` against
the reference still byte-identical; no `/home/user` or `/tmp/` absolute
paths in any script, markdown or HTML.

## Automatic deductions — avoided

No hand-edited CSV; no row dropped without rule + count; slash dates parsed
day-first explicitly, sorted on parsed dates, never plotted as text or
against row number; unfiled days stay unfiled (63 slots, named per mode) —
never zero-filled, never averaged across; punctuality is a ratio of summed
counts everywhere (never a mean of percentages — the mean-of-rates trap is
named on B1/D); operator codes (`-1`, `999`, `0`) read as missing, never as
numbers; the partial final period (Sep 2026) drawn nowhere at full weight —
excluded and declared; fare parts mutually exclusive before any share
(summaries reconciled, then excluded — the 200.0% trap); shares quoted with
the direction of their totals (journeys +12.1% beside every journey share;
solar-style share traps absent); the map is a rate with the denominator in
words, breaks printed, equal-area, sequential palette; no size channel
anywhere; no truncated bar axis (B1's 70–100 axis is a line chart of rates,
declared), no second y-axis, no rainbow map, only `ax` methods; 300 dpi +
source notes on every figure; the GeoJSON join counted (22 as filed, 24
after repair, 0 unmatched unexplained); every parameter that changed a
picture declared on the figure or in `partE_note.md`; boardings and journeys
never added and never on one axis (1.305 relationship computed and stated);
no filter invites an unsupported sum (Task C needs no district/mode
summation control, and says why, with the 3.096× number); the interactive
control has a way back (double-click/reload, documented); one channel never
carries two variables (channel plan audited); no headline number stands
without the panel beside it saying whether it is real (panel 1 is that
panel).
