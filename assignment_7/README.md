# Week 7 — The dashboard: one screen, six weeks

**Student:** Muhammad Junaid · **Roll:** 109 · **Program:** BSAI 7B · **Course:** CDB601220 (Data Visualization)

Task A makes the four files trustworthy; Task B is the static spine
(four charts, four questions); Task C makes B1 interactive and writes the
contract; Task D is the one screen for the Secretary, the finance
director and a journalist; Task E is the note; Task F1 (bonus, separate)
reruns the pipeline on real Gapminder data.

## Run order (from this folder)

```bash
pip install -r requirements.txt
python3 selfcheck.py           # toolkits + data load; writes _selfcheck.png (delete after)
python3 partA_process.py       # raw data/ -> audit (incl. channel plan + cvd_report) -> clean/ + decisions
python3 partB_charts.py        # partB_1.png trend · partB_2.png composition · partB_3.png map · partB_4.png relationship
python3 partC_interactive.py   # partC_interactive.html + partC_default.png (Task B1, interactive)
python3 partD_screen.py        # partD_screen.png (the one screen, 300 dpi)
python3 partF_process.py       # BONUS F1: audits the real Gapminder file -> partF_clean/ + decisions
python3 partF_screen.py        # BONUS F1: partF_screen.png
```

## What each script writes

| Script | Writes |
|---|---|
| `partA_process.py` | `partA_audit.txt`, `partA_decisions.md`, `clean/district_transit_clean.csv`, `clean/routes_clean.csv`, `clean/ridership_daily_clean.csv`, `clean/fare_revenue_clean.csv` |
| `partB_charts.py` | `partB_1.png`, `partB_2.png`, `partB_3.png`, `partB_4.png` (300 dpi, source-noted) |
| `partC_interactive.py` | `partC_interactive.html` (self-contained), `partC_default.png` |
| `partD_screen.py` | `partD_screen.png` |
| `partF_process.py` | `partF_audit.txt`, `partF_decisions.md`, `partF_clean/gapminder_clean.csv` |
| `partF_screen.py` | `partF_screen.png` |

Everything reads committed files through paths relative to each script.
No seed is needed (nothing is random). `vizlib.py`, `tslib.py`,
`geolib.py`, `dashlib.py`, `selfcheck.py` and `data/` are copied unchanged
from the reference repo (`data/` verified byte-identical with `diff -r`;
the TASKS.md ZIP hand-in excludes re-committing `data/`, but it is kept
here so every script runs from a clean checkout).
`partF_gapminder.csv` is the real Gapminder file (source and date in
`partF_note.md`), md5-identical to the reference copy.

## The answers in one line each

- **Task A:** 14 defect kinds fixed in code; audit ends **77/77 PASS**.
- **Task B:** every mode's punctuality flat-to-down over complete months;
  Metro 27.8% → 49.4% of journeys; D12/D21/D09 top boardings per 1,000
  residents; crowded routes are the on-time modes (overall r = +0.41 is
  mode difference, within Bus r = +0.10).
- **Task C:** B1 interactive — hover, legend isolation, month zoom over
  complete months only; contract in `partC_contract.md`.
- **Task D:** network +1.73 pts is a mix artefact (within −1.10, mix
  +2.82); the screen puts the reversal beside the headline tile.
- **Task E:** raw-count map top 3 D17/D09/D13 vs rate top 3 D12/D21/D09 —
  see `partE_note.md`.
- **Task F (bonus):** real Gapminder data; named defect = Kuwait 1952 GDP
  per capita 108,382 (7.4× Switzerland) — flagged, retained, logged.
