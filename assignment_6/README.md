# Week 6 — Class Task: the integration checkpoint

**Student:** Muhammad Junaid · **Roll:** 109 · **Program:** BSAI 7B · **Course:** CDB601220 (Data Visualization)

One lab, three tasks, one dataset never checked. Task A makes the files
trustworthy (processing is the mark), Task B is three charts answering three
different questions, Task C is the one figure the board will see, Task D is bonus.

## Run order (from this folder)

```bash
pip install -r requirements.txt
python3 selfcheck.py          # toolkits + data load; writes _selfcheck.png (delete after)
python3 partA_process.py      # raw data/ -> audit + clean/ + partA_decisions.md
python3 partB_charts.py       # partB_1.png (trend), partB_2.png (composition), partB_3.png (relationship)
python3 partC_figure.py       # partC_figure.png (the board figure)
python3 partD_plotly.py       # BONUS: partD_interactive.html + partD_default.png
```

## What each script writes

| Script | Writes |
|---|---|
| `partA_process.py` | `partA_audit.txt`, `partA_decisions.md`, `clean/district_grid_clean.csv`, `clean/grid_daily_clean.csv`, `clean/generation_mix_clean.csv`, `clean/monthly_energy_by_zone.csv` |
| `partB_charts.py` | `partB_1.png`, `partB_2.png`, `partB_3.png` (300 dpi, source-noted) |
| `partC_figure.py` | `partC_figure.png` (300 dpi, source-noted) |
| `partD_plotly.py` | `partD_interactive.html` (self-contained), `partD_default.png` |

Everything reads the committed `data/` (unmodified — verify with
`diff -r data <reference>/week6/assignments/data`) through paths relative to
each script. No seed is needed: nothing is random. `vizlib.py`, `tslib.py`,
`geolib.py` and `selfcheck.py` are copied unchanged from the reference repo.

## The answers in one line each

- **Task A:** 11 defect kinds found and fixed in code (see `partA_decisions.md`);
  36 of 37 published checkpoints pass on the audit, with the single exception
  documented there (P1 June 2026 energy: the readings give 1,199,207 MWh by two
  independent methods, not the brief's 1,200,239 — the discrepancy is reported,
  not forced).
- **Task B:** trend = monthly energy by zone from meter *changes*; composition =
  generation shares from parts only (solar 4.1% → 7.9% while the total fell 5.0%);
  relationship = interruption rate vs mean duration (r = −0.17, n = 22).
- **Task C:** least reliable per 1,000 households are **D12, D11, D13** — the
  raw-count map would have sent the budget to D17, D13, D24 instead
  (`partC_note.md`).
- **Task D (bonus):** `partD_interactive.html` — hover, legend isolation and
  date zoom over the Task B trend, with the guardrails in `partD_note.md`.
