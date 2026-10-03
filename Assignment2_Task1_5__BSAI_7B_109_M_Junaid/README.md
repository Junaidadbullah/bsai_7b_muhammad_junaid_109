# Week 2 — Visual Perception Assignment

This submission contains all five Week 2 tasks, the required datasets/stimuli, executed notebooks with static outputs, 300-DPI exports, and a pre-submission validator.

## Important integrity requirement
Tasks 1, 2, 4 and the reader test in Task 5 require a **real person**. The delivered copy intentionally leaves those measurements blank. Do not submit invented reaction times, group counts, ratio estimates, or a fabricated reader sentence. The course brief explicitly gives invented/implausible human results zero credit.

## Folder structure

```text
week2_full_marks_submission/
├── task1.ipynb
├── task2.ipynb
├── task3.ipynb
├── task4.ipynb
├── task5.ipynb
├── perception_redesign.png
├── data/
│   ├── stimuli_search.csv
│   ├── stimuli_gestalt.csv
│   ├── channel_trials.csv
│   ├── car_crashes.csv
│   ├── tips.csv
│   ├── iris.csv
│   ├── gapminder.csv
│   ├── search_results.csv          # fill by Task 1 experiment
│   ├── gestalt_results.csv         # fill by Task 2 experiment
│   ├── task2_connection.txt        # fill by Task 2 connection comparison
│   ├── participant.txt             # real reader's first name or role
│   └── reader_sentence.txt         # verbatim Task 5 sentence
├── exports/
├── finalize_submission.py
├── validate_submission.py
├── HUMAN_EXPERIMENTS.md
├── SELF_EVALUATION.md
└── requirements.txt
```

## First run

```bash
pip install -r requirements.txt
jupyter notebook
```

The notebooks already contain static outputs. Run them from top to bottom after entering real-reader data.

## Real-reader completion workflow

1. Put a non-sensitive label such as `a classmate`, `my brother`, or a first name in `data/participant.txt`.
2. In `task1.ipynb`, set `RUN_EXPERIMENT = True` and run the experiment once. It writes `data/search_results.csv`.
3. In `task2.ipynb`, set `RUN_GESTALT_EXPERIMENT = True`; then set `RUN_CONNECTION_FIGHT = True`. These write `data/gestalt_results.csv` and `data/task2_connection.txt`.
4. In `task4.ipynb`, set `RUN_EXPERIMENT = True`. It writes `data/channel_results.csv`.
5. Show only `perception_redesign.png` to someone who has not seen the data. Put their one-sentence interpretation **verbatim** in `data/reader_sentence.txt`.
6. Run:

```bash
python finalize_submission.py
python validate_submission.py
```

The finalizer inserts the measured numbers into markdown, re-executes all notebooks, and regenerates required outputs. The validator refuses to report a clean submission while human evidence is missing.

## Week 1 feedback addressed

- **All five tasks attempted**, not only the minimum.
- **Analysis is quantified** rather than just saying a chart is “messy” or has “too many lines.”
- Every important chart includes the perceptual reason: preattentive attribute, Gestalt principle, cognitive load, channel choice, or data-ink trade-off.
- `README.md` is included.
- A Git checklist is included below so the commit author is not left as `Your Name`.

## Git hygiene before pushing

Use your actual identity, not a placeholder:

```bash
git config user.name "YOUR ACTUAL NAME"
git config user.email "YOUR ACTUAL EMAIL"
git config --get user.name
git config --get user.email
```

Then verify the notebooks contain outputs and commit all five tasks plus the data/results files that your instructor expects.

## Task 1 brief inconsistency

The brief says “18 trials” but also asks for one target-present and one target-absent trial in every condition × set-size cell. With 3 conditions and 5 set sizes, full coverage is `3 × 5 × 2 = 30` trials. This solution uses 30 and documents the reason in Task 1 instead of silently dropping two set sizes.

## Data sources

The public datasets mirror the course source files: Seaborn `tips`, `iris`, and `car_crashes`, plus the Gapminder five-year panel. Perception stimuli are generated with the course seed `42`; the seed is not changed.
