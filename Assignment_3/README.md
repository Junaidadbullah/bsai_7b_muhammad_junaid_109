# Data Visualization — Week 3 | Roll 109 | BSAI 7B

**Student:** Muhammad Junaid\
**Program:** BSAI 7B\
**Roll No.:** 109 

**Format:** 5 self-contained executed main task notebooks (A–E) plus one optional bonus notebook. Figures and calculations are reproducible from the included datasets and recorded observations. All saved charts are inspectable without rerunning.

## Submission Files

- `partA_nine_cases.ipynb` / `partA_charts.py`: 9 reconstructed claims and 9 honest redesigns, supported by numerical tests. `partA_diagnosis.pdf` provides one case per page with both figures and explanations.
- `partB_lie_factor.ipynb` / `partB_lie_factor.py`: Tool-calculated A–E audit plus dual-axis reasoning. `partB_audit.csv` stores the actual computations.
- `partC_palette.ipynb` / `partC_palette.py`: CVD simulations for four viewing conditions and worst-pair ΔE. `partC_palette.png` and `partC_audit.csv` provide evidence.
- `partD_clinical_figure.ipynb` / `partD_figure.py`: Data audit, parsing, variable-level validity rules, reshaping, bin sensitivity, and a four-panel clinical figure. `partD_figure.png` is saved at 300 dpi, with appendix comparisons in `figures/`.
- `partE_justification.ipynb` and the **single-page** `partE_justification.pdf`.
- `bonus_popout.ipynb` / `popout_experiment.py`: Optional visual perception experiment containing four visual-search stimuli, randomized participant orders, and actual response measurements collected from five classmates.
- `bonus_timings.csv`: Contains **20 real recorded observations from five participants**, with four experimental conditions per participant. The dataset includes response timings and correctness measurements. These are actual experimental observations, not fabricated or placeholder values. The bonus notebook analyzes the recorded measurements and produces summary statistics, a strip chart, and speed comparisons.

## Reproduction from a Clean Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python vizlib.py
jupyter notebook
```

Open the root `W3_109` folder as the working directory and **Run All** notebooks A, B, C, D, E, and the optional bonus notebook.

Alternatively, execute the accompanying Python scripts from the same folder (e.g., `python partD_figure.py`).

Outputs are saved in the notebooks and `figures/`.

## Rules and Audit Notes

Every figure is explicitly created using `fig, ax = plt.subplots(...)` (or an array of axes), named axes, fixed parameters, and `fig.savefig` before `plt.show`.

No figure hides device-fault values without explicitly documenting the exclusions.

For the clinical dataset, **zero entire patient records were discarded**. Instead, 402 BMI sentinel measurements and 37 heart-rate device-fault measurements were marked as missing in their respective columns. Before-and-after means are documented in the notebook and PDF.

This variable-level cleaning prevents an invalid heart-rate measurement from removing otherwise valid cholesterol or blood-pressure observations.

`map_mmhg` is a computed variable and is therefore excluded from the inference heatmap. `risk_score` must not be naively pooled.

### Bonus Experiment — Data Collection and Integrity

The optional visual perception experiment was conducted using **five real participants**, with each participant completing four experimental conditions.

A total of **20 observations** were recorded in `bonus_timings.csv`.

The experiment evaluates how different visual-search conditions affect participant response times and correctness.

The following practices were maintained:

- Recorded participant responses were used rather than simulated or invented measurements.
- Four experimental conditions were evaluated for each participant.
- Randomized presentation orders were used to reduce potential ordering effects.
- Original recorded timings and correctness values were preserved for analysis.
- Results are interpreted as a small-sample exploratory experiment and are not generalized to the wider population.

### Disclosure

All quantitative findings in Parts A–E are derived from the provided synthetic teaching datasets.

The optional bonus experiment uses **real response measurements collected from five participants**, stored in `bonus_timings.csv`.

No participant response measurements were fabricated or substituted with synthetic values.

The bonus analysis is based on the recorded experimental observations, and its results are reproducible by rerunning `bonus_popout.ipynb` using the included CSV file.