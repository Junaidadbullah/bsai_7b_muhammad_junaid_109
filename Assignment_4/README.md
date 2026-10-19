# Data Visualization — Week 4

**Student:** Muhammad Junaid  
**Program:** BSAI 7B  
**Roll No.:** 109

This submission covers time-series analysis, smoothing, part-to-whole
legality, hierarchy visualizations, and the e-commerce review figure.

## Files

- `partA_charts.py` rebuilds and redesigns all nine diagnostic cases.
- `partB_windows.py` computes window, smoother, decomposition, lag, and
  window-sensitivity evidence.
- `partC_shares.py` tests share legality and records two live reader trials.
- `partD_figure.py` audits the hourly data and exports the 2x2 figure at
  300 dpi.
- `partE_justification.pdf` records the chart and data decisions.

Run scripts from this folder:

```text
python -m pip install -r requirements.txt
python partA_charts.py
python partB_windows.py
python partC_shares.py
python partD_figure.py
python partE_justification.py
python evaluate_week4.py
```

The supplied datasets are synthetic teaching data. The Part C result is
recorded from one live reader and is interpreted descriptively, not as
population evidence. The pie was presented before the bar, so practice and
order effects are acknowledged; no population-level timing claim is made.

For LMS submission, package this folder as `W4_109.zip` after removing
`__pycache__` directories and `.pyc` files.
