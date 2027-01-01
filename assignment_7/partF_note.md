# Week 7 — Task F1 bonus: the same pipeline on real data

**Dataset:** Gapminder's country–year panel (population, life expectancy,
GDP per capita; 142 countries × 12 five-year observations, 1952–2007;
1,704 rows). **Source:** the file as distributed in the course reference
repository (`week1/assignments/data/gapminder.csv`), cloned from
github.com/UsmarHaider/data-visualization on **2027-01-01**; the committed
copy `partF_gapminder.csv` is byte-identical to that source (md5
`dc3083e1af9c6ca80fd7b297188d4f77`). Gapminder is a real, public dataset
built from UN/World Bank series — not synthetic course data.

**Pipeline rerun:** `partF_process.py` audits the file (dtypes, missing,
key uniqueness, calendar regularity, ranges), writes
`partF_clean/gapminder_clean.csv` and `partF_decisions.md`;
`partF_screen.py` draws the one screen (`partF_screen.png`, 300 dpi).

**The named defect, evidenced:** Kuwait's GDP per capita in 1952 is
**108,382** — 7.4× the next-highest country that year (Switzerland,
14,734) and 2.3× Kuwait's own 2007 value (47,307). A pre-oil-boom 1952
income seven times Switzerland's is not credible as a measurement; it
reads as a later oil-era figure back-cast to the series start. Rule:
flag and retain (4 Kuwait country-years, 1952–1967), never average it
into a mean, plot GDP on a log scale, label the point. The audit also
flags Rwanda's life-expectancy collapse (44.0 → 23.6 → 36.1, 1987–1997) —
retained, because a catastrophe that recovers smoothly is real-world data
doing its job, and smoothing it away would be the actual error.

**Finding:** population-weighted life expectancy rose 48.9 → 68.9 years
(1952 → 2007), yet the 2007 gap between the 10th and 90th percentile
country is still 31.6 years (48.2 vs 79.8) — universal gains, no
convergence guarantee. The file itself is a complete rectangle with zero
missing values and zero duplicate keys: verification, honestly reported,
is the cleaning.
