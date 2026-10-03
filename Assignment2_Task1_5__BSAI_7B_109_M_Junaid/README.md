# Week 2 --- Visual Perception Assignment

**Student:** Muhammad Junaid\
**Program:** BSAI 7B\
**Roll No.:** 109

This submission contains all five Week 2 assignments on **Visual
Perception**. Each task is provided as a separate Jupyter notebook
containing code, charts, outputs, and explanations of how
visual-perception principles affect chart design.

## Submission Structure

``` text
Assignment2_Task1_5__BSAI_7B_109_M_Junaid/
├── task1.ipynb
├── task2.ipynb
├── task3.ipynb
├── task4.ipynb
├── task5.ipynb
├── data/
│   ├── car_crashes.csv
│   ├── channel_results.csv
│   ├── channel_trials.csv
│   ├── gapminder.csv
│   ├── gestalt_results.csv
│   ├── iris.csv
│   ├── search_results.csv
│   ├── stimuli_gestalt.csv
│   ├── stimuli_search.csv
│   └── tips.csv
└── exports/
    ├── perception_redesign.png
    ├── task3_bad_overloaded.png
    ├── task3_chunked.png
    ├── task3_five_step_declutter.png
    ├── task3_overstripped.png
    └── task3_tips_reference_line.png
```

## Setup

Install the packages used in the Week 2 assignment:

``` bash
pip install pandas numpy matplotlib seaborn jupyter ipykernel
```

The notebooks use relative paths and expect the datasets to remain
inside the `data/` directory.

The stimulus files supplied for the assignment are used without changing
the assignment's fixed seed.

## Task 1 --- Preattentive Attributes and Visual Search

`task1.ipynb` studies how quickly a reader can find targets using
**colour**, **shape**, and a **conjunction of features**.

The notebook:

-   renders the supplied visual-search stimuli;
-   records real-reader response times and correctness;
-   keeps target-present and target-absent trials separate;
-   plots response time against set size;
-   calculates slopes in milliseconds per additional item; and
-   explains parallel preattentive search versus serial conjunction
    search.

The recorded experiment results are stored in:

`data/search_results.csv`

### Task 1 instruction note

The assignment text contains a numerical inconsistency: it says to
select **18 trials**, while also requesting one target-present and one
target-absent trial for every combination of 3 conditions and 5 set
sizes.

Full coverage requires:

`3 conditions × 5 set sizes × 2 target states = 30 trials`

The notebook uses 30 trials so every condition and set size is
represented for both target-present and target-absent cases.

## Task 2 --- Gestalt Principles of Grouping

`task2.ipynb` demonstrates the six Gestalt principles used in the
assignment:

-   proximity;
-   similarity;
-   enclosure;
-   continuity;
-   closure; and
-   connection.

The notebook includes the six-panel stimulus figure, real-reader
perceived-group counts, a connection-versus-other-cues comparison, and
an application of proximity to a real chart.

The recorded reader results are stored in:

`data/gestalt_results.csv`

Observed reader responses are reported as collected, including responses
that do not exactly match the intended grouping.

## Task 3 --- Cognitive Load and Data-Ink Ratio

`task3.ipynb` begins with a deliberately overloaded 51-state bar chart
and progressively reduces unnecessary visual load.

The notebook includes:

-   a saved `BAD EXAMPLE`;
-   intrinsic, extraneous, and germane load classification;
-   a data-ink ratio estimate with its working shown;
-   a five-panel progressive decluttering figure;
-   working-memory chunking based on the 4 ± 1 guideline;
-   an intentionally over-stripped `BAD EXAMPLE`;
-   a stopping rule for decluttering; and
-   a `tips.csv` example showing how adding useful ink can reduce
    cognitive load.

Task 3 exports are stored in the `exports/` directory.

## Task 4 --- Channel Effectiveness

`task4.ipynb` compares five quantitative visual channels:

-   position;
-   length;
-   angle;
-   area; and
-   colour lightness.

A real reader completes all 30 ratio-estimation trials. The notebook
computes absolute error, ranks the channels by mean absolute error,
compares the observed ranking with the expected perceptual ranking, and
applies high- and low-ranking channels to the Iris dataset.

The completed experimental results are stored in:

`data/channel_results.csv`

Because the experiment uses one reader and a small number of trials, its
results are treated as descriptive evidence rather than population-level
statistical evidence.

## Task 5 --- Perception Redesign Capstone

`task5.ipynb` redesigns a Gapminder spaghetti chart so that the final
figure communicates one clear Pakistan-versus-world life-expectancy
message.

The notebook includes:

-   a genuinely bad 142-country spaghetti chart;
-   a perception audit before redesign;
-   one clear pop-out message with grey context;
-   a named Gestalt principle;
-   quantitative information encoded using position on a common scale;
-   sample size, missing rows, and exclusions declared on the figure;
-   a perception audit after redesign;
-   a real-reader one-sentence interpretation;
-   analysis of whether the reader's interpretation matches the intended
    message; and
-   an explicit discussion of the redesign's trade-off.

The final redesign is exported as:

`exports/perception_redesign.png`

at **300 DPI** using `bbox_inches="tight"`.

## Human-Reader Experiments

Tasks 1, 2, and 4 contain measurements collected from a real reader.
Task 5 contains a real reader's one-sentence interpretation of the
redesigned chart.

The results are reported as observed, including results that disagree
with the expected theory. The notebooks do not treat these small
experiments as population-level evidence.

## Reproducibility

All notebooks are designed to run from top to bottom using the included
files and relative paths.

For final submission:

1.  keep the `data/` and `exports/` folders in the assignment directory;
2.  restart the notebook kernel;
3.  run all cells from top to bottom;
4.  confirm that no cell produces an error; and
5.  save each notebook with its outputs visible.

## Main Files to Submit

-   `task1.ipynb`
-   `task2.ipynb`
-   `task3.ipynb`
-   `task4.ipynb`
-   `task5.ipynb`
-   `data/`
-   `exports/`
-   `README.md`
