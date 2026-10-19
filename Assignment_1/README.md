# Data Visualization Assignment

**Student:** Muhammad Junaid
**Program:** BSAI 7B
**Roll No.:** 109

This repository contains the complete solution for all five **Data Visualization tasks**. Each task is completed in a separate Jupyter Notebook using the provided dataset.

The notebooks include data preparation, visualizations, chart-choice justifications, and written interpretations based on the assignment requirements.

## Repository Structure

```text
Assignment_1_Task1_5_BSAI_7B_109_M_Junaid/
│
├── README.md
│
├── task1.ipynb
├── task2.ipynb
├── task3.ipynb
├── task4.ipynb
├── task5.ipynb
│
├── datasaurus.csv
├── gapminder.csv
├── penguins.csv
├── mpg.csv
└── flights.csv
```

## Tasks

### Task 1 — Prove Why We Visualize

**Notebook:** `task1.ipynb`  
**Dataset:** `datasaurus.csv`

This task demonstrates why summary statistics alone are not enough to understand data.

The notebook:

- Calculates mean, standard deviation, and correlation for all Datasaurus datasets.
- Compares their statistical summaries.
- Visualizes the datasets using scatter plots with consistent axes.
- Shows how datasets with very similar statistics can have completely different visual patterns.
- Explains why visualization is necessary alongside numerical summaries.

---

### Task 2 — Trends and the Spaghetti Problem

**Notebook:** `task2.ipynb`  
**Dataset:** `gapminder.csv`

This task investigates life expectancy and GDP per capita across countries.

The notebook:

- Creates an intentionally overcrowded life-expectancy chart containing all countries and its required legend.
- Explains problems such as overplotting, colour cycling, legend overload, and difficulty tracing individual countries.
- Fixes the problem using continent-level aggregation.
- Provides an alternative solution by highlighting selected countries while keeping the remaining countries as context.
- Compares aggregation and highlighting as two different visualization strategies.
- Examines the strongly skewed GDP-per-capita distribution.
- Investigates the effect of using a logarithmic scale.
- Analyzes how the richest-to-poorest GDP-per-capita ratio changed over time.

---

### Task 3 — Distributions and Relationships

**Notebook:** `task3.ipynb`  
**Dataset:** `penguins.csv`

This task explores distributions, grouped relationships, missing data, and Simpson's paradox.

The notebook:

- Identifies missing values before visualization.
- States how missing observations are handled.
- Examines the overall distribution of penguin body mass.
- Splits the body-mass distribution by species to explain the overall shape.
- Visualizes the relationship between bill length and bill depth by species.
- Explains why the overall relationship can differ from the relationships observed within individual species.
- Discusses this effect using **Simpson's paradox**.
- Compares average body mass across both species and sex.

---

### Task 4 — Pick the Right Chart, Five Times

**Notebook:** `task4.ipynb`  
**Dataset:** `mpg.csv`

This task focuses on selecting visualization types that match different analytical questions.

The notebook investigates:

1. Whether cars became more fuel-efficient between 1970 and 1982.
2. Whether American, European, and Japanese cars differ in fuel efficiency.
3. The relationship between vehicle weight and fuel efficiency.
4. The distribution of cylinder counts across the fleet.
5. Whether improvements in fuel efficiency are associated with cars becoming lighter.

Each visualization includes a justification for why its chart type is appropriate for the question.

The weakest of the five original visualizations is also identified and redesigned, with an explanation of what was improved.

---

### Task 5 — A Real Time Series

**Notebook:** `task5.ipynb`  
**Dataset:** `flights.csv`

This task analyzes monthly airline passenger totals from 1949 to 1960.

The notebook:

- Combines year and month into an ordered time variable.
- Plots the complete passenger time series.
- Separates the long-term growth trend from the repeating seasonal pattern.
- Uses one line per year to examine the within-year seasonal cycle.
- Identifies the consistently busiest month using a dedicated visualization.
- Evaluates which visualization is most appropriate for a report.
- Discusses whether the increasing seasonal swing represents stronger seasonality or is mainly a consequence of overall airline growth.
- Proposes a visualization that can separate relative seasonality from overall growth.

---

## Datasets

| Dataset | Used In | Purpose |
|---|---|---|
| `datasaurus.csv` | Task 1 | Summary statistics vs visual patterns |
| `gapminder.csv` | Task 2 | Life expectancy, GDP and trend visualization |
| `penguins.csv` | Task 3 | Distributions, grouped relationships and Simpson's paradox |
| `mpg.csv` | Task 4 | Chart selection for different analytical questions |
| `flights.csv` | Task 5 | Time-series trends and seasonality |

## How to Run

Clone or download the repository and open the project directory.

The notebooks use common Python data-analysis and visualization libraries, including:

- pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

If needed, install them with:

```bash
python -m pip install pandas numpy matplotlib seaborn jupyter
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open and run:

```text
task1.ipynb
task2.ipynb
task3.ipynb
task4.ipynb
task5.ipynb
```

Run each notebook from top to bottom.

The CSV datasets should remain in the same directory as the notebooks because the notebooks use relative file paths.

## Visualization Principles Followed

The visualizations follow the Week 1 design rules:

- Chart titles communicate the main finding rather than simply repeating axis names.
- Bar charts start at zero.
- Dual y-axes are avoided.
- Colour is used only when it communicates meaningful information.
- Labels are used selectively to avoid unnecessary clutter.
- Missing or excluded observations are stated where relevant.
- Chart types are selected according to the analytical question.
- Visualizations are accompanied by explanations and interpretations.
- Data transformations and aggregation choices are explained where relevant.

## Submission Contents

The repository contains:

- **5 completed Jupyter Notebooks**
- **5 provided datasets**
- **1 README file**

Each notebook contains the code, visualizations, and written analysis required for its corresponding task.