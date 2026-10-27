# Assignment 5 — Multivariate and Geospatial Visualization

**Student:** Muhammad Junaid | **Roll:** 109 | **Program:** BSAI 7B | **Course:** CDB601220 Data Visualization

This folder implements the mandatory five parts of the **Week 5** assignment using the course data and unchanged supplied `geolib.py`/`vizlib.py`. It contains **nine re-created misleading designs with plotted corrections (A)**, **five printed numerical design decisions (B)**, **paired reader maps and the recorded five-response study (C)**, **three production health figures (D)**, and **one page of design justification (E)**.

> The included medical, geographic and crime tables are **synthetic course teaching data** and do not describe real populations or incidents. The Part C choices are chat-supplied reports of reader selections and are never algorithmically generated. The updated Part C study uses the instructor's exact police-allocation question. Reader responses were supplied by the experiment organizer; participant identities were not independently verified.

## How to run (offline)

Run in the extracted `Assignment_5` folder on **Python 3.10 or later**:

```bash
python -m pip install -r requirements.txt
python geolib.py
python partA_charts.py
python partB_decisions.py
python partC_maps.py
python partC_analysis.py
python partD_bubble.py
python partD_pcp.py
python partD_choropleth.py
python partE_justification.py
python validate_outputs.py
```

All file paths are relative to each script's location; the scripts also work when called from a different current working directory. They read committed local CSV/GeoJSON files and make no live network requests. The toolkit itself does not require geopandas or GIS packages.

## Deliverables and what they show

| Part | Code | Main outputs | Interpretation |
|---|---|---|---|
| **A: 36 marks** | `partA_charts.py` | `partA_diagnosis.pdf` (9 pages, original+repair per case), `figures/partA_case1.png` … `case9.png` | Area law, raw denominators, scaled axes, PCP adjacency, false quantile gradient, Poisson noise, MAUP, land/population distortion, radar-area ambiguity |
| **B: 15 marks** | `partB_decisions.py` | `partB_output.txt`, `figures/partB_overplotting.png`, `figures/partB_funnel.png` | Area/diameter, 9k-point cluster comparisons, three GDP scalings and PCA, projected versus unprojected area, Poisson 95% funnel |
| **C: 9 marks** | `partC_maps.py`, `partC_analysis.py` | `partC_mapA.png`, `partC_mapB.png`, `partC_reader_results.csv`, `partC_reader_reasons.csv`, `partC_output.txt` | Twenty matched fictional counties; count vs rate; five supplied paired response sets; mean overlap 1.60/3 |
| **D: 25 marks** | `partD_bubble.py`, `partD_pcp.py`, `partD_choropleth.py` | `partD_bubble.png`, `partD_pcp.png`, `partD_choropleth.png` | Area-calibrated bubbles, rank-scaled greyscale/region-brushed PCP, equal-area five-class rate map plus count bars |
| **E: 15 marks** | `partE_justification.py` | `partE_justification.pdf` (1 page) | Four channels, scaling and computed order, denominator/classes/projection, raw-count counterfactual and ethics |

The Part A PDF includes **all nine actual chart pairs** and a short, individually tested decoy and numerical mechanism for each. All exported PNGs are 300 dpi with tight bounding boxes. The five-color legends display the actual class boundaries. Bubble-area legends state actual resident population, not scaled marker sizes.

### Preview: Part D

![Bubble chart showing access vs GDP](partD_bubble.png)

![Rank-scaled parallel coordinates with one region brushed](partD_pcp.png)

![Rate choropleth and raw count comparison](partD_choropleth.png)

### Part C — Choropleth maps and reader experiment (9 marks)

**Research question:** How does population normalization affect the counties readers select for extra police resources?

**Exact question presented for each map:** “Which three counties would you send extra police to, and why?”

**Maps and measure:** Map A shows total reported crimes. Map B shows crimes per 100,000 residents, calculated as `(reported crimes / population) × 100,000`. Both maps use the same county boundaries, an equal-area projection, five Jenks classes, and a sequential blue colour ramp. The course data are fictional and cannot support real policing decisions. All 20 county records match geographic boundaries; four additional non-county polygons (D21–D24) are excluded from both maps.

**Procedure:** The organizer reported collecting responses from five distinct readers. Each reader saw Map A first, selected three counties and gave a reason, then saw Map B and answered the same question. The responses were provided in the conversation and are treated as reported observations, not programmatically simulated participants. The reader identities and independence were not externally verified. Because everyone saw A before B, order effects are possible.

**Recorded selections (fresh experiment):**

| Reader | Map A | Map B | Shared counties | Overlap |
|---|---|---|---|---:|
| R1 | D04, D15, D13 | D08, D05, D15 | D15 | 1 |
| R2 | D04, D15, D13 | D08, D13, D15 | D13, D15 | 2 |
| R3 | D04, D15, D13 | D08, D05, D15 | D15 | 1 |
| R4 | D04, D15, D13 | D05, D13, D15 | D13, D15 | 2 |
| R5 | D04, D15, D13 | D08, D15, D13 | D13, D15 | 2 |

**Calculation:** For each reader, overlap is the size of the intersection of the two sets of three county codes. Mean overlap = `(1 + 2 + 1 + 2 + 2) / 5 = 1.60` counties out of three. All five readers chose the same three counties on Map A; Map B produced more varied priorities, often including D08 or D05. This suggests that normalization changes the interpretation of the crime pattern. The results are descriptive and do not establish that any allocation is optimal.

**Files:** `partC_maps.py` creates `partC_mapA.png`, `partC_mapB.png` and `partC_joined_data.csv`; `partC_analysis.py` reads `data/partC_reader_responses.csv`, checks the recorded choices, and generates `partC_reader_results.csv` and `partC_output.txt`. The readers' own reasons are recorded in the new experiment files (for example `partC_reader_results.csv` or `partC_reader_reasons.csv`, depending on the included CSV schema). `partC_experiment_analysis.md` contains the fuller experiment discussion. The present README is the single top-level guide; no `PART_C_FOLLOWUP.md` is needed.



### Part F (optional bonus)



## Dataset, provenance and exclusions

- Ten course files in `data/` are the provided seven synthetic CSV tables and three fictional GeoJSON boundary sets (plus `DATA_DICTIONARY.md`). `geolib.py` and `vizlib.py` are provided toolkits, kept unchanged.
- The five fresh official-question response sets were supplied through chat and are not part of the generated teaching source files.
- D1: 60/60 countries, no exclusions. GDP outlier preserved. Marker area bounds 24–900 pt².
- D2: 60/60 countries, no exclusions. Five axes in the greedy absolute Pearson correlation order, percentile-rank scaled with one 10-country region brushed.
- D3: 24/24 matched health-district codes, zero unmatched geometry, zero suppressed/merged units. Legend units: *cases per 100,000 residents*. Equal-area before drawing the regions.
- Part C: 20/20 matched county rows, four unused boundary features. No county or reader-response rows deleted.
- Part B5: one of 40 small-area units outside the specified 95% Poisson funnel; the task is an examination of instability, not an instruction to identify real places as hotspots.

**Official assignment:** https://github.com/UsmarHaider/data-visualization/blob/main/week5/assignments/TASKS.md


## Optional Part F — real-world normalized map (+5 marks)

`partF_map.py` is designed to download World Bank urban population (`SP.URB.TOTL`) and total population (`SP.POP.TOTL`) for 2023 and join the calculated urban share to Natural Earth admin-0 boundaries. The intended metric is `(urban population / total population) × 100`, shown in five classes with an equal-area EPSG:6933 projection. Downloading source data requires an internet connection on the first run.

