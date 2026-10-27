# Part C — Two-map reader activity: recorded observations and audit

**Student:** Muhammad Junaid | Roll 109 | BSAI 7B | CDB601220

**Source data:** `data/county_crime.csv` and `data/districts.geojson` are fictional, course-generated teaching files. They are not observed crime records from a real place. The map units are coded D01–D20 and deliberately share geometry from the 24-district teaching boundary file.

## Data collection and experimental limitations

Five response sets were supplied sequentially in this conversation for Map A followed by Map B. These selections are recorded in the order supplied, without correction to match the data. The raw, 30-row observation log is `data/partC_reader_responses.csv`. The required one-row-per-reader format is `partC_reader_results.csv`, derived by `partC_analysis.py`.

**Protocol difference:** The question actually posed was “Which three counties appear to have the highest crime counts/rates?” The assignment's intended question was “Which three counties would you send extra police to, and why?” No participant reasons were recorded. The actual prompts therefore assess perceived high-looking counties, **not police deployment recommendations**. Participant identity/independence is not independently verifiable from the chat records. No quotations, reasons or confidence ratings have been invented.

## Unmodified responses

| Reader | Map A: total reported crimes | Map B: rate per 100,000 | Set overlap |
|---|---|---|---:|
| R1 | D04, D15, D13 | D08, D05, D15 | 1 |
| R2 | D04, D15, D13 | D08, D13, D15 | 2 |
| R3 | D04, D15, D13 | D08, D05, D15 | 1 |
| R4 | D04, D15, D13 | D05, D13, D15 | 2 |
| R5 | D04, D15, D13 | D08, D15, D13 | 2 |

Mean overlap = (1 + 2 + 1 + 2 + 2) / 5 = **1.60 counties out of three**. Every reported reader changed at least one choice. A reader's answers are not edited in either map after the other one appears.

## Source values and rank comparison

The dataset yields by **count**: D04 Dunmere (5,971), D15 Pellbrook (5,680), D07 Grimsby (3,038). By **rate per 100,000 residents**: D08 Hollowfield (1,800.00), D13 Netherby (1,782.94), D05 Elmsworth (1,745.45). The computed top three sets have zero overlap. Correlation between total crimes and population is **+0.9348** (Pearson r).

All five readers selected D13 (3,031 counts) instead of D07 (3,038 counts) for Map A's third choice; these differ by just **7 crimes** and are in the same five-class shade. Five readers selected D15 on the rate map even though its exact rate is outside the top-three. The colour classes encode **intervals, not an exact sort order**, so disagreement with a rank table is unsurprising. Do not adjust observed selections after seeing calculated results.

**Map A** shows where more incidents were reported in absolute numbers, which here correlates strongly with population. **Map B** shows reported incidents **relative to resident population**, not raw workload. Neither, alone, establishes the best location for extra police or measures causal risk.

## Map recipe and reproducibility

- Boundary file: `districts.geojson`, the 2026 course-provided synthetic fictional federation.
- Joins: 20/20 crime data rows matched their district polygons by `code`; unmatched county records: **0**.
- Four **unused polygons** D21–D24 are excluded in both maps; they are not failed county data joins.
- Projection: same Lambert cylindrical equal-area on both maps.
- Scheme: five **Jenks natural breaks**, same one-direction sequential blue ramp, both legends print each interval, with the denominator stated in Map B.
- The outputs and 30-choice audit can be recreated by `python partC_maps.py` and `python partC_analysis.py`.

## Evidence quality and marks

The maps, data matching, preserved response sets and overlap calculation are complete. However, the missing independent participant reasons and the changed question are material differences from the official Part C protocol. The teacher must determine the mark for the study component, and a perfect 9/9 is **not asserted**. The appropriate next step, if allowed, is to run the prescribed question with five independently identifiable readers and collect reasons prospectively, not to backfill invented responses.

Official assignment: https://github.com/UsmarHaider/data-visualization/blob/main/week5/assignments/TASKS.md
