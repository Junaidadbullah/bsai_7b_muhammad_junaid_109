# Part C — New official-question reader experiment

**Question shown to readers on each map:** “Which three counties would you send extra police to, and why?”

Five different real readers were reported by the submitter. Each was shown Map A (total reported crimes) before Map B (reported crimes per 100,000 residents); three choices and a reason were supplied for each map. The reported new-round responses were received together in chat. The exact response wording is preserved in `partC_reader_reasons.csv`. Participant identity and whether responses were recorded contemporaneously cannot be independently verified from the chat.

## Results

| Reader | Map A choices | Map B choices | Common choices | Overlap |
|---|---|---|---|---:|
| R1 | D04, D15, D13 | D08, D05, D15 | D15 | 1 |
| R2 | D04, D15, D13 | D08, D13, D15 | D13, D15 | 2 |
| R3 | D04, D15, D13 | D08, D05, D15 | D15 | 1 |
| R4 | D04, D15, D13 | D05, D13, D15 | D13, D15 | 2 |
| R5 | D04, D15, D13 | D08, D15, D13 | D13, D15 | 2 |

Mean overlap = (1+2+1+2+2)/5 = **1.60 of 3**. All five readers changed at least one county after viewing the population-normalized map. Four of five included D08 on Map B; all five retained D15. The reasons commonly cite raw incident burden for Map A and per-resident rates for Map B. These are reader explanations, not independent evidence of the optimal police allocation.

## Maps and calculations

- Both maps use `data/county_crime.csv` joined by county code to `data/districts.geojson`.
- 20 of 20 county records join. Four additional teaching polygons D21–D24 are intentionally not mapped.
- Map A: total reported crime incidents; Map B: crimes per 100,000 residents = crimes/population × 100,000.
- Same geography, equal-area projection, five Jenks classes and sequential blue colour scheme on both maps.
- Exact dataset top three by raw count: D04, D15, D07. By normalized rate: D08, D13, D05. Colour bins do not uniquely rank counties within a class; observed choices must not be altered to match numeric ranks.
- Count and population are strongly correlated (Pearson r ≈ 0.9348). The different maps answer different questions: workload versus per-resident reported incident rate.

## Provenance and ethics

The dataset and map boundaries are synthetic course teaching materials; they are not real crime statistics. The new official-question responses are stored in `data/partC_reader_responses.csv` (30 rows) and `partC_reader_reasons.csv` (10 reasons). Only the newly collected official-question experiment is included in this submission. The submitted responses are not modified to match calculated ranks. The study is descriptive with five readers and cannot establish causal risk or a real policing policy. The participant recruitment and independent conduct are user-reported, not independently verified.
