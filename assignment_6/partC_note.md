# Week 6 — Task C note (half a page)

**Message, in one sentence:** Per household served, supply is least reliable in
**D12 (50.9), D11 (50.8) and D13 (50.3)** interruptions per 1,000 households over
12 months — not in the districts with the most interruptions.

**Reader:** the National Grid Authority board, dividing the reliability budget.
The ranked panel is the part to quote in the meeting; the map shows *where*
those districts are.

## Parameters, each with its reason

- **Quantity and denominator:** `outages / households × 1,000`, named in words in
  the legend and both axis titles. Households (billed domestic connections) is the
  denominator because interruptions are recorded on domestic feeders; population
  would distort the comparison wherever household size differs (5.70–7.36 persons
  per household across districts). The national pooled rate is **43.7** per 1,000
  households (388,879 ÷ 8,908,512 × 1,000) — a ratio of totals, never a mean of
  the 24 district rates. All three worst districts sit above it; D12/D11 by ~7.
- **Class breaks / scheme:** 5 Jenks (natural-breaks) classes
  — 30.4–33.5, 33.5–36.2, 36.2–42.7, 42.7–45.8, 45.8–50.9 interruptions per 1,000
  households — printed in the legend, sequential Blues. Jenks groups similar rates
  together instead of imposing equal intervals on a clustered distribution.
- **Projection:** equal-area. Colour over area must not be distorted by the
  projection, and no area or density is computed in degrees.
- **Scaling / axis order:** the rate scale is linear and starts at zero in the bar
  panel; districts are ordered by the rate itself (descending), so the ranking the
  board must act on is the first thing read, top to bottom.
- **Period and coverage:** the 12 months as filed in the register. All 24 districts
  have an interruption *count* and a household denominator, so the map shows all 24.
  (D09 and D20 lack a usable `outage_minutes` total — their durations are unknown,
  but their rates are not, and they are not suppressed.)
- **Suppression rule — none applied, argued with a number:** the smallest
  denominator is D14 with 76,721 households. At the pooled rate its expected count
  is 3,349 interruptions, and `geolib.funnel_limits()` puts its 95% Poisson limits
  at 42.2–45.1 per 1,000 households — a ±1.5 band around 43.7. No district is small
  enough for its rate to be noise, so no district is merged or hidden.

## The counterfactual (ethics clause)

The raw-count version of this figure — interruptions mapped and ranked without
dividing by households — points at **D17 (63,237), D13 (55,879) and D24 (43,710)**.
That list is a population map: r(interruptions, households) = **+0.991**, against
r(rate per 1,000 households, households) = **+0.175** once the denominator is applied.

Sending the reliability budget to the count version's top three takes it away from
**D12** (worst rate in the federation, only ~12,067 raw interruptions because it has
237,190 households) and **D11** (second-worst rate, fifth by count). **D13 is on both
lists** — 1,110,000 households makes its count large, *and* its rate (50.3) is the
third-worst in the country; that overlap is the finding, not a coincidence to
average away. A raw-count map of outages, like one of disease or crime, names the
largest districts every time and sends the money there regardless of how badly
anybody is actually served. The rate map is the one the board should fund from —
with D09/D20's unknown durations chased up before any duration-based programme
reaches them.
