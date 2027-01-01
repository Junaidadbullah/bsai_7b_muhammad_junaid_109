# Week 7 — Task E: the note (half a page)

**Message, one sentence:** punctuality did not improve — the network's
+1.73-point rise (78.87% → 80.60%, complete quarters 2025 Q2 → 2026 Q2) is a
mix artefact: every mode fell (−1.31 Metro, −0.85 BRT, −1.10 Bus, −1.19 Ferry)
while Metro's share of departures doubled (10.9% → 21.8%) and Bus's fell
(71.6% → 57.6%), decomposing exactly into within-mode −1.10 points and mix
+2.82 points.

**Readers:** the Secretary (tiles + panel 1, thirty seconds), the finance
director (panel 3, which quotes journeys and PKR — never boardings), and a
journalist with the link (the headline and standfirst carry the units, so a
screenshot still says what it is a picture of). **Reading order, one
sentence:** the tiles state the published headline and immediately cross-
reference its audit, panel 1 proves the headline is a mix shift, then the
screen turns to the two money questions — where the corridor goes (panel 2)
and whether the fare box is really recovering (panel 3) — in the board's
agenda order.

**Parameters, each with its reason.** *Window:* complete quarters for the
reversal (2025 Q2 vs 2026 Q2) because a partial quarter would compare
different numbers of filed days; complete months to Aug 2026 everywhere
else, September 2026 excluded because Bus and Ferry stopped filing on
21 Sep. *Aggregation:* every rate is a ratio of summed counts
(`trips_on_time` sums ÷ `trips_operated` sums), never a mean of daily
percentages; the 7 impossible returns contribute boardings but no
punctuality, in both sums excluded. *Unit:* boardings (daily returns,
register, routes) and journeys/PKR (fare table) are kept in separate
panels and never added or drawn on one axis — overall there are 1.305
boardings per journey because passengers change vehicles. *Denominator:*
panel 2 maps boardings **per 1,000 residents** (denominator named in the
legend and the standfirst) because the corridor question is about service
per person, not district size. *Breaks:* five Jenks classes
(4,683 / 8,090 / 11,921 / 16,179 / 20,437 / 30,655), printed on the panel,
because Jenks minimises within-class variance for a skewed rate. *Projection:*
equal-area, because colour over area is the encoding and a Mercator would
make area itself lie. *Channels:* hue means mode and only mode (panel 1's
network bar is grey and hatched so it cannot be mistaken for a fifth mode);
lightness means the map rate and only there; KPI tiles use sign and arrow,
never colour alone. No district is suppressed or merged: the smallest
denominator is D14 at 468,000 residents, large enough that its rate is
stable, and all 24 districts are published.

**The counterfactual.** Had panel 2 mapped raw boardings instead, it would
have been a population map: r(boardings, population) = **+0.945** across the
24 districts, against r(boardings per 1,000 residents, population) =
**+0.249**. The raw-count top 3 — **D17, D09, D13** — are simply the biggest
districts (the five most populous hold 59.9% of the people on 12.6% of the
land), while the rate top 3 are **D12, D21, D09**. Only **D09** is on both
lists, and that is the finding: D09 is both large *and* heavily boarded per
resident, whereas D12 and D21 top the rate because people there genuinely
depend on the network, not because they are big. The count version would
have sent the corridor to D17 and D13 and taken it away from D12 and D21 —
the two districts whose residents ride most per head. **Ethics clause:** a
count map presented as "where need is greatest" quietly converts
population into priority and starves small, high-dependence districts of
infrastructure; normalising and naming the denominator in words is what
stops the screen from laundering size into desert. The same discipline
applies to the headline tile: quoting +1.73 points without panel 1 beside
it would tell the board service improved when every mode, measured on its
own, got worse.
