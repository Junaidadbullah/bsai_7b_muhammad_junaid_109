# Week 7 — Task C: the interaction contract

**The chart made interactive:** Task B1, monthly punctuality by mode
(`partC_interactive.py` → `partC_interactive.html`; default state frozen in
`partC_default.png`). Built with Plotly from `clean/ridership_daily_clean.csv`.

**The default state, in one sentence:** all four modes are drawn as complete
months Apr 2025–Aug 2026, and the first thing read is that no mode's line
rises — Metro, BRT, Ferry and Bus all end August 2026 at or below where they
began, in that order — because most readers never touch it, and this sentence
is what they take away.

## The controls

| Control | What it changes | What it does not change | Can the reader get back? |
|---|---|---|---|
| Hover (unified x) | Nothing drawn; shows each mode's exact rate for that month | The data, the scales, the other modes | Yes — move the mouse away |
| Legend click | Isolates one mode (others fade to legend-only) | Other modes' values; double-click on the legend restores all four | Yes — double-click the legend, or reload |
| Legend double-click | Restores the default all-modes view | — | — (this *is* the way back) |
| Date-range slider / drag-zoom | The visible month window | The underlying series: only complete months Apr 2025–Aug 2026 exist in the view at all | Yes — double-click the plot, drag the slider back, or reload |

There is deliberately **no mode filter that sums anything**: boardings here
are never attributed across modes, and the chart plots four separate rates,
so isolating a mode cannot invite a reader to add filtered views into a
whole that double-counts — the failure `overlap_factor()` measures (3.096×)
for route→district attribution. That control does not exist here, and the
caption says routes are counted once, on their route (Task B4 note).

## The thing the control must not invite

Two, and both are designed against:

1. **Zooming onto February 2026 and reading Metro's rate there as a full
   month.** Feb 2026 is Metro's 14-day filing gap: the point rests on 14 of
   28 days. The view annotates exactly that point ("Feb 2026: Metro filed
   14 of 28 days") in both the HTML and the static default, and the caption
   repeats it — the gap is labelled, not hidden by the zoom.
2. **Isolating one mode and quoting its start-to-end change as the
   network's story.** The default shows all four together precisely so the
   comparison is the message; the y-axis title carries the formula (ratio
   of summed counts), so a screenshot of one line still carries its
   definition. And the partial September 2026 — where Bus and Ferry stopped
   filing on 21 Sep — is simply not in the series: there is no half-month
   for a zoom to land on, by construction rather than by warning.
