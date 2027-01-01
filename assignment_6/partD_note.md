# Week 6 — Task D bonus (D1): the interactive chart

**What the interaction lets a reader do that the static chart cannot:** hover any
zone-month to read its exact delivered MWh, click a legend entry to isolate one
zone's seasonal shape, and zoom the date axis to, say, the winter trough against
the following summer — all from `partD_interactive.html`, with no file sent to them.

**What it lets them do that I would rather they did not:** isolate a single zone
over a single cherry-picked window and quote its easiest growth percentage
(e.g. P5 May 2025 → Aug 2026, +24.6%) as if it were the federation's story,
or zoom into September 2026 and compare a part-month against whole ones.

**Guardrails built in:** the data behind the chart are complete months only
(May 2025–Aug 2026; Sep 2026, filed for 11 of 30 days, and Apr 2025, with no
prior meter reading, never enter the series, so there is nothing partial to
zoom *to*); the default state shows all six zones together and `partD_default.png`
is that state frozen for a reader who never interacts; double-clicking the
legend (or reloading the page) restores the default view — the control has a
way back. P4's February 2026 point excludes the meter-reset day's unknown
energy, declared on the chart. Energy is always the *change* in the cumulative
meter reading; the hovered numbers cannot be got by summing the readings column.
