from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    with PdfPages(ROOT / "partE_justification.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.06, .96, "Week 4 — E-commerce review justification", fontsize=16, weight="bold")
        text = """
Student: Muhammad Junaid | BSAI 7B | Roll 109

Panel decisions
1. The daily traffic panel answers “what is the trajectory after the weekly
cycle is separated from noise?” A raw light-grey line preserves the data and
a named 7-day rolling mean shows the weekly trajectory. The primary channel
is position on a common time scale.
2. The weekday-by-hour heatmap answers “when is traffic concentrated?” Mean
sessions per hour use position and a sequential colour lightness scale; no
midpoint is implied.
3. The treemap answers “where is the mass of net catalogue revenue?” Area
shows hierarchy and parent-category hue shows membership. It is a discovery
view, not a precise ranking.
4. The sorted horizontal bars answer “how much net revenue does each
sub-category contribute?” Common baseline and length make comparison more
accurate than area, following the Week 2 position/length ranking.

Time and data decisions
The two timestamp formats were parsed explicitly: ISO strings use
YYYY-MM-DD HH:MM:SS, while slash strings use DD/MM/YYYY HH:MM. This avoids
the silent day/month swap caused by a generic mixed parser. Duplicate
timestamps were removed by keeping the first record (286 duplicate rows).
The cleaned hourly index was sorted before audit, and the missing-hour count
was computed on that true index (312 missing hourly periods after the
explicit parse and de-duplication).
Daily traffic is a flow, so it is aggregated with sum(min_count=1), then
reindexed to a complete daily calendar so absent days remain NaN and break
the line. The final month (September 2025) contains only 11 observed days,
so it is retained but labelled as partial rather than treated as a complete
month. Device labels were normalized from six raw spellings to canonical
classes. There are 235 calendar days without 24 valid hours, including 13
with no valid hour; those incomplete days are excluded from the smoothed
complete-day line rather than being silently treated as zero. The rolling
window therefore cannot bridge an absent day.
For the required regular-period decomposition and lag calculation only,
internal missing daily values are time-interpolated and the count is printed
by Part B; the raw series and its gaps remain the primary evidence.
The 7-day window was fixed before plotting because it removes the weekly
cycle without over-smoothing the trajectory: its standard deviation removes
31.8% of raw variation, compared with 34.9% for 28 days and 39.1% for
91 days. The 7-day report has a hypothetical centred-window edge cost of
three periods, versus 14 and 45; these are not observed losses, and the
actual NaN-output count is reported separately. The raw series remains
visible and the title names the window.

Catalogue rules
The 287 distinct negative-session hours remaining after timestamp
deduplication were treated as invalid sentinels and set to
missing before daily aggregation. The catalogue contains one duplicate SKU,
which is removed before grouping
so the same item is not counted twice. The seven negative net-revenue rows
represent returns/negative net values; they are excluded from area and shown
as a red annotation (-1.1 PKR m total) because negative values have no meaningful area. The
catalogue is rolled up at sub-category level. No
sub-category fell below the 1% threshold, so the declared Other bucket is
empty (“no categories below 1.0%”). The treemap is therefore limited to the
eight sub-categories and the bar chart repeats the same roll-up. The
catalogue-level share is only drawn after checking that the chosen parts form
a meaningful whole.

Symmetry and limitations
The cleaning rules were selected from data validity, not from whether they
made the trend or hierarchy look stronger. Missing hours and the partial
tail are disclosed; 235 incomplete calendar days (including 13 with no
valid hours) are excluded from the displayed complete-day smoothing, so the
line describes fully observed days rather than pretending missing coverage
is zero traffic. No interpolation is presented as observation. The
treemap communicates mass and containment, while the bar chart communicates
precise comparison. A single live reader is used only for Part C's descriptive pie-versus-bar
ranking and cannot support population claims. The pie was always shown
before the bar, so practice/order effects cannot be ruled out; this is
reported as a limitation rather than hidden. Window sensitivity also
remains visible: across 12 month starts and five windows, 34 slopes were
rising and 26 falling. The 7-day choice is therefore a declared analytical
decision, not a cherry-picked window; alternate windows are retained for
review and no result is selected only because it improves the narrative.
"""
        fig.text(.06, .91, text, fontsize=9.2, va="top", linespacing=1.28, wrap=True)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    print("Saved", ROOT / "partE_justification.pdf")


if __name__ == "__main__":
    main()
