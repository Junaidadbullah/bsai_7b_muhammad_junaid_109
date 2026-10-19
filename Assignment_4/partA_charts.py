from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def diagnose(case, conclusion, decoy, mechanism, redesign):
    return {"case": case, "conclusion": conclusion, "decoy": decoy,
            "mechanism": mechanism, "redesign": redesign}


def main():
    diagnoses = []

    d = pd.read_csv(DATA / "case01_orders_stringdate.csv")
    wrong = d.sort_values("month")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(wrong.month, wrong.orders, marker="o")
    ax.set(title="Orders appear to follow an annual cycle", xlabel="Month (text sort)", ylabel="Orders")
    ax.tick_params(axis="x", rotation=60)
    save(fig, "A01_wrong.png")
    honest = d.assign(date=pd.to_datetime(d.month)).sort_values("date")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(honest.date, honest.orders, marker="o")
    ax.set(title="Orders increase across the complete calendar series", xlabel="Month", ylabel="Orders")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    save(fig, "A01_honest.png")
    diagnoses.append(diagnose(1, "Orders have a repeating annual cycle.",
        "The apparent cycle is real because the file contains 24 monthly observations.", "The month strings are lexicographically sorted, so YYYY-M is not ordered by calendar month when months are not zero-padded; the wrong series has 24 points and drops of 958 and 978 at the false boundaries.",
        "Parse month as datetime and sort chronologically."))

    d = pd.read_csv(DATA / "case02_shop_closed.csv")
    x = np.arange(len(d))
    fit = np.polyfit(x, d.sales_pkr_k, 1)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x, d.sales_pkr_k)
    ax.plot(x, np.polyval(fit, x), "--")
    ax.set(title="Sales rise 22% across the observed rows", xlabel="Row number", ylabel="Sales (PKR thousands)")
    save(fig, "A02_wrong.png")
    d["date"] = pd.to_datetime(d.date)
    full = d.set_index("date").asfreq("D")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(full.index, full.sales_pkr_k, marker="o")
    ax.set(title="Sales on trading days; unrecorded days remain gaps", xlabel="Date", ylabel="Sales (PKR thousands)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig, "A02_honest.png")
    diagnoses.append(diagnose(2, "Sales grew steadily across the quarter.",
        "The trend line proves a real daily increase.", "The chart uses row number, so 21 unrecorded calendar days disappear and equal x distances do not represent equal elapsed time.",
        "Use a DatetimeIndex, reindex to the complete calendar, and show gaps; the observed endpoints are 207 and 253 (+22%) across 69 trading rows."))

    d = pd.read_csv(DATA / "case03_bandwidth_levels.csv")
    d["ts"] = pd.to_datetime(d.ts)
    daily = d.set_index("ts").concurrent_users.resample("D").sum()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(daily.index, daily)
    ax.set(title="Peak load jumps on 1 July", ylabel="Concurrent users summed per day")
    save(fig, "A03_wrong.png")
    honest = d.set_index("ts").concurrent_users.resample("D").mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(honest.index, honest)
    ax.set(title="Mean concurrent users remain comparable across days", ylabel="Concurrent users (daily mean)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.autofmt_xdate()
    save(fig, "A03_honest.png")
    diagnoses.append(diagnose(3, "Peak load rose 43% overnight.",
        "The July traffic really was higher.", "Concurrent users is a level: summing it over hours creates a quantity proportional to hours observed, not a daily load level.",
        "Use a daily mean or an explicitly chosen daily peak for a level; reserve sum for flow variables such as bytes served. The summed means are about 8,800 in June and 12,500 in July, creating the false +43% step."))

    d = pd.read_csv(DATA / "case04_intervention_lag.csv")
    d["date"] = pd.to_datetime(d.date)
    s = d.set_index("date").conversion_pct
    trailing = s.rolling(31).mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(s.index, s, color="lightgrey", label="Raw")
    ax.plot(trailing.index, trailing, label="31-day trailing mean")
    ax.axvline(pd.Timestamp("2025-09-07"), ls="--", color="tab:red")
    ax.set(title="Trailing smoothing places the turning point on 7 September", ylabel="Conversion (%)")
    ax.legend()
    save(fig, "A04_wrong.png")
    centred = s.rolling(31, center=True).mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(s.index, s, color="lightgrey", label="Raw")
    ax.plot(centred.index, centred, label="31-day centred mean")
    ax.set(title="Centred smoothing locates the intervention response", ylabel="Conversion (%)")
    ax.legend()
    save(fig, "A04_honest.png")
    diagnoses.append(diagnose(4, "The checkout flow began working on 7 September.",
        "The raw series is too noisy to use.", "A trailing mean includes the previous 30 days, so its turning point is delayed by roughly half a window relative to a centred estimate.",
        "Keep the raw series, state the window, and use a centred mean for retrospective diagnosis or a trailing mean for live monitoring; the supplied 31-day trailing minimum is 2025-09-07."))

    d = pd.read_csv(DATA / "case05_revenue_window.csv")
    d["month"] = pd.to_datetime(d.month)
    sample = d[d.month.between("2025-05-01", "2025-11-01")]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(sample.month, sample.revenue_pkr_m, marker="o")
    ax.set(title="Revenue falls across the selected seven months", ylabel="Revenue (PKR millions)")
    save(fig, "A05_wrong.png")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(d.month, d.revenue_pkr_m, marker="o")
    ax.set(title="Full revenue history shows seasonal variation", ylabel="Revenue (PKR millions)")
    save(fig, "A05_honest.png")
    diagnoses.append(diagnose(5, "Revenue has fallen for six straight months.",
        "The y-axis is truncated.", "The axis starts at zero; the claim is produced by selecting a seasonal seven-month window rather than showing the full 36-month context.",
        "Show the full series and identify the chosen reporting window explicitly; the selected seven points run 158.8 to 92.2 (-41.9%)."))

    d = pd.read_csv(DATA / "case06_monthly_partial.csv")
    d["date"] = pd.to_datetime(d.date)
    monthly = d.set_index("date").orders.resample("MS").sum()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(monthly.index, monthly.values, width=20)
    ax.set(title="October orders collapse", ylabel="Orders (monthly sum)")
    save(fig, "A06_wrong.png")
    complete = d[d.date < d.date.max().to_period("M").start_time]
    full = complete.set_index("date").orders.resample("MS").sum()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(full.index, full.values, width=20)
    ax.set(title="Complete months show October is partial", ylabel="Orders (complete monthly sum)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig, "A06_honest.png")
    diagnoses.append(diagnose(6, "Orders collapsed in October.",
        "October is simply a low month.", "October is an incomplete final period: its total is based on fewer observed days than September.",
        "Mark or exclude the partial final month and report its observed coverage; September totals 10,805 versus October's partial 4,041 (37%)."))

    d = pd.read_csv(DATA / "case07_stacked_products.csv")
    d["month"] = pd.to_datetime(d.month)
    cols = ["product_a", "product_b", "product_c", "product_d"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.stackplot(d.month, [d[c] for c in cols], labels=cols)
    ax.set(title="Product D appears erratic in a stacked area", ylabel="Revenue (PKR millions)")
    ax.legend(ncol=4)
    save(fig, "A07_wrong.png")
    fig, ax = plt.subplots(figsize=(7, 3))
    for c in cols:
        ax.plot(d.month, d[c], label=c)
    ax.set(title="Individual product series reveal the source of variation", ylabel="Revenue (PKR millions)")
    ax.legend(ncol=4)
    save(fig, "A07_honest.png")
    diagnoses.append(diagnose(7, "Product D has become erratic.",
        "The total envelope is also erratic.", "Stacking gives every upper series a moving baseline, so changes in lower products alter the apparent vertical movement of Product D.",
        "Unstack the series or facet each product on a shared scale; the total envelope ranges only about 548–709 while the moving baseline changes."))

    d = pd.read_csv(DATA / "case08_channel_attrib.csv")
    flags = [c for c in d if c.startswith("touch_")]
    shares = d[flags].mean().mul(100)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(shares, labels=shares.index)
    ax.set_title("Paid search appears to drive 43% of customers")
    save(fig, "A08_wrong.png")
    incidence = d[flags].mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(incidence.index, incidence)
    ax.set(title="Overlapping channel incidence exceeds 100% in total", xlabel="Customers touched (%)")
    save(fig, "A08_honest.png")
    diagnoses.append(diagnose(8, "Paid search drives 43% of customers.",
        "The pie has too many slices.", "Touch flags are non-exclusive: customers can have multiple True channels, so the four shares sum above 100%.",
        "Use a bar chart for overlapping attribution, or obtain event-order data before claiming first-touch attribution; the four shares sum to more than 100% because customers can have multiple touches."))

    d = pd.read_csv(DATA / "case09_premium_share.csv")
    d["share"] = d.premium_revenue_pkr_m / d.total_revenue_pkr_m * 100
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(d.quarter, d.share, marker="o")
    ax.set(title="Premium is now 38% of revenue", ylabel="Premium share (%)")
    save(fig, "A09_wrong.png")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(d.quarter, d.total_revenue_pkr_m, marker="o", label="Total")
    ax.plot(d.quarter, d.premium_revenue_pkr_m, marker="o", label="Premium")
    ax.set(title="Premium share rises while total revenue changes", ylabel="Revenue (PKR millions)")
    ax.legend()
    save(fig, "A09_honest.png")
    diagnoses.append(diagnose(9, "Premium is a record share of revenue.",
        "A higher share means premium revenue is also at a record.", "A proportion can rise while its numerator or the total falls; the denominator trend is omitted.",
        "Plot numerator and denominator together, then report the share as a secondary metric; the share rises 24%→38% while total revenue falls 1,000→600 PKR m."))

    with PdfPages(ROOT / "partA_diagnosis.pdf") as pdf:
        for item in diagnoses:
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.07, 0.94, f"Case {item['case']}", fontsize=18, weight="bold")
            wrong_path = FIGURES / f"A{item['case']:02d}_wrong.png"
            honest_path = FIGURES / f"A{item['case']:02d}_honest.png"
            for position, path, title in (
                ([0.07, 0.53, 0.41, 0.29], wrong_path, "Original / misleading chart"),
                ([0.52, 0.53, 0.41, 0.29], honest_path, "Honest redesign"),
            ):
                image_ax = fig.add_axes(position)
                image_ax.imshow(plt.imread(path))
                image_ax.set_title(title, fontsize=10, pad=4)
                image_ax.axis("off")
            y = 0.47
            for label in ("conclusion", "decoy", "mechanism", "redesign"):
                fig.text(0.07, y, label.title(), fontsize=12, weight="bold")
                fig.text(0.07, y - 0.027, item[label], fontsize=8.8, wrap=True, va="top")
                y -= 0.105
            fig.text(
                0.07, 0.055,
                "The embedded figures are also exported separately in "
                "figures/A##_wrong.png and figures/A##_honest.png.",
                fontsize=8,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print("Part A complete:", len(diagnoses), "cases")


if __name__ == "__main__":
    main()
