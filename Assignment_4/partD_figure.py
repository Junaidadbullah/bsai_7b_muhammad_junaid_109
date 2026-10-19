from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tslib import audit_index, rollup_other, treemap

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def main():
    raw = pd.read_csv(DATA / "sessions_hourly.csv")
    raw["ts"] = raw.ts.map(
        lambda value: pd.to_datetime(
            value, dayfirst="/" in value, format="%d/%m/%Y %H:%M" if "/" in value else "%Y-%m-%d %H:%M:%S"
        )
    )
    raw_device_variants = int(raw.device.nunique())
    raw["device"] = raw.device.str.strip().str.lower()
    raw["sessions"] = raw.sessions.where(raw.sessions.ge(0))
    before = len(raw)
    duplicate_count = int(raw.ts.duplicated().sum())
    d = raw.drop_duplicates("ts").dropna(subset=["ts"]).set_index("ts").sort_index()
    negative_sessions = int(d.sessions.isna().sum())
    hourly_audit = audit_index(d, "h")
    final_month = d.index.max().to_period("M")
    final_month_days = int(d.index[d.index.to_period("M") == final_month].normalize().nunique())
    daily = d.sessions.resample("D").sum(min_count=1)
    valid_hours = d.sessions.notna().resample("D").sum()
    incomplete_days = int((valid_hours.ne(24)).sum())
    no_valid_days = int(valid_hours.eq(0).sum())
    complete_daily = daily.where(valid_hours.eq(24)).reindex(
        pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    )
    cat = pd.read_csv(DATA / "revenue_catalogue.csv")
    duplicate_sku_count = int(cat.sku.duplicated().sum())
    cat = cat.drop_duplicates("sku", keep="first")
    negative_count = int((cat.net_revenue_pkr_m < 0).sum())
    negative_value = float(cat.loc[cat.net_revenue_pkr_m < 0, "net_revenue_pkr_m"].sum())
    cat["net_revenue_pkr_m"] = cat.net_revenue_pkr_m.clip(lower=0)
    sub = cat.groupby(["category", "subcategory"], as_index=False).net_revenue_pkr_m.sum()
    sub_total = sub.groupby("subcategory").net_revenue_pkr_m.sum().sort_values(ascending=False)
    rolled, other_note = rollup_other(sub_total, min_share_pct=1.0)
    print("RAW ROWS:", before, "DUPLICATE TIMESTAMPS:", duplicate_count,
          "DUPLICATE SKUS:", duplicate_sku_count,
          "NEGATIVE CATALOGUE ROWS:", negative_count)
    print("HOURLY AUDIT:", hourly_audit)
    print("OTHER:", other_note)
    print("INCOMPLETE DAYS:", incomplete_days, "NO-VALID-HOUR DAYS:", no_valid_days)
    print("PARTIAL TAIL:", final_month, f"{final_month_days} observed days; final month is retained and labelled")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    a, b, c, e = axes.flat
    a.plot(complete_daily.index, complete_daily, color="#b8b8b8", lw=.7, label="Complete-day raw sum")
    a.plot(complete_daily.rolling(7, min_periods=7).mean(), color="#0072B2", lw=2, label="7-day mean of complete days")
    a.set(title="Weekly rhythm: complete days only, 7-day mean", xlabel="Date", ylabel="Sessions per complete day (sum)")
    a.text(
        0.01, 0.02,
        f"Coverage: {incomplete_days} incomplete days excluded "
        f"({no_valid_days} with no valid hours); gaps are not zero-filled",
        transform=a.transAxes, fontsize=8, va="bottom",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.75"},
    )
    a.legend()
    heat = d.assign(day=d.index.day_name(), hour=d.index.hour).pivot_table(index="day", columns="hour", values="sessions", aggfunc="mean")
    heat = heat.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    sns.heatmap(heat, cmap="Blues", ax=b, cbar_kws={"label": "Mean sessions per hour"})
    b.set(title="Traffic rhythm differs by weekday and hour", xlabel="Hour of day", ylabel="Day of week")
    parent_totals = sub.groupby("category").net_revenue_pkr_m.sum()
    sub_plot = rolled.rename_axis("subcategory").reset_index(name="net_revenue_pkr_m")
    parent_lookup = sub.drop_duplicates("subcategory").set_index("subcategory").category
    parent_colors = {
        "Mobile": "#0072B2",
        "Computing": "#D55E00",
        "Audio & Imaging": "#009E73",
        "Lifestyle": "#CC79A7",
        "Other": "#999999",
    }
    colors = [parent_colors.get(parent_lookup.get(x, "Other"), parent_colors["Other"]) for x in sub_plot.subcategory]
    treemap(c, sub_plot.net_revenue_pkr_m, labels=list(sub_plot.subcategory), values=list(sub_plot.net_revenue_pkr_m), colors=colors)
    c.set_title("Treemap shows where catalogue revenue mass sits")
    c.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=colour, label=parent)
            for parent, colour in parent_colors.items()
            if parent != "Other" or "Other" in set(parent_lookup.reindex(sub_plot.subcategory).fillna("Other"))
        ],
        title="Parent category", loc="lower left", bbox_to_anchor=(0, -0.02),
        fontsize=7, title_fontsize=8, frameon=False
    )
    bar = sub_plot.sort_values("net_revenue_pkr_m")
    e.barh(bar.subcategory, bar.net_revenue_pkr_m, color="#0072B2")
    for i, value in enumerate(bar.net_revenue_pkr_m):
        e.text(value, i, f" {value:,.1f}", va="center", fontsize=8)
    e.set(title="Bars make sub-category comparisons precise", xlabel="Net revenue (PKR millions)", ylabel="Sub-category")
    for ax in axes.flat:
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("E-commerce review: weekly traffic rhythm and catalogue composition", fontsize=16)
    fig.text(
        .01, .012,
        f"Source: synthetic Week 4 data | explicit ISO/DD-MM parse | "
        f"{duplicate_count} duplicate timestamps and {duplicate_sku_count} duplicate SKU removed | "
        f"{negative_sessions} invalid session rows excluded | positive-only net revenue; "
        f"{negative_count} negative catalogue rows ({negative_value:,.1f} PKR m) disclosed | "
        f"{other_note} | final month {final_month}: {final_month_days} observed days (partial)",
        fontsize=7.5, wrap=True,
    )
    fig.tight_layout(rect=[0, .045, 1, .96])
    fig.savefig(ROOT / "partD_figure.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
