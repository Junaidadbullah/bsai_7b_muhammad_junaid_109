from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from tslib import audit_index, lag_at_turn, reindex_full, window_report

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def clean_sessions():
    d = pd.read_csv(DATA / "sessions_hourly.csv")
    d["ts"] = d.ts.map(
        lambda value: pd.to_datetime(
            value, dayfirst="/" in value, format="%d/%m/%Y %H:%M" if "/" in value else "%Y-%m-%d %H:%M:%S"
        )
    )
    d = d.drop_duplicates("ts").set_index("ts").sort_index()
    d.loc[d.sessions.lt(0), "sessions"] = np.nan
    daily = d.sessions.resample("D").sum(min_count=1)
    valid_hours = d.sessions.notna().resample("D").sum()
    complete_daily = daily.where(valid_hours.eq(24))
    return d, reindex_full(daily, "D"), reindex_full(complete_daily, "D")


def main():
    hourly, daily_raw, daily_complete = clean_sessions()
    print("INDEX AUDIT", audit_index(hourly, "h"))
    print("WINDOW REPORT")
    print(window_report(daily_raw, (7, 28, 91)).to_string(index=False))
    print("INPUT COVERAGE:", int(daily_raw.isna().sum()), "calendar days are missing before smoothing.")
    print("ACTUAL WINDOW OUTPUT LOSSES: actual_nan_outputs is 0 here because min_periods permits partial windows; it must not be read as complete coverage. The edge-period column is a hypothetical centred-window cost, not an observed data loss.")
    print("WINDOW DECISION: use 7 days because it removes the weekly cycle; 28 and 91 days remove more hypothetical centred-window edge periods and smooth longer structure.")
    spike = daily_raw.loc["2024-11-29"]
    print("BLACK FRIDAY RAW:", spike)
    centred = daily_raw.rolling(14, center=True, min_periods=7).mean()
    median = daily_raw.rolling(14, center=True, min_periods=7).median()
    ewma = daily_raw.ewm(span=14, adjust=False, min_periods=1).mean()
    print("BLACK FRIDAY SMOOTHERS:", {"mean": centred.loc["2024-11-29"], "median": median.loc["2024-11-29"], "ewma": ewma.loc["2024-11-29"]})
    print("SMOOTHER DECISION: use the centred median for a quarterly report because it resists the Black Friday spike; use a trailing EWMA for live monitoring because it updates without future observations.")
    decomp_series = daily_raw.interpolate(method="time", limit_area="inside")
    imputed_days = int(decomp_series.notna().sum() - daily_raw.notna().sum())
    print("DECOMPOSITION NOTE:", imputed_days, "internal missing daily values interpolated for regular-period decomposition only; raw gaps remain disclosed.")
    decomp = seasonal_decompose(decomp_series, model="additive", period=7)
    print("WEEKLY SEASONAL AMPLITUDE:", decomp.seasonal.max() - decomp.seasonal.min())
    print("LARGEST WEEKLY RESIDUAL:", decomp.resid.abs().idxmax())
    try:
        annual = seasonal_decompose(decomp_series, model="additive", period=365)
        annual_note = "long-cycle structure moves into seasonal; residual is reserved for unexplained departures."
    except ValueError as exc:
        annual_note = f"365-day decomposition is not identifiable from {daily_raw.dropna().size} observed days: {exc}"
    print("ANNUAL DECOMPOSITION:", annual_note)
    print("TRAILING LAG:", lag_at_turn(decomp_series, 31))
    print("LIVE DASHBOARD DECISION: show the trailing mean, label it '31-day trailing mean', and do not use a centred window that requires future data.")
    rises = falls = 0
    month_starts = daily_raw.dropna().index.to_period("M").drop_duplicates()[:12].to_timestamp()
    for start_date in month_starts:
        for window in (7, 14, 28, 56, 91):
            s = decomp_series.loc[start_date:].iloc[:window]
            if len(s) < 3:
                continue
            slope = np.polyfit(np.arange(len(s)), s.to_numpy(), 1)[0]
            rises += slope > 0
            falls += slope < 0
    print("WINDOW SENSITIVITY:", {"rising": int(rises), "falling": int(falls)})
    print("LIE FACTOR NOTE: a cherry-picked window has no neutral full-series effect denominator; report the sensitivity table instead.")


if __name__ == "__main__":
    main()
