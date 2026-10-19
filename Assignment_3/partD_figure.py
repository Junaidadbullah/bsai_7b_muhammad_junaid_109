
# ============================================================
# DATA VISUALIZATION — WEEK 3
# PART D: CLINICAL REVIEW FIGURE
# Roll No: 109 | Section: BSAI 7B
# ============================================================

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. SETUP
# ============================================================

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from vizlib import PALETTE

OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 115

print("Data folder:", ROOT / "data")

# ============================================================
# 2. LOAD AND AUDIT DATA
# ============================================================

raw = pd.read_csv(ROOT / "data/vitals_10k.csv")

print("\nDATA INFORMATION")
raw.info()

print("\nDESCRIPTIVE STATISTICS")
print(raw.describe().T.to_string())

print("\nORIGINAL WARD COUNTS")
print(raw.ward.value_counts().to_string())

print("\nSAMPLE ADMISSION DATES")
print(raw.admit_date.head(20).tolist())

# ============================================================
# 3. CLEAN WARD LABELS AND ADMISSION DATES
# ============================================================

df = raw.copy()

mapping = {
    "general medicine": "General Medicine",
    "gen medicine": "General Medicine",
    "cardiology": "Cardiology",
    "cardio": "Cardiology",
    "day surgery": "Day Surgery",
    "day-surgery": "Day Surgery",
    "intensive care": "ICU",
    "icu": "ICU",
    "i.c.u": "ICU",
    "i.c.u.": "ICU"
}

key = (
    df.ward
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

df["ward_clean"] = key.map(mapping)

assert df.ward_clean.isna().sum() == 0
assert df.ward_clean.nunique() == 4

parsed = pd.Series(
    pd.NaT,
    index=df.index,
    dtype="datetime64[ns]"
)

for fmt in [
    "%Y-%m-%d",
    "%d-%b-%Y",
    "%d/%m/%Y"
]:
    candidate = pd.to_datetime(
        df.admit_date,
        format=fmt,
        errors="coerce"
    )
    parsed = parsed.fillna(candidate)

df["admit_dt"] = parsed

assert df.admit_dt.notna().all()

# ============================================================
# 4. HONEST VARIABLE-LEVEL DATA CLEANING
# ============================================================

bad_bmi = df.bmi.eq(999)

bad_hr = (
    df.heart_rate.gt(250)
    | df.heart_rate.le(0)
)

print("\nBMI DATA AUDIT")
print("Invalid BMI:", bad_bmi.sum())
print("Original mean:", round(df.bmi.mean(), 3))
print(
    "Valid mean:",
    round(df.loc[~bad_bmi, "bmi"].mean(), 3)
)

print("\nHEART-RATE DATA AUDIT")
print("Invalid HR:", bad_hr.sum())
print("Original mean:", round(df.heart_rate.mean(), 3))
print(
    "Valid mean:",
    round(df.loc[~bad_hr, "heart_rate"].mean(), 3)
)

print("HR = 0:", df.heart_rate.eq(0).sum())
print("HR > 250:", df.heart_rate.gt(250).sum())

# Preserve all patient records.
# Only invalid measurements are marked missing.

df.loc[bad_bmi, "bmi"] = np.nan
df.loc[bad_hr, "heart_rate"] = np.nan

print("\nCLEANING SUMMARY")
print("Rows retained:", len(df))
print("Missing BMI:", df.bmi.isna().sum())
print("Missing HR:", df.heart_rate.isna().sum())
print("Date range:", df.admit_dt.min(), df.admit_dt.max())
print("Readmitted fraction:", df.readmitted_30d.mean())
print("LOS range:", df.los_days.min(), df.los_days.max())

# ============================================================
# 5. BIN-WIDTH SENSITIVITY ANALYSIS
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(12, 3)
)

for ax, bins in zip(axes, [10, 22, 40]):
    ax.hist(
        df.systolic,
        bins=bins,
        color=PALETTE["series"][0],
        edgecolor="white"
    )
    ax.set_title(f"{bins} bins")
    ax.set_xlabel("Systolic (mmHg)")
    ax.set_ylabel("Patients")

fig.suptitle(
    "Sensitivity: the pattern should not depend on one bin setting"
)

fig.tight_layout()

fig.savefig(
    OUT / "D_bin_sensitivity.png",
    dpi=180,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ============================================================
# 6. CORRELATION ANALYSIS
# ============================================================

cols = [
    "age",
    "systolic",
    "diastolic",
    "heart_rate",
    "spo2",
    "bmi",
    "chol_mmol_l",
    "glucose_mmol_l",
    "los_days"
]

co = df[cols].corr()

print("\nCORRELATION MATRIX")
print(co.round(3).to_string())

print(
    "\nAge/cholesterol correlation:",
    co.loc["age", "chol_mmol_l"]
)

# MAP is excluded because it is derived from BP.
# risk_score is not pooled into this screening matrix.

# ============================================================
# 7. WIDE-TO-LONG RESHAPING
# ============================================================

wide = pd.read_csv(
    ROOT / "data/ward_los_wide.csv"
)

long = (
    wide.melt(
        var_name="ward",
        value_name="los_days"
    )
    .dropna(subset=["los_days"])
)

print("\nRESHAPING AUDIT")
print("Wide shape:", wide.shape)
print("Melted complete observations:", len(long))
print(long.groupby("ward").size().to_string())

# ============================================================
# 8. MAIN FOUR-PANEL CLINICAL FIGURE
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10.5)
)

a, b, c, h = axes.flat

# ------------------------------------------------------------
# PANEL A: SYSTOLIC BLOOD PRESSURE
# ------------------------------------------------------------

edges = np.arange(90, 205, 5)

a.hist(
    df.systolic,
    bins=edges,
    color=PALETTE["series"][0],
    edgecolor="white"
)

a.set(
    xlabel="Systolic BP (mmHg)",
    ylabel="Patients / 5 mmHg",
    title="Systolic readings suggest two groups"
)

a.text(
    .03, .94,
    f"Bin width = 5 mmHg | n = {len(df):,}",
    transform=a.transAxes,
    va="top",
    fontsize=9
)

# ------------------------------------------------------------
# PANEL B: WARD LENGTH OF STAY — IMPROVED
# ------------------------------------------------------------

order = (
    df.groupby("ward_clean")["los_days"]
    .median()
    .sort_values()
    .index.tolist()
)

sns.boxplot(
    data=df,
    x="ward_clean",
    y="los_days",
    order=order,
    ax=b,
    color=PALETTE["series"][0],
    showfliers=True,
    flierprops={
        "markersize": 1.4,
        "alpha": 0.12
    },
    medianprops={
        "color": "#D55E00",
        "linewidth": 2
    }
)

# Keep zero-day stays on the axis while clipping only the extreme tail.

valid_los = df["los_days"].dropna()

assert not valid_los.empty
assert (valid_los >= 0).all(), (
    "Unexpected negative length-of-stay values."
)

los_scale = "linear, display capped at 40 days"
los_label = "Length of stay (days; 0–40 displayed, tail annotated)"
b.set_ylim(0, 40)
b.axhline(40, color="#666666", linewidth=0.8, linestyle="--")
b.text(
    .98, .96,
    f"Display cap = 40 days\n{int((valid_los == 0).sum())} zero-day stays; "
    f"max = {valid_los.max():.0f} days",
    transform=b.transAxes,
    ha="right",
    va="top",
    fontsize=8,
    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"}
)

b.set(
    xlabel="Ward",
    ylabel=los_label,
    title="Median stay varies across wards"
)

b.tick_params(
    axis="x",
    rotation=15,
    labelsize=9
)

b.grid(
    axis="y",
    alpha=0.18
)

b.grid(
    axis="x",
    visible=False
)

print("\nWARD LENGTH-OF-STAY AUDIT")
print("Axis scale:", los_scale)
print("Minimum LOS:", valid_los.min())
print("Maximum LOS:", valid_los.max())
print("Zero LOS:", int((valid_los == 0).sum()))

print(
    df.groupby("ward_clean")["los_days"]
    .agg(["count", "median", "mean"])
    .round(2)
    .to_string()
)

# ------------------------------------------------------------
# PANEL C: AGE VS CHOLESTEROL
# ------------------------------------------------------------

sample = (
    df[["age", "chol_mmol_l"]]
    .dropna()
    .sample(
        n=2500,
        random_state=109
    )
)

c.scatter(
    sample.age,
    sample.chol_mmol_l,
    s=8,
    alpha=0.24,
    color=PALETTE["series"][0],
    rasterized=True
)

c.set(
    xlabel="Age (years)",
    ylabel="Total cholesterol (mmol/L)",
    title=(
        "Age and cholesterol associate "
        f'(r={co.loc["age", "chol_mmol_l"]:.2f})'
    )
)

c.text(
    .03, .95,
    f"Deterministic random sample: {len(sample):,} / {len(df):,}",
    transform=c.transAxes,
    va="top",
    fontsize=8
)

# ------------------------------------------------------------
# PANEL D: CORRELATION HEATMAP
# ------------------------------------------------------------

mask = np.triu(
    np.ones_like(co, dtype=bool),
    k=1
)

sns.heatmap(
    co,
    mask=mask,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7},
    square=True,
    ax=h,
    cbar_kws={"shrink": 0.65}
)

h.set_title(
    "Age–cholesterol is strongest non-BP signal",
    fontsize=11
)

# ============================================================
# 9. VISUAL FORMATTING AND SOURCE NOTES
# ============================================================

for ax in axes.flat:
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.suptitle(
    "Clinical screening: BP subgroups, skewed stays, "
    "and age-related cholesterol",
    fontsize=14,
    y=0.995
)

source_note = (
    "Source: synthetic CDB601220 Week 3 vitals_10k.csv | "
    f"{len(df):,} rows; "
    f"BMI 999→NA ({bad_bmi.sum()}); "
    f"HR ≤0 or >250→NA ({bad_hr.sum()}); "
    "0 patients dropped | "
    f"5-mmHg bins; {los_scale} LOS axis; "
    f"scatter sample {len(sample):,}; "
    "Pearson r | MAP omitted (derived)"
)

fig.text(
    0.02,
    0.01,
    source_note,
    fontsize=8,
    wrap=True
)

fig.tight_layout(
    rect=[0, 0.05, 1, 0.975]
)

figure_path = ROOT / "partD_figure.png"

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("\nSaved:", figure_path)

# ============================================================
# 10. HEART-RATE APPENDIX
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(9, 3)
)

axes[0].hist(
    raw.heart_rate,
    bins=np.arange(0, 451, 10),
    color=PALETTE["series"][0]
)

axes[1].hist(
    df.heart_rate.dropna(),
    bins=np.arange(0, 451, 10),
    color=PALETTE["series"][1]
)

axes[0].set_title(
    "Unfiltered: includes monitor faults"
)

axes[1].set_title(
    "Filtered: HR 1–250 bpm only"
)

for ax in axes:
    ax.set_xlabel("Heart rate (bpm)")
    ax.set_ylabel("Records")
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()

appendix_path = (
    OUT / "D_heart_rate_unfiltered_appendix.png"
)

fig.savefig(
    appendix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ============================================================
# 11. OUTPUT VERIFICATION
# ============================================================

assert len(df) == len(raw), (
    "Patient records were unexpectedly removed."
)

assert figure_path.exists(), (
    "Main clinical figure was not saved."
)

assert appendix_path.exists(), (
    "Heart-rate appendix was not saved."
)

print("\nPART D COMPLETED SUCCESSFULLY")
print("Main figure:", figure_path)
print("Appendix:", appendix_path)
print("Ward LOS axis:", los_scale)
