"""
Week 8, Task C — the EDA figure set: four figures, four questions.

partC_1.png DISTRIBUTION  crp_mgl histogram + box (what each hides), with
                          diagnosis prevalence by age band for comparison
partC_2.png RELATIONSHIP  activity vs cholesterol: pooled +0.25, within-group
                          -0.74 — the reversal, drawn
partC_3.png CORRELATION   heatmap of the 24 core columns (derived twins out)
partC_4.png MAP           diagnosed per 100 screened by district (normalised)

Reads clean/ only. Correlations are pairwise-complete on un-imputed cleaned
data. Seed: none (no randomness).
Student: Muhammad Junaid, 109, BSAI 7B.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import edalib
import geolib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
vizlib.style_defaults()

CORE24 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
          "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
          "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
          "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
          "potassium_mmol"]
URB_COLOURS = {"Urban": "#0072B2", "Peri-urban": "#D55E00", "Rural": "#009E73"}
for _a, _b in zip(URB_COLOURS.values(),
                  vizlib.simulate_cvd(list(URB_COLOURS.values()), "deutan")):
    print(f"cvd_report: {_a} -> {_b}")
_worst = vizlib.worst_pair(list(URB_COLOURS.values()), kind="deutan")
print(f"worst simulated pair (urban_rural): {_worst} (Delta-E {_worst[4]:.2f} >= 6, "
      f"with direct group labels as the second channel)")
assert _worst[4] >= 6

CHECKS: list[tuple[str, bool]] = []


def check(label, got, expected, tol=0.0):
    if isinstance(expected, (int, float)) and isinstance(got, (int, float, np.integer, np.floating)):
        ok = abs(float(got) - float(expected)) <= tol
    else:
        ok = got == expected
    CHECKS.append((label, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:<60} got {got!r} expected {expected!r}")
    return ok


clean = pd.read_csv(os.path.join(HERE, "clean", "screening_panel_clean.csv"),
                    low_memory=False)
dist = pd.read_csv(os.path.join(HERE, "clean", "district_health_clean.csv"))

# ------------------------------------------------------------ C1 distribution
crp = clean["crp_mgl"].dropna()
fences = edalib.outlier_fences(crp)
print(f"outlier_fences(crp): {fences}")
check("crp skew", float(crp.skew()), 3.36, tol=0.02)
check("crp IQR-flagged", fences["iqr_flagged"], 520)
check("crp z-flagged", fences["z_flagged"], 161)
check("crp both fences", fences["both"], 161)
check("crp IQR only", fences["iqr_only"], 359)
check("crp z only", fences["z_only"], 0)
check("r(diagnosis, meds_dispensed)", float(clean["diagnosis"].corr(clean["meds_dispensed"])),
      0.9204, tol=0.001)
check("r(diagnosis, questionnaire_arm)", float(clean["diagnosis"].corr(clean["questionnaire_arm"])),
      -0.0008, tol=0.001)

prev = (clean.groupby("age_band")["diagnosis"].agg(["size", "mean"])
        .reindex(["18-29", "30-44", "45-59", "60+"]))
print("prevalence by age_band (clean):\n", prev.round(4).to_string())
check("prev n 18-29", int(prev.loc["18-29", "size"]), 1530)
check("prev rate 60+", float(prev.loc["60+", "mean"]), 0.4352, tol=0.0005)

fig = plt.figure(figsize=(11.5, 6.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.55, wspace=0.28)
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(crp, bins=36, color="#0072B2", edgecolor="white", linewidth=0.3)
for xv, lab, col, dx, dy in [(fences["iqr_fence"][1], "IQR fence", "#D55E00", -34, 0.88),
                             (fences["z_fence"][1], "z=3 fence", "#009E73", 6, 0.70)]:
    ax1.axvline(xv, color=col, lw=1.8, ls="--")
    ax1.text(xv + dx / 10, ax1.get_ylim()[1] * dy, f"{lab}\n{xv:.1f}", fontsize=8.5, color=col,
             bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))
ax1.set_title("CRP histogram (36 bins): a tail with a spike at zero,\n"
              "not a bell — bin 1 hides the shape of 520 flagged rows",
              loc="left", fontsize=11, fontweight="bold")
ax1.set_xlabel("crp_mgl (mg/L) — note the axis runs to the maximum, 43.2")
ax1.set_ylabel("patients")

ax2 = fig.add_subplot(gs[0, 1])
ax2.boxplot([crp], vert=False, patch_artist=True,
            boxprops=dict(facecolor="#BFD9EA", color="#0072B2"),
            flierprops=dict(marker="o", ms=2.2, color="#888888"))
_lo, _hi = fences["iqr_fence"]
ax2.scatter([_hi], [1.22], marker="|", s=420, color="#D55E00", lw=2.5)
ax2.text(_hi + 0.4, 1.30, f"IQR upper fence {_hi:.1f}", fontsize=8.5, color="#D55E00")
ax2.set_yticks([])
ax2.set_xlabel("crp_mgl (mg/L), same data as a box plot")
ax2.set_title("The same column as a box plot: the box hides everything\n"
              "that is not a quartile (520 points beyond the IQR fence)",
              loc="left", fontsize=11, fontweight="bold")
ax2.set_ylim(0.55, 1.45)

ax3 = fig.add_subplot(gs[1, :])
bars = ax3.bar(prev.index.astype(str), prev["mean"].values * 100,
               color="#009E73", edgecolor="white", width=0.55)
for bar, (_, row) in zip(bars, prev.iterrows()):
    ax3.text(bar.get_x() + bar.get_width() / 2, row["mean"] * 100 + 0.7,
             f"{row['mean'] * 100:.2f}%\n(n={int(row['size']):,})", ha="center", fontsize=9)
ax3.set_ylabel("diagnosis prevalence (%)")
ax3.set_xlabel("age_band as filed by the clinic (disagrees with age_years on 159 rows; n = 9,000 cleaned patients)")
ax3.set_ylim(0, 50)
ax3.set_title("For comparison — prevalence triples across age bands (12.75% at 18-29 to "
              "43.52% at 60+):\ncalibration in this file — r(diagnosis, meds_dispensed) = +0.9204 "
              "(an 'after' column) against r(diagnosis, questionnaire_arm) = -0.0008 (randomised)",
              loc="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.01,
         "Decision supported: flag CRP by the IQR fence (520 rows) not the z rule (161) — they agree on only 161 rows, "
         "because the z fences are inflated by the tail itself; and invite screening by age band, where yield is measured, not assumed.  "
         "Histogram hides bin width; box hides everything but quartiles — both drawn so neither hides alone.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"])
fig.subplots_adjust(bottom=0.14, top=0.90)
out1 = vizlib.save_fig(fig, os.path.join(HERE, "partC_1.png"),
                       note="Source: screening_panel.csv via partA_process.py "
                            "(clean/screening_panel_clean.csv). Synthetic CDB601220 Week 8 data.")
plt.close(fig)
print(f"wrote partC_1.png")

# ------------------------------------------------------------ C2 relationship
pv = edalib.pooled_vs_within(clean, "activity_score", "chol_total_mgdl", "urban_rural")
print(f"\npooled_vs_within: pooled {pv['pooled_r']:+.4f}, within {pv['within_r_weighted']:+.4f}, "
      f"reversal={pv['reversal']}, n={pv['n']}")
print(pv["groups"].to_string(index=False))
check("pooled r activity-chol", pv["pooled_r"], 0.2518, tol=0.001)
check("within weighted r", pv["within_r_weighted"], -0.7397, tol=0.002)
check("reversal flagged", pv["reversal"], True)
check("reversal n (activity non-blank)", pv["n"], 8570)
for grp, exp in [("Urban", -0.7264), ("Peri-urban", -0.7510), ("Rural", -0.7419)]:
    got = float(pv["groups"].set_index("urban_rural").loc[grp, "r"])
    check(f"within r {grp}", got, exp, tol=0.002)

d2 = clean.dropna(subset=["activity_score", "chol_total_mgdl"]).copy()
fig, ax = plt.subplots(figsize=(10.5, 5.8))
for grp in ["Urban", "Peri-urban", "Rural"]:
    g = d2[d2["urban_rural"] == grp]
    r_g = float(pv["groups"].set_index("urban_rural").loc[grp, "r"])
    ax.scatter(g["activity_score"], g["chol_total_mgdl"], s=7, alpha=0.32,
               color=URB_COLOURS[grp], edgecolor="none",
               label=f"{grp} (n={len(g):,}, r={r_g:+.2f})")
    b1, b0 = np.polyfit(g["activity_score"], g["chol_total_mgdl"], 1)
    xs = np.array([g["activity_score"].min(), g["activity_score"].max()])
    ax.plot(xs, b0 + b1 * xs, color=URB_COLOURS[grp], lw=2.2)
bp, b0p = np.polyfit(d2["activity_score"], d2["chol_total_mgdl"], 1)
xs = np.array([d2["activity_score"].min(), d2["activity_score"].max()])
ax.plot(xs, b0p + bp * xs, color="black", lw=2.6, ls="--",
        label=f"Pooled (n={len(d2):,}, r={pv['pooled_r']:+.2f})")
ax.set_title(f"Activity and cholesterol: pooled r = {pv['pooled_r']:+.2f}, but inside every "
             f"residence group\nr = -0.73 to -0.75 — the pooled line measures urban_rural, "
             f"not activity (n = {len(d2):,}; 430 activity blanks excluded)",
             loc="left", fontsize=12, fontweight="bold")
ax.set_xlabel("activity_score (0-100, self-reported)")
ax.set_ylabel("chol_total_mgdl (mg/dL)")
ax.legend(title="group (colour + label; one fit per group, pooled dashed)", frameon=False, fontsize=9)
fig.text(0.07, 0.065,
         "Decision supported: do NOT rewrite the leaflet on the pooled +0.25 — within every group more activity goes with "
         "lower cholesterol (weighted within r = -0.74).\n"
         "The memo's claim reverses because urban_rural shifts both variables between groups. Week 7's aggregate reversal, "
         "as a correlation. Rows: 8,570 of 9,000 cleaned (430 activity_score blanks, stated).",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.20, top=0.86)
out2 = vizlib.save_fig(fig, os.path.join(HERE, "partC_2.png"),
                       note="Source: screening_panel.csv via partA_process.py "
                            "(clean/screening_panel_clean.csv), un-imputed. "
                            "Synthetic CDB601220 Week 8 data.")
plt.close(fig)
print("wrote partC_2.png")

# ------------------------------------------------------------ C3 correlation
corr = clean[CORE24].corr(min_periods=20)
cmap = LinearSegmentedColormap.from_list("blue_orange", ["#0072B2", "#F2F2F2", "#D55E00"])
for _a, _b in zip(["#0072B2", "#D55E00"], vizlib.simulate_cvd(["#0072B2", "#D55E00"], "deutan")):
    print(f"cvd_report heatmap endpoint: {_a} -> {_b}")
fig, ax = plt.subplots(figsize=(11.5, 9.2))
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
labels = CORE24  # full column names, rotated — no abbreviation invention
ax.set_xticks(range(len(CORE24)), labels, rotation=45, ha="left", fontsize=7.5)
ax.set_yticks(range(len(CORE24)), labels, fontsize=7.5)
for i in range(len(CORE24)):
    for j in range(len(CORE24)):
        v = corr.values[i, j]
        if i != j and abs(v) >= 0.80:
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.55 else vizlib.PALETTE["ink"],
                    fontweight="bold")
ax.set_title("24 core columns, 276 pairs: only the labelled cells pass |r| = 0.80 on cleaned,\n"
             "un-imputed data — the derived twins are not on this heatmap (see caption)",
             loc="left", fontsize=12, fontweight="bold")
fig.colorbar(im, ax=ax, shrink=0.82, label="Pearson r (pairwise-complete, un-imputed)")
fig.text(0.01, 0.235,
         "Decision supported: treat glucose/cholesterol/BP blocks as measured structure to model jointly — and never "
         "quote a derived pair as two measurements agreeing.\n"
         "Excluded by decision: glucose_mmol (= glucose_mgdl/18.0182, r = 0.999999 with its parent), ldl_calc_mgdl "
         "(Friedewald: chol - hdl - trig/5), egfr (computed from creatinine/age/sex). On all 31 numeric columns the "
         ">0.95 pair count is 2 and >0.80 is 5 (Task A); the three strongest core pairs are labelled. Blue-orange "
         "diverging palette (CVD-checked endpoints in the script log), values printed so colour is never the only channel.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.30, top=0.90, left=0.11, right=0.90)
out3 = vizlib.save_fig(fig, os.path.join(HERE, "partC_3.png"),
                       note="Source: screening_panel.csv via partA_process.py "
                            "(clean/screening_panel_clean.csv). Synthetic "
                            "CDB601220 Week 8 data.")
plt.close(fig)
print("wrote partC_3.png")

# ------------------------------------------------------------ C4 map
dist = dist.copy()
dist["pos_rate"] = dist["diagnosed"] / dist["screened"] * 100
pooled_rate = dist["diagnosed"].sum() / dist["screened"].sum() * 100
r_count = float(dist["diagnosed"].corr(dist["population"]))
r_rate = float(dist["pos_rate"].corr(dist["population"]))
top_count = dist.nlargest(3, "diagnosed")["code"].tolist()
top_rate = dist.nlargest(3, "pos_rate")["code"].tolist()
print(f"\nscreened {dist['screened'].sum():,} diagnosed {dist['diagnosed'].sum():,} "
      f"pooled {pooled_rate:.2f}% range {dist['pos_rate'].min():.2f}-{dist['pos_rate'].max():.2f}")
print(f"r(diagnosed,pop)={r_count:+.4f} r(rate,pop)={r_rate:+.4f} topCount={top_count} topRate={top_rate}")
check("screened total", int(dist["screened"].sum()), 2953788, tol=1)
check("diagnosed total", int(dist["diagnosed"].sum()), 766027, tol=1)
check("pooled positive rate %", float(pooled_rate), 25.93, tol=0.01)
check("district rate min %", float(dist["pos_rate"].min()), 18.40, tol=0.02)
check("district rate max %", float(dist["pos_rate"].max()), 35.16, tol=0.02)
check("r(diagnosed, population)", r_count, 0.9766, tol=0.001)
check("r(rate, population)", r_rate, -0.0592, tol=0.002)
check("top3 by diagnosed count", top_count, ["D17", "D09", "D24"])
check("top3 by positive rate", top_rate, ["D04", "D07", "D01"])
check("districts on both lists", len(set(top_count) & set(top_rate)), 0)

feats = geolib.read_geojson(os.path.join(HERE, "data", "regions.geojson"))
rates = dict(zip(dist["code"], dist["pos_rate"]))
fig, ax = plt.subplots(figsize=(8.2, 7.4))
edges = geolib.choropleth(
    ax, feats, rates, scheme="natural", k=5, cmap="Blues", projection="equal_area",
    legend_title="diagnosed per 100 screened\n(programme totals, whole drive)",
    fmt="{:.1f}", legend_loc="upper left", legend_anchor=(1.01, 1.0))
_lat_ts = float(np.mean([lat for f in feats for _lon, lat in f["ring"]]))
_by_code = {f["code"]: f for f in feats}
for _code in top_rate:
    _lon, _lat = geolib.representative_point(_by_code[_code]["ring"])
    _x, _y = geolib.equal_area_xy([_lon], [_lat], lat_ts=_lat_ts)
    ax.text(float(_x[0]), float(_y[0]), _code, ha="center", va="center",
            fontsize=10, fontweight="bold", color="#10243E",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.2))
mean_of_rates = float(dist["pos_rate"].mean())
ax.set_title("Where screening found disease: D04, D07 and D01 lead on diagnosed\n"
             f"per 100 screened (pooled {pooled_rate:.2f}%; 5 Jenks classes; top-3 labelled)",
             loc="left", fontsize=12, fontweight="bold")
fig.text(0.02, 0.03,
         "Decision supported: site the next six clinics by diagnosed per 100 screened — shortlist D04, D07, D01 (labelled) — "
         "not by raw diagnosed counts.\n"
         "Counterfactual: a count map (r(diagnosed, population) = +0.977) points at D17, D09, D24 — the three largest "
         "districts, none of them in the rate top 3 (overlap 0).\n"
         f"Denominator named: diagnosed/screened programme totals over the whole drive. Pooled rate {pooled_rate:.2f}% is the "
         f"ratio of sums; the mean of the 24 district rates is {mean_of_rates:.2f}% — not the same number, and not used. "
         "Equal-area, breaks in legend.",
         fontsize=8.5, color=vizlib.PALETTE["ink_soft"], va="top")
fig.subplots_adjust(bottom=0.20, top=0.88, left=0.04, right=0.70)
out4 = vizlib.save_fig(fig, os.path.join(HERE, "partC_4.png"),
                       note="Source: district_health.csv via partA_process.py "
                            "(clean/district_health_clean.csv); boundaries "
                            "data/regions.geojson. Synthetic CDB601220 Week 8 data.")
plt.close(fig)
print(f"wrote partC_4.png; Jenks edges {[round(float(e),1) for e in edges]}")

n_pass = sum(1 for _, ok in CHECKS if ok)
print(f"\nCHECKPOINTS: {n_pass}/{len(CHECKS)} PASS")
sys.exit(0 if n_pass == len(CHECKS) else 1)
