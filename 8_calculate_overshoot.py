"""
8_calculate_overshoot.py

Purpose
-------
Calculate the difference between committed emissions and the budgets

Inputs
------
data/output/4_eat_lancet_diet.csv
data/output/4_eat_lancet_relative.csv
data/output/6_iams_budgets.csv
data/output/7_committed_emissions.csv

Outputs
-------
data/output/8_budgets_and_commitments.csv
data/output/8_budget_overshoot.csv
data/plots/budget_overshoot.jpg

Method
------
1. Merge committed emissions with dietary budgets
2. Extract committed emissions by utilization band (low / baseline / high) under unmitigated and mitigated assumptions
3. Compute total budget envelopes (2025-2050)
4. Calculate annual and cumulative overshoot
5. Summarize overshoot by budget, utilization band, and mitigation status
6. Build the plot

"""


# %%
# ======================================================
# Inputs and Paramters
# ======================================================

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_rgba

ROOT = Path(__file__).resolve().parent

COMMITTED_CSV = ROOT / "data" / "output" / "7_committed_emissions.csv"
DIET_CSV      = ROOT / "data" / "output" / "4_eat_lancet_diet.csv"
REL_CSV       = ROOT / "data" / "output" / "4_eat_lancet_relative.csv"
IAM_CSV       = ROOT / "data" / "output" / "6_iams_budgets.csv"

OUTPUT_CSV      = ROOT / "data" / "output" / "8_budget_overshoot.csv"
OUTPUT_CSV_ALL  = ROOT / "data" / "output" / "8_budgets_and_commitments.csv"
OUTPUT_PLOT     = ROOT / "plots" / "budget_overshoot.jpg"

START_YEAR = 2025
END_YEAR   = 2050

# %%
# ======================================================
# 1. Load and harmonise inputs
# ======================================================
timeline = pd.read_csv(COMMITTED_CSV)
timeline = timeline.rename(columns={"year": "year"})
timeline["year"] = pd.to_numeric(timeline["year"], errors="coerce").astype(int)

diet = (
    pd.read_csv(DIET_CSV)
      .rename(columns={"Year": "year"})
      .set_index("year")[["EL-D_Unmitigated_Budget"]]
      .rename(columns={"EL-D_Unmitigated_Budget": "EL-D_Budget"})
      .reset_index()
)

rel = (
    pd.read_csv(REL_CSV)
      .rename(columns={"Year": "year"})
      .set_index("year")[["EL-R_budget"]]
      .reset_index()
)

iam = pd.read_csv(IAM_CSV)
iam["year"] = pd.to_numeric(iam["Year"], errors="coerce").astype(int)

updated = (
    timeline
      .merge(diet, on="year", how="left")
      .merge(rel, on="year", how="left")
      .merge(iam, on="year", how="left")
)

updated = updated.loc[updated["year"].between(START_YEAR, END_YEAR)].reset_index(drop=True)
updated.to_csv(OUTPUT_CSV_ALL)

# %%
# ------------------------------
# 2. Band array frame (NOTEBOOK behaviour)
# ------------------------------
years = np.arange(START_YEAR, END_YEAR + 1)

df = (
    updated
      .set_index("year")
      .reindex(years)
)

n = len(df)

# %%
# ======================================================
# 3. Declare budgets and emissions series
# ======================================================

BUDGET_COLS = {
    "EL_diets":   "EL-D_Budget",
    "EL_relative":"EL-R_budget",
    "MESSAGEix":  "MESSAGEix_Budget",
    "REMIND":     "REMIND_Budget",
    "AIMCGE":     "AIMCGE_Budget",
    "IMAGE_LI":   "IMAGE_LI_Budget",
    "IMAGE_nonLI":"IMAGE_nonLI_Budget",
}

BANDS_UNMIT = {
    "low":  "MtCo2e_unmitigated_low_85pct",
    "mid":  "MtCo2e_unmitigated_baseline_92pct",
    "high": "MtCo2e_unmitigated_high_105pct",
}

BANDS_MIT = {
    "low":  "MtCo2e_mitigated_low_85pct",
    "mid":  "MtCo2e_mitigated_baseline_92pct",
    "high": "MtCo2e_mitigated_high_105pct",
}

# %%
# ------------------------------
# 4. Raw arrays (exactly as notebook)
# ------------------------------
bands_unmit = {
    k: df[v].astype(float).values
    for k, v in BANDS_UNMIT.items()
}

bands_mit = {
    k: df[v].astype(float).values
    for k, v in BANDS_MIT.items()
}

budget_arrays = {
    k: updated[v].astype(float).values
    for k, v in BUDGET_COLS.items()
}

budget_sums = {
    k: float(arr.sum())
    for k, arr in budget_arrays.items()
}


# %%
# ------------------------------
# 5. Overshoot loop
# ------------------------------
summary_rows = []

def pct(x, y):
    return x / y if y != 0 else np.nan

for mitigation, bands in [
    ("unmitigated", bands_unmit),
    ("mitigated",   bands_mit),
]:
    for budget_name, budget_arr in budget_arrays.items():

        budget_sum = budget_sums[budget_name]

        for band_name, band_arr in bands.items():

            band_sum = float(band_arr.sum())

            diff = band_arr - budget_arr
            overshoot = np.maximum(diff, 0.0)
            undershoot = np.maximum(-diff, 0.0)

            overshoot_total = float(overshoot.sum())
            undershoot_total = float(undershoot.sum())

            summary_rows.append({
                "budget": budget_name,
                "mitigation": mitigation,
                "band": band_name,

                "budget_sum_Mt": budget_sum,
                "band_sum_Mt": band_sum,

                "overshoot_total_Mt": overshoot_total,
                "undershoot_total_Mt": undershoot_total,

                "overshoot_pct_of_budget": pct(overshoot_total, budget_sum),
                "undershoot_pct_of_budget": pct(undershoot_total, budget_sum),
                "overshoot_pct_of_band": pct(overshoot_total, band_sum),
                "undershoot_pct_of_band": pct(undershoot_total, band_sum),
            })

summary = pd.DataFrame(summary_rows)

# %%
# ------------------------------
# 6. Final wide summary table
# ------------------------------
def pivot_final(df, suffix):
    out = df.pivot(
        index=["budget", "budget_sum_Mt"],
        columns="band",
        values=[
            "band_sum_Mt",
            "overshoot_total_Mt",
            "overshoot_pct_of_budget",
        ]
    )
    out.columns = [f"{b}_{m}_{suffix}" for m, b in out.columns]
    return out.reset_index()

unmit_wide = pivot_final(
    summary[summary["mitigation"] == "unmitigated"], "unmit"
)
mit_wide = pivot_final(
    summary[summary["mitigation"] == "mitigated"], "mit"
)

df_final = unmit_wide.merge(
    mit_wide,
    on=["budget", "budget_sum_Mt"],
    how="outer"
)

bands = ["low","mid","high"]
metrics = ["band_sum_Mt","overshoot_total_Mt","overshoot_pct_of_budget"]

cols = ["budget","budget_sum_Mt"]
for b in bands:
    for m in metrics:
        cols.append(f"{b}_{m}_unmit")
    for m in metrics:
        cols.append(f"{b}_{m}_mit")

df_final = df_final[cols]

# %%
# ------------------------------
# 7. Save csv
# ------------------------------
df_final.to_csv(OUTPUT_CSV)

# %%
# ------------------------------
# 8. Build plot
# ------------------------------

df = updated.copy()

x = df["year"].values

# Mitigated envelopes
low_85  = df["MtCo2e_mitigated_low_85pct"].values
base_92 = df["MtCo2e_mitigated_baseline_92pct"].values
high_105 = df["MtCo2e_mitigated_high_105pct"].values

# Totals
mit_total = df["MtCo2e_investments_mitigated"].values
maintained_mit = df["MtCo2e_investments_maintained_mitigated"].values

PLOT_ORDER = [
    ("EAT-Lancet Diets", "EL-D_Budget"),
    ("IMAGE 3.2 (Dietary Change)", "IMAGE_LI_Budget"),
    ("MESSAGEix-GLOBIOM 1.1", "MESSAGEix_Budget"),
    ("REMIND-MAgPIE 2.1-4.3", "REMIND_Budget"),
    ("AIM/CGE 2.2", "AIMCGE_Budget"),
    ("IMAGE 3.2 (BAU Diets)", "IMAGE_nonLI_Budget"),
    ("EAT-Lancet Relative Share", "EL-R_budget"),
]

# --------------------------
# Styling
# --------------------------
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "sans-serif"]

BASE_FILL_COLORS = {
    "105": "#5D8DC5",
    "92":  "#9DC2E5",
    "85":  "#E8F0F8",
}

BASE_HATCH_FACECOLOR = "#C7E2F8"
grad_pairs = {
    "85":  ("#FDD980", "#C77520"),
    "92":  ("#E07B50", "#A84025"),
    "105": ("#C94A4A", "#7B1F1F"),
}

LINE_COLOR = "#0C264F"
BUDGET_LINE_COLOR = "#232C3D"

LINE_WIDTH = 1.0
TOTAL_LINE_WIDTH = 1.0
HATCH_LINE_WIDTH = 0.5
HATCH_EDGECOLOR = to_rgba(LINE_COLOR, 0.25)

TICK_FONTSIZE = 7

# --------------------------
# Raster setup for gradients
# --------------------------
nx = 2400
ny = 1200
ymax = 180.0

xp = np.linspace(x.min(), x.max(), nx)
yp = np.linspace(0.0, ymax, ny)
Xg, Yg = np.meshgrid(xp, yp)

# --------------------------
# Gradient helper
# --------------------------
def paint_overshoot_band(img, bottom_array, top_array, start_hex, end_hex):
    srgb = np.array(to_rgb(start_hex)).reshape(1, 1, 3)
    ergb = np.array(to_rgb(end_hex)).reshape(1, 1, 3)

    bottom_grid = np.tile(bottom_array.reshape(1, -1), (ny, 1))
    top_grid    = np.tile(top_array.reshape(1, -1), (ny, 1))

    height = np.maximum(top_grid - bottom_grid, 1.0)
    t = (Yg - bottom_grid) / height
    mask = (Yg >= bottom_grid) & (Yg <= top_grid)

    t_clip = np.clip(t, 0, 1)[..., None]
    col = srgb * (1 - t_clip) + ergb * t_clip

    img[..., :3][mask] = col[mask]
    img[..., 3][mask] = 0.7

# --------------------------
# Panel plotter
# --------------------------
def plot_panel(ax, budget_series, is_left, is_bottom):
    # Base fills
    ax.fill_between(x, high_105, base_92, color=BASE_FILL_COLORS["105"], zorder=0)
    ax.fill_between(x, base_92, low_85,  color=BASE_FILL_COLORS["92"],  zorder=0)
    ax.fill_between(x, low_85,  0,       color=BASE_FILL_COLORS["85"],  zorder=0)

    # Hatched totals
    ax.fill_between(x, 0, mit_total,
                    facecolor=BASE_HATCH_FACECOLOR,
                    hatch="//",
                    edgecolor=HATCH_EDGECOLOR,
                    linewidth=HATCH_LINE_WIDTH,
                    alpha=0.5,
                    zorder=1)

    ax.fill_between(x, 0, maintained_mit,
                    facecolor=BASE_HATCH_FACECOLOR,
                    hatch="\\\\",
                    edgecolor=HATCH_EDGECOLOR,
                    linewidth=HATCH_LINE_WIDTH,
                    alpha=0.5,
                    zorder=1)

    # Gradient overshoot
    img = np.zeros((ny, nx, 4), float)

    budget_x = np.interp(xp, x, budget_series)
    paint_overshoot_band(img, budget_x, np.interp(xp, x, high_105), *grad_pairs["105"])
    paint_overshoot_band(img, budget_x, np.interp(xp, x, base_92),  *grad_pairs["92"])
    paint_overshoot_band(img, budget_x, np.interp(xp, x, low_85),   *grad_pairs["85"])

    ax.imshow(img, origin="lower", aspect="auto",
              extent=[xp.min(), xp.max(), 0, ymax],
              interpolation="bicubic", zorder=20)

    # Lines
    ax.plot(x, high_105, color=LINE_COLOR, lw=LINE_WIDTH)
    ax.plot(x, base_92,  color=LINE_COLOR, lw=LINE_WIDTH)
    ax.plot(x, low_85,   color=LINE_COLOR, lw=LINE_WIDTH)

    ax.plot(x, mit_total,        color=LINE_COLOR, lw=TOTAL_LINE_WIDTH, ls=":")
    ax.plot(x, maintained_mit,   color=LINE_COLOR, lw=TOTAL_LINE_WIDTH, ls=":")
    ax.plot(x, budget_series,    color=BUDGET_LINE_COLOR, lw=3.0)

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, ymax)

    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.tick_params(labelleft=is_left, labelbottom=is_bottom)

# --------------------------
# Figure layout
# --------------------------
nrows, ncols = 4, 2
fig, axes = plt.subplots(nrows, ncols, figsize=(8, 2.5 * nrows), sharex=True, sharey=True)

for i, (label, col) in enumerate(PLOT_ORDER):
    r, c = divmod(i, ncols)
    ax = axes[r, c]

    plot_panel(
        ax,
        df[col].values,
        is_left=(c == 0),
        is_bottom=(r == nrows - 1 or label == "IMAGE 3.2 (BAU Diets)")
    )

    # --- Model title above each panel ---
    ax.set_title(label, fontsize=10, pad=6)

# Hide empty panel
if len(PLOT_ORDER) < nrows * ncols:
    axes[-1, -1].axis("off")

plt.tight_layout(rect=[0.02, 0.02, 0.99, 0.98])
fig.savefig(OUTPUT_PLOT, format="jpg")
plt.close()

print("Saving plot...")
# %%
