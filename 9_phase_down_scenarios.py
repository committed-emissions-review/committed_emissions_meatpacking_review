"""
9_phase_down_scenarios.py

Purpose
-------
Explore phase-down scenarios of different plant closures

Inputs
------
data/processed/2_meatpacking_measurements_capacity.csv
data/output/3_live_investments.csv
data/output/8_budgets_and_commitments.csv
scripts/emissions_factors.py

Outputs
-------
data/output/9_plant_emissions.csv
data/plots/budget_overshoot.jpg
data/plots/percent_cuts.jpg
data/plots/capex_closure.jpg

Method
------
1. Construct plant-level U.S. cattle-processing capacity
2. Allocate plant-level throughput to cattle types compute annual mitigated/unmitigated emissions
3. Merge plant-level emissions with aggregate emissions budgets for 2025 and 2050 (dietary, relative-share, and IAM-derived).
4. Calculate the proportional reduction in total processing capacity required to meet each budget.
5. Apply uniform proportional capacity reductions across plants.
6. Summarize resulting emissions reductions, capacity cuts, and plant-level implications, and generate phase-down and comparison plots.

"""

# %%
# ======================================================
# 0. Imports & paths
# ======================================================
import sys
import math
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from textwrap import shorten
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.cm import get_cmap
from textwrap import shorten

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "scripts"))

PLANT_CSV   = ROOT / "data" / "processed" / "2_meatpacking_measurements_capacity.csv"
BUDGETS_CSV = ROOT / "data" / "output" / "8_budgets_and_commitments.csv"
CAPEX_CSV   = ROOT / "data" / "output" / "3_live_investments.csv"

OUTPUT_CSV = ROOT / "data" / "output" / "9_plant_emissions.csv"
PLANT_PLOT = ROOT / "plots" / "plant_emissions.jpg"
CUTS_PLOT  = ROOT / "plots" / "percent_cuts.jpg"
CAPEX_PLOT = ROOT / "plots" / "capex_closure.jpg"

from emissions_factors import (
    BEEF_TYPE_SHARES,
    BEEF_TYPE_EF_UNMITIGATED,
    BEEF_TYPE_EF_MITIGATED,
)

OPERATING_DAYS = 260
BAND_SIZE = 1000
Y_MAX = 8000

# %%
# ======================================================
# 1. Load plant capacity snapshot
# ======================================================
capacity = pd.read_csv(PLANT_CSV)

# One snapshot per plant: take the most recent year reported
plants = (
    capacity
      .sort_values(["establishment_id", "year"])
      .groupby("establishment_id", as_index=False)
      .last()
)

plants["annual_capacity"] = plants["capacity_daily"] * OPERATING_DAYS

# %%
# ======================================================
# 2. Allocate throughput to cattle types
# ======================================================
shares = (
    pd.DataFrame.from_dict(BEEF_TYPE_SHARES, orient="index", columns=["share"])
      .reset_index()
      .rename(columns={"index": "type"})
)

plants_types = (
    plants.assign(key=1)
          .merge(shares.assign(key=1), on="key")
          .drop("key", axis=1)
)

plants_types["annual_heads_by_type"] = (
    plants_types["annual_capacity"] * plants_types["share"]
)

# %%
# ======================================================
# 3. Compute plant-level emissions
# ======================================================
def plant_emissions(df, ef_dict):
    efs = (
        pd.DataFrame.from_dict(ef_dict, orient="index", columns=["emission_factor"])
          .reset_index()
          .rename(columns={"index": "type"})
    )

    tmp = df.merge(efs, on="type", how="left")
    tmp["emissions_t"] = tmp["annual_heads_by_type"] * tmp["emission_factor"]

    out = (
        tmp.groupby("establishment_id", as_index=False)
           .agg(
               emissions_Mt=("emissions_t", lambda x: x.sum() / 1e6),
               capacity_daily=("capacity_daily", "first"),
               annual_capacity=("annual_capacity", "first"),
               company=("company", "first"),
               name=("name", "first"),
               state=("state", "first"),
           )
    )
    return out

plants_unmit = plant_emissions(plants_types, BEEF_TYPE_EF_UNMITIGATED)
plants_mit   = plant_emissions(plants_types, BEEF_TYPE_EF_MITIGATED)

# %%
# ======================================================
# 4. Load budgets (2025 & 2050)
# ======================================================
timeline = pd.read_csv(BUDGETS_CSV)
budgets_2025 = timeline.loc[timeline["year"] == 2025].iloc[0]
budgets_2050 = timeline.loc[timeline["year"] == 2050].iloc[0]

BUDGET_COLS = [
    ("EL-D_Budget",        "Eat-Lancet Diets"),
    ("EL-R_budget",        "EAT-Lancet Relative"),
    ("MESSAGEix_Budget",   "MESSAGEix-GLOBIOM"),
    ("REMIND_Budget",      "REMIND-MAgPIE"),
    ("AIMCGE_Budget",      "AIM/CGE"),
    ("IMAGE_LI_Budget",    "IMAGE LI"),
    ("IMAGE_nonLI_Budget", "IMAGE non-LI"),
]


# %%
# ======================================================
# 5. Plant-level emissions shares (unmitigated & mitigated)
# ======================================================

def calculate_emissions_percentage(df, scenario_name):
    """
    Add column with plant's share (%) of total emissions in the given scenario.
    """
    df_out = df.copy()
    total_emissions = df_out["emissions_Mt"].sum()

    new_col = f"pct_of_total_emissions_{scenario_name}"

    if total_emissions == 0:
        df_out[new_col] = 0.0
    else:
        df_out[new_col] = (df_out["emissions_Mt"] / total_emissions) * 100

    df_out[new_col] = df_out[new_col].round(4)
    return df_out


# ---- Apply to plant inventories ----
plants_unmit_pct = calculate_emissions_percentage(
    plants_unmit,
    "unmitigated"
)

plants_mit_pct = calculate_emissions_percentage(
    plants_mit,
    "mitigated"
)


# ---- Select + rename columns (script-consistent) ----
cols_unmitigated = [
    "establishment_id",
    "company",
    "name",
    "state",
    "capacity_daily",
    "annual_capacity",
    "emissions_Mt",
    "pct_of_total_emissions_unmitigated",
]

df_u = (
    plants_unmit_pct[cols_unmitigated]
      .rename(columns={"emissions_Mt": "emissions_Mt_unmitigated"})
)

cols_mitigated = [
    "establishment_id",
    "emissions_Mt",
    "pct_of_total_emissions_mitigated",
]

df_m = (
    plants_mit_pct[cols_mitigated]
      .rename(columns={"emissions_Mt": "emissions_Mt_mitigated"})
)


# ---- Merge into final plant-level table ----
df_combined_emissions = pd.merge(
    df_u,
    df_m,
    on="establishment_id",
    how="inner"
)

df_combined_emissions = df_combined_emissions[
    [
        "establishment_id",
        "company",
        "name",
        "state",
        "capacity_daily",
        "annual_capacity",
        "emissions_Mt_unmitigated",
        "pct_of_total_emissions_unmitigated",
        "emissions_Mt_mitigated",
        "pct_of_total_emissions_mitigated",
    ]
]

df_combined_emissions.to_csv(OUTPUT_CSV)


# %%
# ======================================================
# 6. Plot: cumulative plant phase-down
# ======================================================

# ---------- Styling ----------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica Neue', 'Helvetica', 'Arial']

FIGSIZE = (10, 10)
MAX_LABEL_LEN = 30
FONT_SIZE_MIN = 7.0
FONT_SIZE_MAX = 10.0

LINE_STYLES = ['-', ':', '-.', '--', (0, (5, 5)), (0, (3, 5, 1, 5)), (0, (1, 1))]

BUDGETS = [
    ("EL-D_Budget",        "Eat-Lancet Diets", LINE_STYLES[0]),
    ("EL-R_budget",        "EAT-Lancet Relative", LINE_STYLES[1]),
    ("MESSAGEix_Budget",   "MESSAGEix-GLOBIOM", LINE_STYLES[2]),
    ("REMIND_Budget",      "REMIND-MAgPIE", LINE_STYLES[3]),
    ("AIMCGE_Budget",      "AIM/CGE", LINE_STYLES[4]),
    ("IMAGE_LI_Budget",    "IMAGE LI", LINE_STYLES[5]),
    ("IMAGE_nonLI_Budget", "IMAGE non-LI", LINE_STYLES[6]),
]

company_map = {
    'FPL Food': 'Ind.',
    'Brown Packing Co., Inc.': 'Ind.',
    'Tyson': 'Tyson',
    'American Foods Group': 'AFG',
    'Cargill': 'Cargill',
    'JBS': 'JBS',
    'Greater Omaha Packing Co., Inc.': 'Ind.',
    'Nebraska Beef Ltd.': 'Ind.',
    'National Beef Packing Co. LLC': 'National Beef',
    'STX Beef Company, LLC': 'Ind.',
    'Caviness': 'Ind.',
    'Lone Star Beef Processors': 'Ind.',
    'Central Valley Meat Co., Inc.': 'Ind.',
    'Agri Beef Co.': 'Ind.',
    'Nicholas Meat LLC': 'Ind.',
    'Creekstone Farms Premium Beef LLC': 'Ind.',
    'One World Beef Packers': 'Ind.',
    'DemKota Ranch Beef': 'Ind.',
    'Sustainable Beef': 'Ind.',
}

state_map = {
    'georgia': 'GA',
    'south_carolina': 'SC',
    'illinois': 'IL',
    'minnesota': 'MN',
    'nebraska': 'NE',
    'kansas': 'KS',
    'texas': 'TX',
    'colorado': 'CO',
    'arizona': 'AZ',
    'utah': 'UT',
    'california': 'CA',
    'washington': 'WA',
    'pennsylvania': 'PA',
    'wisconsin': 'WI',
    'michigan': 'MI',
    'iowa': 'IA',
    'south_dakota': 'SD',
    'idaho': 'ID',
    'missouri': 'MO',
}

# ---------- Label helpers ----------
def format_plant_label(company, name, state):
    raw_company = company if pd.notna(company) else name
    raw_company = raw_company or ""
    short_company = company_map.get(raw_company, raw_company)

    state_abbrev = ""
    if pd.notna(state) and str(state).strip():
        state_abbrev = state_map.get(str(state).lower(), str(state).upper())

    if short_company and state_abbrev:
        return f"{short_company}, {state_abbrev}"
    elif short_company:
        return short_company
    elif state_abbrev:
        return state_abbrev
    return ""

# ---------- Plot prep helpers ----------
def make_bins(df_u, df_m):
    caps = pd.concat([df_u["capacity_daily"], df_m["capacity_daily"]]).dropna()
    lo = BAND_SIZE * math.floor(caps.min() / BAND_SIZE)
    hi = BAND_SIZE * math.ceil(caps.max() / BAND_SIZE) + BAND_SIZE
    return np.arange(lo, hi + 1, BAND_SIZE)

def prepare_plot_df(df, bins):
    df = df.copy()
    df["band"] = pd.cut(df["capacity_daily"], bins=bins, right=False)
    df["_band_left"] = df["band"].map(lambda b: b.left if pd.notna(b) else np.nan)

    df = df.sort_values(["_band_left", "emissions_Mt"], ascending=[False, False])
    df["width"] = df["emissions_Mt"].fillna(0.0)
    df["x_left"] = df["width"].cumsum().shift(fill_value=0.0)
    df["x_center"] = df["x_left"] + df["width"] / 2.0
    return df.reset_index(drop=True)

def capacity_colors(labels):
    cmap = LinearSegmentedColormap.from_list("ombre", ["#C9645F", "#5D8DC5"])
    lefts = [int(re.findall(r'\d+', str(l))[0]) for l in labels if pd.notna(l)]
    lo, hi = min(lefts), max(lefts)
    span = hi - lo if hi > lo else 1

    colors = {}
    for lab in labels:
        if pd.isna(lab):
            colors[lab] = "#999999"
        else:
            left = int(re.findall(r'\d+', str(lab))[0])
            colors[lab] = to_hex(cmap(1 - (left - lo) / span))
    return colors

def draw_plants(ax, df, colors):
    bar_colors = [colors.get(b, "#999999") for b in df["band"]]
    ax.bar(df["x_center"], df["capacity_daily"],
           width=df["width"], color=bar_colors,
           edgecolor="white", linewidth=0.6)

    widths = df["width"].replace(0, np.nan)
    wmin, wmax = widths.min(), widths.max()
    wrange = wmax - wmin if wmax > wmin else 1

    for _, r in df.iterrows():
        label = format_plant_label(r["company"], r["name"], r["state"])
        if not label or r["width"] == 0:
            continue

        fs = FONT_SIZE_MIN + (r["width"] - wmin) / wrange * (FONT_SIZE_MAX - FONT_SIZE_MIN)
        label = shorten(label, width=MAX_LABEL_LEN, placeholder="…")

        ax.text(r["x_center"], r["capacity_daily"] * 1.01,
                label, rotation=45, ha="left", va="bottom",
                fontsize=fs, alpha=0.85)

# ---------- Build plot data ----------
bins = make_bins(plants_unmit, plants_mit)
plot_u = prepare_plot_df(plants_unmit, bins)
plot_m = prepare_plot_df(plants_mit, bins)

colors = capacity_colors(pd.concat([plot_u["band"], plot_m["band"]]))

# ---------- Draw figure ----------
fig, (ax_u, ax_m) = plt.subplots(2, 1, sharex=True, figsize=FIGSIZE)
fig.subplots_adjust(hspace=0.25)

draw_plants(ax_u, plot_u, colors)
draw_plants(ax_m, plot_m, colors)

ax_u.set_title("2025: No Mitigation", fontsize=12, pad=10)
ax_m.set_title("2050: Full Mitigation", fontsize=12, pad=10)

for ax in (ax_u, ax_m):
    ax.set_ylim(0, Y_MAX)
    ax.set_xlim(left=0)
    ax.margins(x=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.tick_params(labelsize=9)

for col, label, style in BUDGETS:
    ax_u.axvline(budgets_2025[col], linestyle=style, color="#434C60", linewidth=1.4)
    ax_m.axvline(budgets_2050[col], linestyle=style, color="#434C60", linewidth=1.4)

handles = [Line2D([0], [0], linestyle=s, color="#434C60", label=l)
           for _, l, s in BUDGETS]

fig.legend(handles=handles, loc="lower center", ncol=4,
           fontsize=8, frameon=False)

plt.tight_layout(rect=[0, 0.08, 1, 0.95])
plt.savefig(PLANT_PLOT, format="jpg")
plt.close()


# %%
# ======================================================
# 6. Plot: Percent cuts
# ======================================================

# ---------------- Plot configuration ----------------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica Neue', 'Helvetica', 'Arial']
plt.rcParams['figure.dpi'] = 150

BAND_SIZE = 1000
MAX_LABEL_LEN = 30

# ---------------- Budget values (2050) ----------------
diet_val        = float(budgets_2050["EL-D_Budget"])
rel_val         = float(budgets_2050["EL-R_budget"])
med_remind_val  = float(budgets_2050["REMIND_Budget"])
med_aimcge_val  = float(budgets_2050["AIMCGE_Budget"])
med_image_li_val    = float(budgets_2050["IMAGE_LI_Budget"])
med_image_nonli_val = float(budgets_2050["IMAGE_nonLI_Budget"])
med_message_val     = float(budgets_2050["MESSAGEix_Budget"])

ALL_TARGET_BUDGETS = {
    "IMAGE 3.2 - Dietary Change": med_image_li_val,
    "IMAGE 3.2 - BAU Diets": med_image_nonli_val,
    "REMIND-MAgPIE": med_remind_val,
    "AIM/CGE 2.2": med_aimcge_val,
    "EAT-Lancet Diets": diet_val,
    "EAT-Lancet Relative Share": rel_val,
    "MESSAGEix-GLOBIOM": med_message_val,
}

# ---------------- Shared bins ----------------
combined_caps = pd.concat(
    [
        plants_unmit["capacity_daily"],
        plants_mit["capacity_daily"],
    ]
).dropna().astype(float)

low_edge  = BAND_SIZE * math.floor(combined_caps.min() / BAND_SIZE)
high_edge = BAND_SIZE * math.ceil(combined_caps.max() / BAND_SIZE) + BAND_SIZE
bins = np.arange(int(low_edge), int(high_edge) + 1, BAND_SIZE)

def _fmt_interval(iv):
    return "Unknown" if pd.isna(iv) else f"{int(iv.left):,}–{int(iv.right):,}"

# ---------------- Prepare base dataframe ----------------
def prepare_uniform_cut_plot_df(df_base):
    df = df_base.copy()
    df["capacity_band_interval"] = pd.cut(df["capacity_daily"], bins=bins, right=False, include_lowest=True)
    df["capacity_band_label"] = df["capacity_band_interval"].map(_fmt_interval)
    df["_band_left"] = df["capacity_band_interval"].map(lambda iv: iv.left if pd.notna(iv) else np.nan)

    df = df.sort_values(["_band_left", "emissions_Mt"], ascending=[False, False]).reset_index(drop=True)

    df.rename(columns={
        "emissions_Mt": "annual_emissions_Mt",
        "capacity_daily": "daily_capacity_selected_band",
    }, inplace=True)

    df["base_width_mt"] = df["annual_emissions_Mt"].clip(lower=0)
    df["base_x_left"] = df["base_width_mt"].cumsum().shift(fill_value=0.0)
    df["base_x_center"] = df["base_x_left"] + df["base_width_mt"] / 2.0

    return df[
        [
            "establishment_id",
            "company",
            "name",
            "state",
            "annual_emissions_Mt",
            "daily_capacity_selected_band",
            "capacity_band_label",
            "base_width_mt",
            "base_x_center",
        ]
    ]

plot_df_base = prepare_uniform_cut_plot_df(plants_mit)

base_total_mt_val = plot_df_base["annual_emissions_Mt"].sum()

# ---------------- Uniform cut logic ----------------
def uniform_cut_to_target(plot_df, target_total_mt):
    base_total_mt = float(plot_df["annual_emissions_Mt"].sum())
    remain_fraction = min(1.0, max(0.0, target_total_mt / base_total_mt))

    sdf = plot_df.copy()
    sdf["remaining_width_mt"] = remain_fraction * sdf["annual_emissions_Mt"]
    sdf["remaining_capacity"] = remain_fraction * sdf["daily_capacity_selected_band"]

    sdf["rem_x_left"] = sdf["remaining_width_mt"].cumsum().shift(fill_value=0.0)
    sdf["rem_x_center"] = sdf["rem_x_left"] + sdf["remaining_width_mt"] / 2.0

    cut_ratio = 1.0 - remain_fraction
    total_post_cut_emissions = sdf["remaining_width_mt"].sum()

    return cut_ratio, total_post_cut_emissions, sdf

# ---------------- Filter binding budgets ----------------
budget_cuts = {
    label: {
        "target_mt": target,
        "cut_ratio": 1.0 - min(1.0, max(0.0, target / base_total_mt_val)),
    }
    for label, target in ALL_TARGET_BUDGETS.items()
    if target < base_total_mt_val
}

PLOTTING_ORDER_DATA = sorted(budget_cuts.items(), key=lambda x: x[1]["cut_ratio"])
PLOTTING_ORDER = [k for k, _ in PLOTTING_ORDER_DATA]
TARGET_BUDGETS = {k: v["target_mt"] for k, v in PLOTTING_ORDER_DATA}

# ---------------- Capacity band colors ----------------
ombre_cmap = LinearSegmentedColormap.from_list("blue", ["#C9645F", "#5D8DC5"])

band_uniques = plot_df_base["capacity_band_label"].dropna().unique()
band_lefts = [
    int(re.findall(r"[\d,]+", str(lab))[0].replace(",", ""))
    for lab in band_uniques
]

min_left, max_left = min(band_lefts), max(band_lefts)
span = max_left - min_left if max_left > min_left else 1.0

band_colors = {
    lab: to_hex(ombre_cmap(1.0 - ((left - min_left) / span)))
    for lab, left in zip(band_uniques, band_lefts)
}

# ---------------- Plot grid ----------------
rows, cols = 3, 2
fig, axes = plt.subplots(rows, cols, figsize=(12, 12), sharex=True, sharey=True)
axes = axes.flatten()

x_max = base_total_mt_val * 1.05
y_max = plot_df_base["daily_capacity_selected_band"].max() * 1.1

all_handles = []
added_band_labels = set()

for ax_idx, budget_label in enumerate(PLOTTING_ORDER):
    if ax_idx >= rows * cols:
        break

    ax = axes[ax_idx]
    target_mt = TARGET_BUDGETS[budget_label]

    cut_ratio, total_post_cut, sdf = uniform_cut_to_target(plot_df_base, target_mt)
    colors = [band_colors.get(lab, "#888888") for lab in sdf["capacity_band_label"]]

    # Base (grey)
    ax.bar(
        sdf["base_x_center"],
        sdf["daily_capacity_selected_band"],
        width=sdf["base_width_mt"],
        color="#CCCCCC",
        alpha=0.6,
        edgecolor="none",
        zorder=1,
    )

    # Remaining (colored)
    ax.bar(
        sdf["rem_x_center"],
        sdf["remaining_capacity"],
        width=sdf["remaining_width_mt"],
        color=colors,
        edgecolor="white",
        linewidth=0.6,
        zorder=2,
    )

    ax.axvline(total_post_cut, linestyle="--", linewidth=1.4, color="#434C60", zorder=6)

    ax.set_title(
        f"{budget_label}\nTarget: {target_mt:,.0f} Mt | Uniform cut: {cut_ratio*100:.1f}%",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )

    if ax_idx % cols == 0:
        ax.set_ylabel("Plant Capacity (heads/day)")
    if ax_idx >= rows * cols - cols:
        ax.set_xlabel("Cumulative Post-Cut Emissions (MtCO₂e/yr)")

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.tick_params(labelsize=9)

    if ax_idx == 0:
        all_handles.append(
            plt.Rectangle((0, 0), 1, 1, fc="#CCCCCC", alpha=0.6, ec="none", label="Base Mitigated Emissions")
        )

    for lab, color in band_colors.items():
        if lab not in added_band_labels:
            all_handles.append(plt.Line2D([0], [0], lw=6, color=color, label=lab))
            added_band_labels.add(lab)

# Hide unused axes
for i in range(len(PLOTTING_ORDER), rows * cols):
    fig.delaxes(axes[i])

fig.legend(
    handles=all_handles,
    loc="lower center",
    ncol=min(6, len(all_handles)),
    fontsize=8,
    frameon=False,
)

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(CUTS_PLOT, format="jpg")
plt.close()

# %%
# ======================================================
# CAPEX closure vs emissions scatter
# ======================================================

capex = pd.read_csv(CAPEX_CSV)
capex[["establishment_id", "end_year"]].rename(
    columns={"end_year": "end_of_life_year"}
)

df_plant_totals_mitigated = plants_mit
df_plant_totals_unmitigated = plants_unmit

df_2050 = timeline.loc[timeline["year"] == 2050].reset_index(drop=True)

# Merge plant emissions with capex end-of-life
df_plot = (
    plants_mit
      .merge(
          capex[["establishment_id", "end_year"]].rename(
              columns={"end_year": "end_of_life_year"}
          ),
          on="establishment_id",
          how="left"
      )
)

REFERENCE_YEAR = 2025

df_plot["years_until_depr_end"] = (
    df_plot["end_of_life_year"] - REFERENCE_YEAR
)

# Bin by years-to-depreciation
bins = [-999, 0, 5, 10, 20, 999]
labels = ["≤0", "1–5", "6–10", "11–20", ">20"]
df_plot["depr_bin"] = pd.cut(
    df_plot["years_until_depr_end"],
    bins=bins,
    labels=labels
)

# Color mapping
DEPR_COLORS = {
    "≤0": "#0C264F",
    "1–5": "#355F8C",
    "6–10": "#5D8DC5",
    "11–20": "#9DB6D9",
    ">20": "#D0DAE8",
}

df_plot["color"] = (
    df_plot["depr_bin"]
        .astype(str)
        .map(DEPR_COLORS)
        .fillna("#888888")
)


# --------------------------------------------------
# Plot
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))

x = df_plot["years_until_depr_end"].fillna(0)
x = x + np.random.normal(scale=0.15, size=len(x))  # jitter

s = np.clip(df_plot["emissions_Mt"] * 30, 10, 600)

ax.scatter(
    x,
    df_plot["emissions_Mt"],
    s=s,
    c=df_plot["color"],
    alpha=0.7,
    edgecolor="gray",
    linewidth=0.5,
    zorder=3,
)

# Baseline
ax.axvline(0, linestyle="--", linewidth=1.5, color="#852D27")

# Formatting
ax.set_xlabel("Years until depreciation ends (from 2025)")
ax.set_ylabel("Annual emissions (Mt CO₂e)")
ax.grid(axis="y", linestyle=":", alpha=0.5)

ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig(CAPEX_PLOT, format="jpg")
plt.close()
