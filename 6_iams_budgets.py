"""
6_iams_budgets.py

Purpose:
--------
Process AR6 IAM scenario data to construct U.S. beef-related emissions and mitigation budgets.

Pre-processing:
---------------
1. Raw data was downloaded from IIASA Scenario Explorer - AR6_Scenarios_Database_ISO3_v1.1 for scenario emissions pathways
2. Data in 'AR6_Scenarios_Database_ISO3_v1.1.csv' was filtered for model scenarios where 'region == USA'
3. Metadata from 'AR6_Scenarios_Database_metadata_indicators_v1.1.xlsx' on model-scenarios Categories (C1-C6) was merged with emissions pathways
4. Output saved as '3_AR6_USA.csv'

Inputs:
-------
data/raw_inputs/IPCC_AR6/AR6_USA_only.csv.zip <- unpack .zip prior to use

Outputs:
--------
data/output/6_iams_budgets.csv

Method:
-------
1. Filter to livestock-relevant AFOLU variables and IAMs of interest
2. Downscale aggregate livestock CH4/N2O to beef using literature shares
3. Convert to CO2e (AR6 GWP100)
4. Produce median glidepaths for C1-C6 scenarios by IAM family

See Methods and Supplementary Information (Section 7) for details.
"""

# %%
# -------------------------
# Imports and Configuration
# -------------------------
import pandas as pd
import numpy as np
import re
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "data" / "raw_inputs" / "IPCC_AR6" / "AR6_USA_only.csv"

OUTPUT_PLOT = ROOT / "plots" / "iams_glidepaths.jpg"
OUTPUT_CSV = ROOT / "data" / "output" / "6_iams_budgets.csv"

START_YEAR = 2025
END_YEAR   = 2050

MODELS = [
    "AIM/CGE 2.2",
    "IMAGE 3.2",
    "MESSAGEix-GLOBIOM_1.1",
    "REMIND-MAgPIE 2.1-4.3",
]

# Share of national emissions contributed by beef/dairy cattle (see SI-7.3)
BEEF_CH4      = 0.44
DAIRY_CH4     = 0.25
BEEF_N2O      = 0.36
DAIRY_N2O     = 0.37

# Share of the dairy herd that is slaughtered for beef (see SI-7.1)
DAIRY_TO_BEEF_FRAC    = 0.30

EFF_BEEF_CH4 = BEEF_CH4 + (DAIRY_CH4 * DAIRY_TO_BEEF_FRAC)
EFF_BEEF_N2O = BEEF_N2O + (DAIRY_N2O * DAIRY_TO_BEEF_FRAC)

# AR6 GWP100
GWP_CH4 = 27.2
GWP_N2O = 273.0

VAR_CH4 = "Emissions|CH4|AFOLU|Agriculture|Livestock"
VAR_N2O = "Emissions|N2O|AFOLU|Agriculture|Livestock|Manure Management"

LIVESTOCK_VARIABLES = [
    VAR_CH4,
    VAR_N2O
]

# %%
# ---------------------
# 1. Load AR6 USA data
# ---------------------
print("Importing data...")

usa = pd.read_csv(INPUT_CSV, low_memory=False)
usa["Variable"] = usa["Variable"].astype(str).str.strip()

# interpret column names
col_years = pd.to_numeric(usa.columns, errors="coerce")

# keep non-year columns OR years in range
usa = usa.loc[
    :,
    col_years.isna()
    | ((col_years >= START_YEAR) & (col_years <= END_YEAR))
].copy()

year_cols = [
    c for c in usa.columns
    if str(c).strip().isdigit()
]

# convert year columns to numeric
usa[year_cols] = usa[year_cols].apply(pd.to_numeric, errors="coerce")

print("Kept years:", sorted(int(c) for c in year_cols))

# %%
# -------------------
# 2. Model filtering
# -------------------
print("Selecting models and livestock rowms...")

usa = usa.loc[usa["Model"].isin(MODELS)].copy()

mask_keep = usa["Variable"].isin(LIVESTOCK_VARIABLES)
usa_livestock = usa.loc[mask_keep].copy().reset_index(drop=True)

print("Rows kept (livestock-related):", len(usa_livestock))

# %%
# -------------------------------------------------
# 3. Downscale aggregate livestock emissions → beef
# -------------------------------------------------
print("Downscaling models' livestock emissions to beef only...")

beef_rows = []

for (model, scenario), g in usa_livestock.groupby(["Model", "Scenario"]):

    # CH4
    ch4 = g[g["Variable"] == VAR_CH4]
    if not ch4.empty:
        r = ch4.iloc[0].copy()
        r[year_cols] = r[year_cols] * EFF_BEEF_CH4
        r["Variable"] = VAR_CH4 + " | Beef"
        beef_rows.append(r)

    # N2O
    n2o = g[g["Variable"] == VAR_N2O]
    if not n2o.empty:
        r = n2o.iloc[0].copy()
        r[year_cols] = r[year_cols] * EFF_BEEF_N2O
        r["Variable"] = VAR_N2O + " | Beef"
        beef_rows.append(r)

if not beef_rows:
    raise RuntimeError("No livestock CH4/N2O rows found for beef downscaling.")

beef_df = pd.DataFrame(beef_rows).reset_index(drop=True)

# ensure category columns exist
for c in ["Category", "Category_name", "Category_subset", "Subset_Ch4"]:
    if c not in beef_df.columns:
        beef_df[c] = pd.NA


# %%
# ---------------------------------
# 4. Convert beef emissions to CO2e
# ---------------------------------
print("Converting to CO2eq...")

for y in year_cols:
    beef_df[f"CO2e_{y}"] = np.nan

is_ch4 = beef_df["Variable"].str.contains("CH4", case=False, na=False)
is_n2o = beef_df["Variable"].str.contains("N2O", case=False, na=False)

for y in year_cols:
    beef_df.loc[is_ch4, f"CO2e_{y}"] = beef_df.loc[is_ch4, y] * GWP_CH4
    beef_df.loc[is_n2o, f"CO2e_{y}"] = (
        beef_df.loc[is_n2o, y] / 1000.0
    ) * GWP_N2O

co2e_cols = [c for c in beef_df.columns if c.startswith("CO2e_")]


# %%
# ---------------------------------------------
# 5. Combine CH4+N2O -> CO2eq by Model–Scenario
# ---------------------------------------------
agg = (
    beef_df
    .groupby(["Model", "Scenario"], as_index=False)[co2e_cols]
    .sum()
)

# bring back metadata (first occurrence per Model–Scenario)
for c in ["Region", "Category", "Category_name", "Category_subset", "Subset_Ch4"]:
    if c in beef_df.columns:
        agg[c] = (
            beef_df
            .groupby(["Model", "Scenario"])[c]
            .first()
            .values
        )

agg["sum_2025_2050_MtCO2e"] = agg[co2e_cols].sum(axis=1)

# %%
# -----------------------------------
# 6. Remove COVID and C7-C8 scenarios
# -----------------------------------
print("Removing COVID and C7-C8 scenarios...")

agg = agg.loc[
    ~agg["Scenario"].str.contains("_COV", na=False)
].copy()

agg = agg.loc[
    ~agg["Category"].str.contains("C7", na=False)
].copy()

agg = agg.loc[
    ~agg["Category"].str.contains("C8", na=False)
].copy()

# %%
# ----------------------------------
# 7. Median glidepaths by IAM family
# ----------------------------------
years = [int(c.split("_")[1]) for c in co2e_cols]
co2e_cols = sorted(co2e_cols, key=lambda c: int(c.split("_")[1]))

df = agg.copy()

medians = pd.DataFrame({"Year": years})

# MESSAGEix-GLOBIOM
mask = df["Model"].str.contains("MESSAGEix", case=False, na=False)
medians["MESSAGEix_Budget"] = (
    df.loc[mask, co2e_cols]
    .median(axis=0, skipna=True)
    .values
)

# REMIND-MAgPIE
mask = df["Model"].str.contains("REMIND", case=False, na=False)
medians["REMIND_Budget"] = (
    df.loc[mask, co2e_cols]
    .median(axis=0, skipna=True)
    .values
)

# AIM/CGE
mask = df["Model"].str.contains("AIM/CGE", case=False, na=False)
medians["AIMCGE_Budget"] = (
    df.loc[mask, co2e_cols]
    .median(axis=0, skipna=True)
    .values
)

# IMAGE split: LI vs non-LI
is_image = df["Model"].str.contains("IMAGE", case=False, na=False)
is_li    = df["Scenario"].str.contains("LI", case=False, na=False)

medians["IMAGE_LI_Budget"] = (
    df.loc[is_image & is_li, co2e_cols]
    .median(axis=0, skipna=True)
    .values
)

medians["IMAGE_nonLI_Budget"] = (
    df.loc[is_image & ~is_li, co2e_cols]
    .median(axis=0, skipna=True)
    .values
)

# %%
# --------------------------------
# 8. Interpolate for missing years
# --------------------------------

# ensure year is integer
medians["Year"] = medians["Year"].astype(int)

# set year as index
medians = medians.set_index("Year").sort_index()

# full annual year range
full_years = range(START_YEAR, END_YEAR + 1)

# reindex to full year range
medians = medians.reindex(full_years)

# interpolate linearly along time (column-wise)
medians = medians.interpolate(method="linear", axis=0)

# reset index back to column
medians = medians.reset_index().rename(columns={"index": "Year"})

# %%
# ======================================================
# 9. Faceted glidepath plots by IAM family
# ======================================================
import matplotlib.pyplot as plt

print("Plotting median glidepaths by model family...")

MODEL_PANELS = {
    "MESSAGEix-GLOBIOM": "MESSAGEix_Budget",
    "REMIND-MAgPIE":     "REMIND_Budget",
    "AIM/CGE":           "AIMCGE_Budget",
    "IMAGE 3.2 (LI)":    "IMAGE_LI_Budget",
    "IMAGE 3.2 (non-LI)":"IMAGE_nonLI_Budget",
}

n_panels = len(MODEL_PANELS)

fig, axes = plt.subplots(
    nrows=n_panels,
    ncols=1,
    figsize=(7, 2.2 * n_panels),
    sharex=True,
    sharey=True
)

if n_panels == 1:
    axes = [axes]

for ax, (title, col) in zip(axes, MODEL_PANELS.items()):
    ax.plot(
        medians["Year"],
        medians[col],
        linewidth=2
    )
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel("Mt CO$_2$e / yr")

    # anchor y-axis at zero
    ax.set_ylim(bottom=0, top=180)

    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Year")


# %%
# ----------------
# 10. Save outputs
# ----------------
medians.to_csv(OUTPUT_CSV, index=False)

fig.savefig(
    OUTPUT_PLOT,
    dpi=300,
    bbox_inches="tight"
)
# %%
