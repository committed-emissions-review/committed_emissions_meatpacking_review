"""
3_depreciation.py

Purpose
-------
Calculate depreciation lifetimes for investment events and construct
a clean table of live depreciating plant-level investments.

Inputs
------
data/output/2_final_investments.csv

Outputs
-------
data/output/3_live_investments.csv

Method
------
1. Compute relative investment intensity from 2-year spatial and/or capacity changes
2. Map intensity to type-specific depreciation ranges
3. Assign end-of-life years
4. Keep investments active beyond START_YEAR
5. Deduplicate to latest surviving investment per plant
6. Canonicalize fields for downstream committed-emissions analysis

See Supplementary Information (Section 4 and Section 6.1) for more detail.

"""

# %%
# ======================================================
# Imports and parameters
# ======================================================
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_CSV  = ROOT / "data" / "output" / "2_final_investments.csv"
OUTPUT_CSV = ROOT / "data" / "output" / "3_live_investments.csv"

START_YEAR = 2025

# Depreciation lifetime bounds by investment type (years)
DEPR_LO_YEARS = {
    "Non-Spatial/Capacity": 7,
    "Spatial/Non-Capacity": 12,
    "Spatial/Capacity": 12,
}

DEPR_HI_YEARS = {
    "Non-Spatial/Capacity": 15,
    "Spatial/Non-Capacity": 18,
    "Spatial/Capacity": 22,
}

OPENING = 25

# %%
# ----------------------
# 1. Load and clean file
# ----------------------
print("Loading file...")
df = pd.read_csv(INPUT_CSV)

# %%
# ------------------------------------------------------
# 2. Percent-rank normalization of 2-year changes (0..1)
# ------------------------------------------------------
print("Calculating percent-rank normalization of 2-year changes...")

uses_spatial  = df['types'].isin(['Spatial/Non-Capacity', 'Spatial/Capacity'])
uses_capacity = df['types'].isin(['Non-Spatial/Capacity', 'Spatial/Capacity'])

# Helper: percent-rank of |Δ| within type, excluding zeros (so “no change” → 0)
def pct_rank_abs(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors='coerce').abs().replace(0, np.nan)
    return s.rank(pct=True, method='average')

df['FI_b'] = 0.0
df['FI_c'] = 0.0

# Spatial/building intensity (only where spatial is relevant)
df.loc[uses_spatial, 'FI_b'] = (
    df.loc[uses_spatial]
      .groupby('types')['bldg_delta_2y']
      .transform(pct_rank_abs)
      .fillna(0.0)
      .astype(float)
)

# Capacity/process intensity (only where capacity is relevant)
df.loc[uses_capacity, 'FI_c'] = (
    df.loc[uses_capacity]
      .groupby('types')['log_cap_delta_2y']
      .transform(pct_rank_abs)
      .fillna(0.0)
      .astype(float)
)

# %%
# ----------------------------
# 3. Calculate Intensity score
# ----------------------------
print("Calculating intensity score...")

# Number of active components (1 for single-dimension, 2 for Spatial/Capacity)
# For "Opening", replace 0 with 1 to treat it as having 1 active component
n_active = (uses_spatial.astype(int) + uses_capacity.astype(int)).replace(0, 1)

# Final 0–1 intensity: average over active components
df['I'] = (df['FI_b'] + df['FI_c']) / n_active

# %%
# -------------------------
# 4. Depreciation baselines
# -------------------------
print("Calculating depreciation years...")

I = df['I'].clip(0, 1)

lo = df["types"].map(DEPR_LO_YEARS).astype(float)
hi = df["types"].map(DEPR_HI_YEARS).astype(float)

opening_mask = df['types'].astype(str).str.lower().eq('opening')

# Calculate depreciation years based on relative intensity
df['life_years'] = np.where(opening_mask, OPENING, lo + I*(hi - lo))
df["life_years"] = np.ceil(df["life_years"]).astype(int)

# %%
# -------------------------------
# 5. Cleaning end-of-depreciation
# -------------------------------
print("Calculate end-of-depreciation year...")

df['end_of_life_year'] = df['year'] + df['life_years']

# %%
# ======================================================
# 5. Keep investments active beyond START_YEAR
# ======================================================
print("Filtering active investments...")

active = (
    df
        .assign(end_of_life_year=pd.to_numeric(df["end_of_life_year"], errors="coerce"))
        .dropna(subset=["end_of_life_year"])
        .query("end_of_life_year > @START_YEAR")
        .reset_index(drop=True)
)

# %%
# ======================================================
# 6. Deduplicate plants and canonicalize fields
# ======================================================
print("Deduplicating and canonicalizing investments...")

inv = (
    active
        # keep latest surviving investment per plant
        .sort_values(["establishment_id", "end_of_life_year"])
        .drop_duplicates("establishment_id", keep="last")
        .reset_index(drop=True)

        # stable investment identifier
        .assign(investment_idx=lambda x: x.index.astype("Int64"))

        # canonical column names
        .rename(columns={
            "capacity_daily": "capacity",
            "year": "start_year",
            "end_of_life_year": "end_year"
        })
)

# required columns
cols = [
    "investment_idx", "establishment_id", "state", "company", "name",
    "start_year", "end_year", "capacity"
]

# optional metadata
if "when" in inv.columns:
    cols.append("when")

inv = inv[cols].copy()

# numeric coercion
inv = inv.assign(
    establishment_id=pd.to_numeric(inv["establishment_id"], errors="coerce").astype("Int64"),
    start_year=pd.to_numeric(inv["start_year"], errors="coerce").astype("Int64"),
    end_year=pd.to_numeric(inv["end_year"], errors="coerce").astype("Int64"),
    capacity=pd.to_numeric(inv["capacity"], errors="coerce")
)


# normalize timing indicator
if "when" in inv.columns:
    inv["when"] = (
        inv["when"]
          .astype("string")
          .str.strip()
          .str.lower()
          .replace({"current": "now"})
    )

# enforce positive lifetime (half-open interval)
inv = inv[inv["start_year"] < inv["end_year"]].reset_index(drop=True)

# ---------------
# 7. Save output
# ---------------
print("Saving live investments...")
inv.to_csv(OUTPUT_CSV, index=False)
# %%
