"""
7_committed_emissions.py

Purpose
-------
Construct annual committed cattle-processing capacity and associated
CO2e emissions for both plant-level and CAPEX-linked emissions.

Inputs
------
data/processed/2_meatpacking_measurements_capacity.csv
data/output/3_live_investments.csv
scripts/emissions_factors.py

Outputs
-------
data/output/7_committed_emissions.csv

Method
------
1. Expand plant investments into annual commitment windows
2. Aggregate annual committed cattle throughput
3. Compute unmitigated emissions (fixed EF)
4. Compute mitigated emissions (linear EF transition 2025→2050)

"""

# %%
# ======================================================
# Imports and paths
# ======================================================
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

from emissions_factors import (
    BEEF_TYPE_SHARES,
    BEEF_TYPE_EF_UNMITIGATED,
    BEEF_TYPE_EF_MITIGATED,
)

INPUT_CSV  = ROOT / "data" / "output" / "3_live_investments.csv"
OUTPUT_CSV = ROOT / "data" / "output" / "7_committed_emissions.csv"

START_YEAR = 2025
END_YEAR   = 2050
YEARS = np.arange(START_YEAR, END_YEAR + 1)
DAYS_PER_YEAR = 260

# %%
# ================================
# CAPEX-Level Committed Emissions
# ================================

# %%
# ------------------------
# 1. Load live investments
# ------------------------
print("Loading live investments...")

inv = pd.read_csv(INPUT_CSV)

inv["investment_idx"] = pd.to_numeric(inv["investment_idx"], errors="coerce").astype("Int64")
inv["start_year"]     = pd.to_numeric(inv["start_year"], errors="coerce").astype(int)
inv["end_year"]       = pd.to_numeric(inv["end_year"], errors="coerce").astype(int)
inv["capacity"]       = pd.to_numeric(inv["capacity"], errors="coerce").fillna(0.0)

# %%
# ------------------------------
# 2. Build investment–year panel
# ------------------------------
print("Expanding investments into annual commitments...")

panel = (
    inv.loc[inv["end_year"] > inv["start_year"]]
       .assign(
           year=lambda d: d.apply(
               lambda r: list(range(int(r["start_year"]), int(r["end_year"]))),
               axis=1
           )
       )
       .explode("year", ignore_index=True)
       .dropna(subset=["year"])
)

panel["year"] = panel["year"].astype(int)

# %%
# ------------------------------------
# 3. Aggregate annual committed cattle
# ------------------------------------
annual_committed = (
    panel.loc[panel["year"] >= START_YEAR]
         .assign(annual_capacity=lambda d: d["capacity"] * DAYS_PER_YEAR)
         .groupby("year", as_index=False)["annual_capacity"]
         .sum()
         .rename(columns={"annual_capacity": "committed_investment_cattle"})
         .merge(
             pd.DataFrame({"year": YEARS}),
             on="year",
             how="right"
         )
         .fillna({"committed_investment_cattle": 0.0})
)

# %%
# ------------------------------------
# 4. Unmitigated emissions (fixed EF)
# ------------------------------------
def compute_annual_emissions_fixed(annual_committed, ef_dict):
    rows = []
    for _, r in annual_committed.iterrows():
        for t, share in BEEF_TYPE_SHARES.items():
            heads = r["committed_investment_cattle"] * share
            ef = ef_dict[t]
            rows.append({
                "year": r["year"],
                "MtCO2e": (heads * ef) / 1_000_000.0
            })
    return (
        pd.DataFrame(rows)
          .groupby("year", as_index=False)["MtCO2e"]
          .sum()
    )

annual_unmitigated = compute_annual_emissions_fixed(
    annual_committed,
    BEEF_TYPE_EF_UNMITIGATED
).rename(columns={"MtCO2e": "MtCo2e_investments_unmitigated"})

annual_unmitigated.loc[
    annual_unmitigated["year"] == END_YEAR,
    "MtCo2e_investments_unmitigated"
] = 0.0

# %%
# ------------------------------------
# 5. Mitigated emissions (linear EF transition)
# ------------------------------------
def build_interpolated_efs(ef_start, ef_end):
    ef_by_year = {}
    for y in YEARS:
        w = (y - START_YEAR) / (END_YEAR - START_YEAR)
        ef_by_year[y] = {
            t: ef_start[t] + (ef_end[t] - ef_start[t]) * w
            for t in ef_start
        }
    return ef_by_year

EF_INTERPOLATED = build_interpolated_efs(
    BEEF_TYPE_EF_UNMITIGATED,
    BEEF_TYPE_EF_MITIGATED
)

def compute_annual_emissions_transition(annual_committed, ef_by_year):
    rows = []
    for _, r in annual_committed.iterrows():
        y = int(r["year"])
        for t, share in BEEF_TYPE_SHARES.items():
            heads = r["committed_investment_cattle"] * share
            ef = ef_by_year[y][t]
            rows.append({
                "year": y,
                "MtCO2e": (heads * ef) / 1_000_000.0
            })
    return (
        pd.DataFrame(rows)
          .groupby("year", as_index=False)["MtCO2e"]
          .sum()
    )

annual_mitigated = compute_annual_emissions_transition(
    annual_committed,
    EF_INTERPOLATED
).rename(columns={"MtCO2e": "MtCo2e_investments_mitigated"})

annual_mitigated.loc[
    annual_mitigated["year"] == END_YEAR,
    "MtCo2e_investments_mitigated"
] = 0.0

# %%
# ------------------------------------
# 6. Construct emissions timeline
# ------------------------------------
timeline = (
    annual_committed
        .merge(annual_unmitigated, on="year", how="left")
        .merge(annual_mitigated,   on="year", how="left")
        .fillna(0.0)
)

# %%
# ------------------------------------
# 7. Maintained investments into 2050
# ------------------------------------
base_un = float(
    timeline.loc[timeline["year"] == START_YEAR,
                 "MtCo2e_investments_unmitigated"].iloc[0]
)

base_mi = float(
    timeline.loc[timeline["year"] == START_YEAR,
                 "MtCo2e_investments_mitigated"].iloc[0]
)

mask = (timeline["year"] >= START_YEAR) & (timeline["year"] <= END_YEAR)

timeline["MtCo2e_investments_maintained_unmitigated"] = np.nan
timeline["MtCo2e_investments_maintained_mitigated"]   = np.nan

timeline.loc[mask, "MtCo2e_investments_maintained_unmitigated"] = base_un

# Maintained mitigated glide
# 1) starting point: actual mitigated emissions in 2025
base_mi_2025 = float(
    timeline.loc[
        timeline["year"] == START_YEAR,
        "MtCo2e_investments_mitigated"
    ].iloc[0]
)

# 2) target: fully mitigated EFs applied to 2025 throughput
committed_2025 = float(
    timeline.loc[
        timeline["year"] == START_YEAR,
        "committed_investment_cattle"
    ].iloc[0]
)

total_tCO2e_2050 = 0.0
for t, share in BEEF_TYPE_SHARES.items():
    heads = committed_2025 * share
    total_tCO2e_2050 += heads * BEEF_TYPE_EF_MITIGATED[t]

target_mi_2050 = total_tCO2e_2050 / 1_000_000.0  # MtCO2e

# 3) linear glide between endpoints
glide_values = np.linspace(
    base_mi_2025,
    target_mi_2050,
    END_YEAR - START_YEAR + 1
)

timeline["MtCo2e_investments_maintained_mitigated"] = np.nan
timeline.loc[mask, "MtCo2e_investments_maintained_mitigated"] = glide_values


# %%
# ================================
# Plant-Level Committed Emissions
# ================================

# %%
# ======================================================
# Imports and parameters
# ======================================================
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_CSV = ROOT / "data" / "processed" / "2_meatpacking_measurements_capacity.csv"

SNAPSHOT_YEAR  = 2024
OPERATING_DAYS = 260

from emissions_factors import (
    BEEF_TYPE_SHARES,
    BEEF_TYPE_EF_UNMITIGATED,
    BEEF_TYPE_EF_MITIGATED,
)

UTILIZATION_BANDS = {
    "low_85pct":        0.85,
    "baseline_92pct":   0.92,
    "high_105pct":      1.05,
}


# %%
# ======================================================
# 1. Load capacity data and take snapshot
# ======================================================

capacity = pd.read_csv(INPUT_CSV)

capacity['year'] = pd.to_numeric(capacity['year'], errors='coerce').astype('Int64')
capacity['capacity_daily'] = pd.to_numeric(capacity.get('capacity_daily', 0), errors='coerce').fillna(0.0)

df_snap = capacity[capacity['year'] == SNAPSHOT_YEAR].copy()
df_snap = pd.concat(
    [df_snap,
     capacity[
         (capacity['year'] == SNAPSHOT_YEAR + 1)
         & (~capacity['establishment_id'].isin(df_snap['establishment_id']))
     ]],
    ignore_index=True
)


# %%
# ======================================================
# 2. Aggregate to per-plant daily capacity
# ======================================================
plant_daily = (
    df_snap
        .groupby("establishment_id", as_index=False)["capacity_daily"]
        .sum()
)

TOTAL_DAILY_CAPACITY = float(plant_daily["capacity_daily"].sum())

# %%
# ======================================================
# 3. Annualize nominal capacity
# ======================================================
plant_annual = plant_daily.copy()
plant_annual["annual_heads_nominal"] = plant_annual["capacity_daily"] * OPERATING_DAYS

TOTAL_ANNUAL_HEADS_NOMINAL = float(
    plant_annual["annual_heads_nominal"].sum()
)

# %%
# ======================================================
# 4. Apply utilization bands
# ======================================================
band_rows = []

for band, util in UTILIZATION_BANDS.items():
    total_heads = float(
        (plant_annual["annual_heads_nominal"] * util).sum()
    )
    band_rows.append({
        "band": band,
        "utilization": util,
        "total_annual_heads": total_heads,
    })

band_totals = (
    pd.DataFrame(band_rows)
      .sort_values("utilization")
      .reset_index(drop=True)
)

TOTAL_ANNUAL_HEADS_BY_BAND = (
    band_totals
        .set_index("band")["total_annual_heads"]
        .to_dict()
)

TOTAL_ANNUAL_HEADS_LOW  = TOTAL_ANNUAL_HEADS_BY_BAND["low_85pct"]
TOTAL_ANNUAL_HEADS_BASE = TOTAL_ANNUAL_HEADS_BY_BAND["baseline_92pct"]
TOTAL_ANNUAL_HEADS_HIGH = TOTAL_ANNUAL_HEADS_BY_BAND["high_105pct"]

# %%
# ---------------------------------------
# 5. Allocate plant capacity to cattle types
# ---------------------------------------

# build per-(band,type) rows using cattle shares from emissions_factors.py
rows = []
for _, b in band_totals.iterrows():
    band = b["band"]
    util = b["utilization"]
    total_heads = float(b["total_annual_heads"])
    for t, share in BEEF_TYPE_SHARES.items():
        heads_t = total_heads * float(share)
        ef_t = float(BEEF_TYPE_EF_UNMITIGATED[t])
        rows.append({
            "band": band,
            "utilization": util,
            "type": t,
            "percent_share": float(share),
            "emission_factor_t_per_head": ef_t,
            "headcount": heads_t,
            "emissions_tco2e": heads_t * ef_t,
        })

counts_by_band_type = pd.DataFrame(rows)

# %%
# -------------------------------------------
# 6. Aggregate per band and convert to MtCO2e
# -------------------------------------------

band_agg = (
    counts_by_band_type
      .groupby(["band", "utilization"], as_index=False)
      .agg(
          total_headcount=("headcount", "sum"),
          total_emissions_tco2e=("emissions_tco2e", "sum"),
      )
      .sort_values("utilization")
      .reset_index(drop=True)
)
band_agg["total_emissions_mtco2e"] = band_agg["total_emissions_tco2e"] / 1e6

TOTAL_HEADS_LOW = float(
    band_agg.loc[band_agg["band"] == "low_85pct", "total_headcount"].iloc[0]
)
TOTAL_HEADS_BASE = float(
    band_agg.loc[band_agg["band"] == "baseline_92pct", "total_headcount"].iloc[0]
)
TOTAL_HEADS_HIGH = float(
    band_agg.loc[band_agg["band"] == "high_105pct", "total_headcount"].iloc[0]
)

UNMITIGATED_EMISSIONS_MT_LOW = float(
    band_agg.loc[band_agg["band"] == "low_85pct", "total_emissions_mtco2e"].iloc[0]
)
UNMITIGATED_EMISSIONS_MT_BASE = float(
    band_agg.loc[band_agg["band"] == "baseline_92pct", "total_emissions_mtco2e"].iloc[0]
)
UNMITIGATED_EMISSIONS_MT_HIGH = float(
    band_agg.loc[band_agg["band"] == "high_105pct", "total_emissions_mtco2e"].iloc[0]
)

# %%
# -------------------------------------------
# 7. Add to timeline dataframe (no change YoY)
# -------------------------------------------

cols_map = {
    "low_85pct":      "MtCo2e_unmitigated_low_85pct",
    "baseline_92pct": "MtCo2e_unmitigated_baseline_92pct",
    "high_105pct":    "MtCo2e_unmitigated_high_105pct",
}

for c in cols_map.values():
    if c not in timeline.columns:
        timeline[c] = np.nan

mask = (timeline["year"] >= START_YEAR) & (timeline["year"] <= END_YEAR)
for key, colname in cols_map.items():
    timeline.loc[mask, colname] = float(band_agg.set_index("band")["total_emissions_mtco2e"].loc[key])

# %%
# -------------------------------------------
# 8. Plant-level mitigated glidepaths (by band)
# -------------------------------------------

# weighted average EF in 2025 (unmitigated)
weighted_ef_2025 = sum(
    BEEF_TYPE_SHARES[t] * BEEF_TYPE_EF_UNMITIGATED[t]
    for t in BEEF_TYPE_SHARES
)

# weighted average EF in 2050 (fully mitigated)
weighted_ef_2050 = sum(
    BEEF_TYPE_SHARES[t] * BEEF_TYPE_EF_MITIGATED[t]
    for t in BEEF_TYPE_SHARES
)

# linear EF glide (tCO2e / head)
ef_glide = np.linspace(
    weighted_ef_2025,
    weighted_ef_2050,
    END_YEAR - START_YEAR + 1
)

# heads by band (fixed)
heads_by_band = {
    "low_85pct":      TOTAL_HEADS_LOW,
    "baseline_92pct": TOTAL_HEADS_BASE,
    "high_105pct":    TOTAL_HEADS_HIGH,
}

# prepare columns
cols_map = {
    "low_85pct":      "MtCo2e_mitigated_low_85pct",
    "baseline_92pct": "MtCo2e_mitigated_baseline_92pct",
    "high_105pct":    "MtCo2e_mitigated_high_105pct",
}

for col in cols_map.values():
    if col not in timeline.columns:
        timeline[col] = np.nan

mask = (timeline["year"] >= START_YEAR) & (timeline["year"] <= END_YEAR)

# fill glidepaths
for band, heads in heads_by_band.items():
    emissions_mt = (heads * ef_glide) / 1e6
    timeline.loc[mask, cols_map[band]] = emissions_mt

# %%
# ======================================================
# 8. Save output
# ======================================================
print("Saving committed emissions timeline...")
timeline.to_csv(OUTPUT_CSV, index=False)