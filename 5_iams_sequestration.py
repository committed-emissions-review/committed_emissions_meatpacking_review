"""
5_iams_sequestration.py

Purpose:
--------
Calculation of how much negative emissions IAMs assume the US delivers across C1-C6 scenarios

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
data/output/5_median_sequestration.csv
plots/iam_sequestration_2025_2100.jpg

Method:
-------
1. Extract land-based and technological CO₂ sequestration pathways (AFOLU, CCS, DAC, and related land-use sinks) from AR6 IAM scenarios.
2. Harmonize inconsistent AFOLU CO₂ reporting across IAMs.
3. Exclude AFOLU sequestration for model–scenario combinations that are net AFOLU emitters over 2025–2100.
4. Compute cumulative sequestration over 2025–2100 by model and scenario.
5. Aggregate scenario-level outcomes to median cumulative sequestration by IAM family
6. Plot the results.

See Methods and Supplementary Information (Section 7) for details.
"""

# %%
# --------------------------
# Imports and paths
# --------------------------
import pandas as pd
import numpy as np
import re
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

print("Loading parameters...")

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw_inputs" / "IPCC_AR6" 

CSV_DIR = ROOT / "data" / "output"
PLOTS_DIR = ROOT / "plots"

AR6_CSV = RAW_DIR / "4_AR6_USA.csv"

OUT_TABLE = CSV_DIR / "5_median_sequestration.csv"
PLOT_JPG = PLOTS_DIR / "iam_sequestration_2025_2100.jpg"

ANALYSIS_START = 2025
ANALYSIS_END = 2100

# %%
# ------------------------------------
# 1. Import and normalize AR6 USA data
# ------------------------------------
print("Importing AR6 USA model scenarios...")

usa = pd.read_csv(AR6_CSV, low_memory=False)

year_cols = [
    c for c in usa.columns
    if re.fullmatch(r"\d{4}", str(c))
]

usa = usa.drop(
    columns=[c for c in usa.columns if c.isdigit() and c not in year_cols]
)

usa[year_cols] = usa[year_cols].apply(pd.to_numeric, errors="coerce")

# %%
# ----------------
# 2. Select models
# ----------------
print("Selecting models with livestock non-CO2 emissions pathways...")

models_with_livestock = usa.loc[
    usa["Variable"].str.contains("LIVESTOCK", case=False, na=False)
    & usa["Variable"].str.contains("CH4|N2O", case=False, regex=True, na=False),
    "Model"
].unique()

# Removed REMIND-Buildings, REMIND-Transport and earlier REMIND-MAgPIE models
MODELS = [
    "AIM/CGE 2.2",
    "IMAGE 3.2",
    "MESSAGEix-GLOBIOM_1.1",
    "REMIND-MAgPIE 2.1-4.3"
]

usa = usa.loc[usa["Model"].isin(MODELS)].copy()

print("Models reporting livestock CH4/N2O:", models_with_livestock)
print("Models retained for analysis:", MODELS)


# %%
# -------------------------------------
# 3. Sequestration pathways (Mt CO2/yr)
# -------------------------------------
print("Extracting sequestration pathways...")

SEQUESTRATION_VARS = [
    "Emissions|CO2|AFOLU",
    "Emissions|CO2|AFOLU|Land",
    "Carbon Sequestration|Land Use",
    "Carbon Sequestration|Land Use|Afforestation",
    "Carbon Sequestration|CCS|Biomass",
    "Carbon Sequestration|CCS|Fossil",
    "Carbon Sequestration|CCS|Industrial Processes",
    "Carbon Sequestration|Direct Air Capture",
    "Carbon Sequestration|Enhanced Weathering",
    "Carbon Sequestration|Feedstocks",
    "Carbon Sequestration|Other",
]

seq_raw = usa.loc[usa["Variable"].isin(SEQUESTRATION_VARS)].copy()

year_cols = sorted([c for c in seq_raw.columns if c.isdigit()], key=int)

seq = seq_raw.melt(
    id_vars=[c for c in seq_raw.columns if c not in year_cols],
    value_vars=year_cols,
    var_name="year",
    value_name="sequestration_Mt"
)

seq["year"] = seq["year"].astype(int)

seq["sequestration_Mt"] = (
    pd.to_numeric(seq["sequestration_Mt"], errors="coerce")
    .fillna(0.0)
)

# %%
# -----------------------------
# 4. Combine AFOLU CO2 pathways
# -----------------------------
print("Combining AFOLU CO2 pathways...")

# These two variables are used across different models to report emissions from land use
AFOLU_MAP = {
    "Emissions|CO2|AFOLU": "afolu",
    "Emissions|CO2|AFOLU|Land": "afolu_land",
}

afolu = (
    seq.loc[seq["Variable"].isin(AFOLU_MAP)]
    .assign(var_short=lambda d: d["Variable"].map(AFOLU_MAP))
    .copy()
)

wide = (
    afolu
    .groupby(
        ["Model", "Scenario", "Region", "year", "var_short"],
        dropna=False
    )["sequestration_Mt"]
    .sum()
    .reset_index()
    .pivot_table(
        index=["Model", "Scenario", "Region", "year"],
        columns="var_short",
        values="sequestration_Mt",
        aggfunc="sum",
        fill_value=0.0
    )
    .reset_index()
)

wide["sequestration_Mt"] = np.where(
    (wide["afolu"] > 0) & (wide["afolu_land"] == 0),
    wide["afolu"],
    np.where(
        (wide["afolu_land"] > 0) & (wide["afolu"] == 0),
        wide["afolu_land"],
        wide[[
            "afolu",
            "afolu_land"
        ]].min(axis=1)
    )
)

META_COLS = ["Category", "Category_name", "Category_subset", "Subset_Ch4"]

meta = (
    afolu
    .groupby(["Model", "Scenario", "Region", "year"], dropna=False)[META_COLS]
    .first()
    .reset_index()
)

new_rows = (
    wide[["Model", "Scenario", "Region", "year", "sequestration_Mt"]]
    .merge(meta, on=["Model", "Scenario", "Region", "year"], how="left")
)

new_rows["Variable"] = "Emissions|CO2|AFOLU|Land|Combined"
new_rows["Unit"] = "Mt CO2/yr"

seq = seq.loc[
    seq["Variable"] != "Emissions|CO2|AFOLU|Land|Combined"
].copy()

seq = (
    pd.concat([seq, new_rows], ignore_index=True, sort=False)
    .sort_values(["Model", "Scenario", "Region", "year", "Variable"])
    .reset_index(drop=True)
)

# %%
# ------------------------------------
# 5. Drop net AFOLU emitting scenarios
# ------------------------------------
print("Drop scenarios where AFOLU is a net emitter...")

AFOLU_VAR = "Emissions|CO2|AFOLU|Land|Combined"

seq_afolu = seq.loc[seq["Variable"] == AFOLU_VAR].copy()
seq_other = seq.loc[seq["Variable"] != AFOLU_VAR].copy()

seq_afolu_period = seq_afolu.loc[
    seq_afolu["year"].between(ANALYSIS_START, ANALYSIS_END)
].copy()

afolu_cumulative = (
    seq_afolu_period
    .groupby(["Model", "Scenario"], dropna=False)["sequestration_Mt"]
    .sum()
    .reset_index(name="afolu_cumulative")
)

net_emitters = afolu_cumulative.loc[
    afolu_cumulative["afolu_cumulative"] > 0,
    ["Model", "Scenario"]
].copy()

seq_afolu_kept = (
    seq_afolu
    .merge(
        net_emitters.assign(_drop_flag=True),
        on=["Model", "Scenario"],
        how="left"
    )
    .loc[lambda d: d["_drop_flag"].isna()]
    .drop(columns="_drop_flag")
)

seq = (
    pd.concat([seq_afolu_kept, seq_other], ignore_index=True)
    .sort_values(["Model", "Scenario", "Variable", "year"])
    .reset_index(drop=True)
)

# %%
# --------------------------
# 6. Cumulative mitigation
# --------------------------
print("Calculating total sequestered emissions (2025-2100) by type and model scenario...")

# Canonical variable mapping (ontology)
VARS_MAP = {
    "Emissions|CO2|AFOLU": "emissions_co2_afolu",
    "Emissions|CO2|AFOLU|Land": "emissions_co2_afolu_land",
    "Emissions|CO2|AFOLU|Land|Combined": "CO2_AFOLU",

    "Emissions|N2O|AFOLU|Land": "N20_AFOLU",
    "Emissions|CH4|AFOLU|Land": "CH4_AFOLU",

    "Carbon Sequestration|CCS|Biomass": "BECCS",
    "Carbon Sequestration|Land Use|Afforestation": "CSS_Afforestation",
    "Carbon Sequestration|CCS|Fossil": "CSS_Fossil",
    "Carbon Sequestration|CCS|Industrial Processes": "CSS_Industrial",
    "Carbon Sequestration|Direct Air Capture": "CSS_DAC",
    "Carbon Sequestration|Enhanced Weathering": "CSS_Enhanced_Weathering",
    "Carbon Sequestration|Feedstocks": "CSS_Feedstocks",
    "Carbon Sequestration|Land Use": "CSS_Land_Use",
    "Carbon Sequestration|Other": "CSS_Other",
}

seq_period = (
    seq.loc[
        seq["year"].between(ANALYSIS_START, ANALYSIS_END)
        & seq["Variable"].isin(VARS_MAP.keys())
    ]
    .copy()
)

# Preserve Category metadata (non-analytic)
category_meta = (
    seq_period
    .groupby(["Model", "Scenario"], dropna=False)["Category"]
    .first()
    .reset_index()
)

cum_by_scen = (
    seq_period
    .groupby(
        ["Model", "Scenario", "Variable"],
        dropna=False
    )["sequestration_Mt"]
    .sum()
    .reset_index()
)

cum_by_scen = (
    cum_by_scen
    .pivot_table(
        index=["Model", "Scenario"],
        columns="Variable",
        values="sequestration_Mt",
        aggfunc="sum",
        fill_value=0.0
    )
    .reset_index()
)

cum_by_scen = cum_by_scen.rename(columns=VARS_MAP)

# Resolve land-use double counting
# Split total land-use sequestration into:
#   (1) Afforestation (CSS_Afforestation)
#   (2) Non-afforestation land sequestration
#       (CSS_Land_Use_NonAfforestation)

EXPECTED_COLS = (
    list(VARS_MAP.values())
    + ["CSS_Land_Use_NonAfforestation"]
)

for col in EXPECTED_COLS:
    if col not in cum_by_scen.columns:
        cum_by_scen[col] = 0.0

# Compute non-afforestation land-use sequestration
cum_by_scen["CSS_Land_Use_NonAfforestation"] = (
    cum_by_scen["CSS_Land_Use"]
    - cum_by_scen["CSS_Afforestation"]
)

# Guard against small negative numerical noise
cum_by_scen["CSS_Land_Use_NonAfforestation"] = (
    cum_by_scen["CSS_Land_Use_NonAfforestation"]
    .clip(lower=0.0)
)

# Sign harmonisation
# Convention: POSITIVE = mitigation / removal

# Combined AFOLU CO₂
AFOLU_CO2_COL = "CO2_AFOLU"
cum_by_scen[AFOLU_CO2_COL] = cum_by_scen[AFOLU_CO2_COL].abs()

# Other AFOLU gases (N2O, CH4)
AFOLU_OTHER_COLS = ["N20_AFOLU", "CH4_AFOLU"]
for col in AFOLU_OTHER_COLS:
    cum_by_scen[col] = cum_by_scen[col].abs()

# Carbon sequestration pathways
CSEQ_COLS = [
    "BECCS",
    "CSS_Fossil",
    "CSS_Industrial",
    "CSS_DAC",
    "CSS_Enhanced_Weathering",
    "CSS_Feedstocks",
    "CSS_Afforestation",
    "CSS_Land_Use_NonAfforestation",
    "CSS_Other",
]

for col in CSEQ_COLS:
    cum_by_scen[col] = cum_by_scen[col].abs()

# Compute total cumulative mitigation

MITIGATION_COLS = (
    [AFOLU_CO2_COL]
    + AFOLU_OTHER_COLS
    + CSEQ_COLS
)

cum_by_scen["cum_MtCO2"] = (
    cum_by_scen[MITIGATION_COLS]
    .sum(axis=1)
)

# Final output (preserve all columns)

cols_out = ["Model", "Scenario"] + MITIGATION_COLS + ["cum_MtCO2"]
cum_by_scen = cum_by_scen[cols_out].copy()

# Reattach Category metadata (no effect on values)
cum_by_scen = cum_by_scen.merge(
    category_meta,
    on=["Model", "Scenario"],
    how="left"
)

# %%
# -----------------------------------
# 7. Remove COVID and C7-C8 scenarios
# -----------------------------------
print("Removing COVID and C7-C8 scenarios...")

cum_by_scen = cum_by_scen.loc[
    ~cum_by_scen["Scenario"].str.contains("_COV", na=False)
].copy()

cum_by_scen = cum_by_scen.loc[
    ~cum_by_scen["Category"].str.contains("C7", na=False)
].copy()

cum_by_scen = cum_by_scen.loc[
    ~cum_by_scen["Category"].str.contains("C8", na=False)
].copy()

# %%
# ----------------------------------------------------
# 6. Calculate median cumulative sequestration by IAM
# ------------------------------------------------- ---
print("Calculating median cumulative sequestration for each IAM...")

df = cum_by_scen.copy()

# Normalize numeric sequestration fields
NUMERIC_COLS = [
    "cum_MtCO2",
    "CO2_AFOLU",
    "BECCS",
    "CSS_Fossil", 
    "CSS_Industrial", 
    "CSS_DAC",
    "CSS_Enhanced_Weathering", 
    "CSS_Feedstocks",
    "CSS_Afforestation", 
    "CSS_Land_Use_NonAfforestation",
    "CSS_Other",
]

# Define IAM model families
df["model_group"] = df["Model"].astype(str)

is_image = df["Model"].eq("IMAGE 3.2")
has_li   = df["Scenario"].str.contains("_LI", na=False)
has_d    = df["Scenario"].str.contains("_D",  na=False)

df.loc[is_image & has_li, "model_group"] = "IMAGE3.2_LI"
df.loc[is_image & ~has_li & has_d, "model_group"] = "IMAGE3.2_D"
df.loc[is_image & ~has_li & ~has_d, "model_group"] = "IMAGE3.2_nonLI"

# Median sequestration outcomes by model family
median_by_group = (
    df
    .groupby("model_group", dropna=False)[NUMERIC_COLS]
    .median()
    .add_prefix("median_")
    .sort_values("median_cum_MtCO2", ascending=False)
    .reset_index()
)

# set model_group as index and transpose
median_by_group_t = (
    median_by_group
    .set_index("model_group")
    .T
)

median_by_group_t.to_csv(OUT_TABLE)

# %%
# ---------------------------
# 7. Plot 
# ---------------------------

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica Neue', 'Arial', 'DejaVu Sans']

COMPONENT_COLORS = {
    "median_CO2_AFOLU": "#1A4480",
    "median_N20_AFOLU": "#356431",
    "median_CH4_AFOLU": "#5F6C2A",

    "median_CSS_Land_Use_NonAfforestation": "#265C6C",
    "median_CSS_Afforestation": "#6FAF8E",

    "median_BECCS": "#652C65",
    "median_CSS_Fossil": "#64B5CD",
    "median_CSS_Industrial": "#B3423D",
    "median_CSS_DAC": "#8C8C8C",
    "median_CSS_Enhanced_Weathering": "#937860",
    "median_CSS_Feedstocks": "#DA8BC3",
    "median_CSS_Other": "#8172B3",
}

dfm = median_by_group.copy()

# drop unwanted group
dfm = dfm[dfm["model_group"] != "IMAGE3.2_D"].copy()

# set index
dfm = dfm.set_index("model_group")

# --- label remapping for x-axis ---
MODEL_LABELS = {
    "IMAGE3.2_LI": "IMAGE 3.2 (Dietary Change)",
    "IMAGE3.2_nonLI": "IMAGE 3.2 (No Dietary Change)",
}

# explicit stack order
preferred_order = [
    "median_CO2_AFOLU",
    "median_N20_AFOLU",
    "median_CH4_AFOLU",

    "median_CSS_Land_Use_NonAfforestation",
    "median_CSS_Afforestation",

    "median_BECCS",
    "median_CSS_Fossil",
    "median_CSS_Industrial",
    "median_CSS_DAC",
    "median_CSS_Enhanced_Weathering",
    "median_CSS_Feedstocks",
    "median_CSS_Other",
]

stack_cols = [c for c in preferred_order if c in dfm.columns]

# numeric + convert Mt → Gt
dfm[stack_cols] = (
    dfm[stack_cols]
    .apply(pd.to_numeric, errors="coerce")
    .fillna(0.0)
    / 1000.0
)

fig, ax = plt.subplots(figsize=(11, 6))

bottom = np.zeros(len(dfm))
x = np.arange(len(dfm))

for col in stack_cols:
    ax.bar(
        x,
        dfm[col].values,
        bottom=bottom,
        width=0.7,
        color=COMPONENT_COLORS.get(col, "#CCCCCC"),
        edgecolor="none",
        label=col.replace("median_", "").replace("_", " ")
    )
    bottom += dfm[col].values

ax.set_xticks(x)

xtick_labels = [
    MODEL_LABELS.get(idx, idx) for idx in dfm.index.tolist()
]
ax.set_xticklabels(xtick_labels, rotation=45, ha="right", fontsize=10)

ax.set_ylabel("Cumulative Sequestration, 2025-2100 (Gt CO₂)", fontsize=11)

ax.set_ylim(0, 40)
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}"))

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    fontsize=9,
    frameon=False
)

fig.savefig(PLOT_JPG, format="jpg", bbox_inches="tight")
# %%
