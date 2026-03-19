"""
4_eat_lancet_budgets.py

Purpose:
--------
1. Determine the relative-shares and dietary budget based on EAT-Lancet recommendations
2. Translate an EAT-Lancet per-capita beef consupmtion target into a U.S. national non-CO2 emissions

Data Sources:
-------
FAOSTAT CROP EMISSIONS: https://www.fao.org/faostat/en/#data/GCE
FAOSTAT LIVESTOCK EMISSIONS: https://www.fao.org/faostat/en/#data/GLE

FOOD AVAILABILITY:https://www.ers.usda.gov/data-products/food-availability-per-capita-data-system
POPULATION: https://www.census.gov/data/tables/2023/demo/popproj/2023-summary-tables.html

Inputs:
-------
data/raw_inputs/FAO/FAOSTAT_data_en_9-16-2025_crops.csv
data/raw_inputs/FAO/FAOSTAT_data_en_9-16-2025_livestock.csv
data/raw_inputs/USA/loss_adjusted_food_availability.csv
data/raw_inputs/USA/population.csv
data/scripts/emissions_factors.py

Outputs:
--------
data/output/4_eat_lancet_relative.csv
data/output/4_eat_lancet_diet.csv

Method:
-------
EAT-Lancet Relative Shares Budget:
- Aggregate FAOSTAT CH4 and N2O emissions and convert to AR6 CO2e.
- Calculate U.S. contribution to global beef emissions (beef + weighted dairy share).
- Compute U.S. share of global non-CO2 emissions.
- Construct a linear glidepath to a 2050 emissions budget under a fixed global cap.

EAT-Lancet Dietary Budget:
- Convert per-capita beef targets (g/day) to kg p/ year
- Apply U.S.-average emissions intensities to estimate per-capita emissions.
- Scale by population to national totals.
- Construct linear glidepaths to 2050 under alternative intensity assumptions.

See Methods and Supplementary Information (Section 7) for details.
"""
# %%
# ==================================
# EAT-Lancet Relative Shares Budgets
# ==================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
import sys

# %%
# --------------------------
# Imports and paths / params
# --------------------------

print("Loading parameters...")

ROOT = Path(__file__).resolve().parent

CROPS_CSV     = ROOT / "data" / "raw_inputs" / "FAO" / "FAOSTAT_data_en_9-16-2025_crops.csv"
LIVESTOCK_CSV = ROOT / "data" / "raw_inputs" / "FAO" / "FAOSTAT_data_en_9-16-2025_livestock.csv"

OUTPUT_CSV = ROOT / "data" / "output" / "4_eat_lancet_relative.csv"

PLOTS_DIR = ROOT / "plots"
PLOTS_SVG = PLOTS_DIR / "eat_lancet_relative_glidepath.svg"

# Conversion factors to CO2eq
GWP_CH4_AR6 = 27.2
GWP_N2O_AR6 = 273.0

US_LABELS = {"United States of America", "United States"}

# Percentage of dairy cattle that are slaughtered for beef
WEIGHT_DAIRY_FOR_BEEF = 0.30

# Recommended non-CO2 cap by 2050 (GT CO2eq)
EATLANCET_2050_CAP_GT = 5.0
END_YEAR = 2050

# unit normalization to kt gas
UNIT_TO_KT = {
    "gg": 1.0, "kt": 1.0,
    "kiloton": 1.0, "kilotons": 1.0, "kilotonne": 1.0, "kilotonnes": 1.0,
    "t": 1/1000.0, "tonne": 1/1000.0, "tonnes": 1/1000.0,
    "kg": 1/1_000_000.0, "kilogram": 1/1_000_000.0, "kilograms": 1/1_000_000.0,
}

# %%
# --------------------------
# 1. Load and combine FAOSTAT data
# --------------------------
print("Loading FAOSTAT data...")

crops     = pd.read_csv(CROPS_CSV)
livestock = pd.read_csv(LIVESTOCK_CSV)

# Compile both crop and livestock emissions together
df = pd.concat([crops, livestock], ignore_index=True)

# Element = Type of greenhouse gas
df["Element"] = df["Element"].astype(str).str.strip()

# Unit = of measurement (e.g kg, kt, etc.)
df["Unit"]    = df["Unit"].astype(str).str.strip().str.lower()

# Value = quantity of the element, measured in the unit
df["Value"]   = pd.to_numeric(df["Value"], errors="coerce")

# %%
# ----------------------------------------------------
# 2. Filter CH4 and N2O emissions and convert to CO2eq
# ----------------------------------------------------
print("Filtering for CH4 and N20 and converting to CO2eq...")
mask = (
    df["Element"].str.contains("emissions ch4", case=False, regex=False) |
    df["Element"].str.contains("emissions n2o", case=False, regex=False)
)

df = df.loc[mask].dropna(subset=["Value"]).copy()

df["gas"] = np.where(
    df["Element"].str.contains("ch4", case=False, regex=False),
    "CH4",
    "N2O"
)

# CH4 and N20 are reported in kt; unit conversion kept for robustness
df["kt_gas"] = df["Value"] * df["Unit"].map(UNIT_TO_KT).fillna(1.0)

# AR6 CO2e conversion to CO2eq
df["co2e_kt"] = np.where(
    df["gas"].eq("CH4"),
    df["kt_gas"] * GWP_CH4_AR6,
    df["kt_gas"] * GWP_N2O_AR6
)

# %%
# ------------------------
# 3. Global non-CO2 totals
# ------------------------
total_CO2e_kt = df["co2e_kt"].sum()

# Convert KT to MT
total_CO2e_Mt = total_CO2e_kt / 1000.0

print(f"Total Global Non-CO2 Emissions (2022): {total_CO2e_Mt:,.0f} Mt CO2e")
print(f"Above 5 Gt cap: {(total_CO2e_Mt - 5000):,.0f} Mt CO2e ({100*(total_CO2e_Mt/5000 - 1):.1f}%)")

# %%
# --------------------------
# 4. U.S. beef emissions (beef + weighted dairy)
# --------------------------
print("Estimating U.S. beef emissions...")

liv = livestock.copy()

# Item = type of animal
liv["Item"]    = liv["Item"].astype(str).str.strip().str.lower()
# Area = country
liv["Area"]    = liv["Area"].astype(str).str.strip()

# Same as above
liv["Element"] = liv["Element"].astype(str).str.strip()
liv["Unit"]    = liv["Unit"].astype(str).str.strip().str.lower()
liv["Value"]   = pd.to_numeric(liv["Value"], errors="coerce")

# Filter for only CH4 and N20 emissions
mask = (
    liv["Element"].str.contains("emissions ch4", case=False, regex=False) |
    liv["Element"].str.contains("emissions n2o", case=False, regex=False)
)
liv = liv.loc[mask].dropna(subset=["Value"]).copy()

liv["gas"] = np.where(
    liv["Element"].str.contains("ch4", case=False, regex=False), 
    "CH4", 
    "N2O"
)

# CH4 and N20 are reported in kt; unit conversion kept for robustness
liv["kt_gas"] = liv["Value"] * liv["Unit"].map(UNIT_TO_KT).fillna(1.0)

# Filter for emissions from beef and dairy cattle
is_beef  = liv["Item"].eq("cattle, non-dairy")
is_dairy = liv["Item"].eq("cattle, dairy")

liv = liv.loc[is_beef | is_dairy].copy()

# Sum total beef cattle emissions + 30% of dairy cattle emissions
liv["weight"] = np.where(is_beef[is_beef | is_dairy], 1.0, WEIGHT_DAIRY_FOR_BEEF)
liv["weighted_kt"] = liv["kt_gas"] * liv["weight"]

# Calculate total U.S. emissions from beef
us_mask = liv["Area"].isin(US_LABELS)

us_CO2e_kt = (
    liv.loc[us_mask & liv["gas"].eq("CH4"), "weighted_kt"].sum() * GWP_CH4_AR6 +
    liv.loc[us_mask & liv["gas"].eq("N2O"), "weighted_kt"].sum() * GWP_N2O_AR6
)

# Calculate U.S. beef share of global total emissions
us_share = us_CO2e_kt / total_CO2e_kt

# Convert to Mt
us_current_CO2e_Mt = us_CO2e_kt / 1000.0

print(f"U.S. beef (AR6): {us_current_CO2e_Mt:,.1f} Mt CO2e")
print(f"U.S. share of global non-CO2: {100*us_share:.2f}%")

# %%
# ------------------------------
# 5. U.S. Share of Global Budget
# ------------------------------
print("Calculate U.S. beef's share of 5GT global total...")

# Convert 5 Gt budget to Mt and take the U.S.'s share of that
us_2050_budget_Mt = us_share * (EATLANCET_2050_CAP_GT * 1_000)
print(f"U.S. Non-CO2 Beef Budget by 2050: {us_2050_budget_Mt:.2f} Mt CO2e")

# %%
# ----------------------------------
# 6. 2050 glidepath (constant share)
# ----------------------------------
print("Constructing 2050 glidepath...")

current_year = int(liv.loc[us_mask, "Year"].iloc[0])
years = np.arange(current_year, END_YEAR + 1)
path_Mt = np.linspace(us_current_CO2e_Mt, us_2050_budget_Mt, num=len(years))

glide = pd.DataFrame({
    "Year": years.astype(int),
    "EL-R_budget": path_Mt,
    "Start_year": current_year,
    "Start_Mt": us_current_CO2e_Mt,
    "Target_2050_Mt": us_2050_budget_Mt,
})
glide = glide.drop(columns=["Start_year", "Start_Mt", "Target_2050_Mt"])

plt.figure(figsize=(9,5))
plt.plot(glide["Year"], glide["EL-R_budget"], label="Linear path (US beef, AR6)")
plt.scatter([current_year, END_YEAR], [us_current_CO2e_Mt, us_2050_budget_Mt], zorder=3)
plt.xlabel("Year")
plt.ylabel("Mt CO2e per year")
plt.title(f"U.S. Beef Non-CO2 Glidepath: {current_year} → 2050")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.tight_layout()
plt.savefig(PLOTS_SVG)
print("Saved histogram figure.")

# %%
# -----------------------------------
# 7. Save Relative Shares Budget Path
# -----------------------------------
print("Saving file...")
glide.to_csv(OUTPUT_CSV, index=False)

# %%
# ==================================
# EAT-Lancet Dietary Budgets
# ==================================

# %%
# --------------------------
# Imports and parameters
# --------------------------
print("Importing parameters...")

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

# Inputs
LAFA_CSV = ROOT / "data" / "raw_inputs" / "USA" / "loss_adjusted_food_availability.csv"
POP_CSV  = ROOT / "data" / "raw_inputs" / "USA" / "population.csv"

from emissions_factors import (
    BEEF_TYPE_SHARES,
    BEEF_TYPE_EF_UNMITIGATED,
    BEEF_TYPE_EF_MITIGATED,
    EDIBLE_KG_PER_HEAD
)

# Output
OUT_CSV = ROOT / "data" / "output" / "4_eat_lancet_diet.csv"

PLOTS_DIR = ROOT / "plots"
PLOTS_SVG = PLOTS_DIR / "eat_lancet_diet_glidepath.svg"

# Diet parameter
BEEF_TARGET_G_PER_DAY = 7.5

# %%
# --------------------------
# 1. Load LAFA per-capita beef
# --------------------------
print("Calculate annual beef consumption...")

lafa = pd.read_csv(LAFA_CSV)

lafa.columns = lafa.columns.str.strip().str.lower()
lafa["year"] = pd.to_numeric(lafa["year"], errors="coerce")
lafa["value"] = pd.to_numeric(lafa["value"], errors="coerce")

mask = (
    lafa["commodity"].str.lower().eq("beef: per capita availability adjusted for loss") &
    lafa["attribute"].str.lower().eq("per capita availability adjusted for loss-g/day")
)

sub = lafa.loc[mask].dropna(subset=["year", "value"])

# Baseline year and consumption
baseline_year = int(sub["year"].max())
baseline_g_day = float(sub.loc[sub["year"] == baseline_year, "value"].iloc[0])

# Convert units
percap_kg_yr_baseline = baseline_g_day * 365 / 1000
target_g_day = BEEF_TARGET_G_PER_DAY
target_kg_yr = target_g_day * 365 / 1000

# Daily comparison
print(f"{baseline_year} Per-capita beef consumption:")
print(f"  {baseline_g_day:.2f} g/person/day")

print(
    f"Above EAT-Lancet target ({target_g_day:.1f} g/person/day): "
    f"{baseline_g_day - target_g_day:.2f} g/day "
    f"({100 * (baseline_g_day / target_g_day - 1):.1f}%)"
)

# Annual comparison
print(f"\n{baseline_year} Per-capita beef consumption:")
print(f"  {percap_kg_yr_baseline:.2f} kg/person/year")

print(
    f"Above EAT-Lancet target ({target_kg_yr:.2f} kg/person/year): "
    f"{percap_kg_yr_baseline - target_kg_yr:.2f} kg/year "
    f"({100 * (percap_kg_yr_baseline / target_kg_yr - 1):.1f}%)"
)


# %%
# --------------------------
# 2. Population projection
# --------------------------
print("Import population growth projection...")

# Fallback population
FALLBACK_POP_START_YEAR, FALLBACK_POP_START = 2022, 338_016_000
FALLBACK_POP_END_YEAR,   FALLBACK_POP_END   = 2050, 360_639_000

percap_year = baseline_year  # this matches the notebook logic

us_pop_fallback = int(
    np.interp(
        percap_year,
        [FALLBACK_POP_START_YEAR, FALLBACK_POP_END_YEAR],
        [FALLBACK_POP_START, FALLBACK_POP_END],
    )
)

pop = pd.read_csv(POP_CSV)

pop.columns = pop.iloc[0].astype(str).str.strip()
pop = pop.iloc[1:].reset_index(drop=True)

pop["Year"] = pd.to_numeric(pop["Year"], errors="coerce")
pop["Population"] = (
    pop["Population"].astype(str)
       .str.replace(",", "", regex=False)
       .str.strip()
       .astype(float)
)

pop = pop.dropna(subset=["Year", "Population"])

START_YEAR = int(pop["Year"].min())
END_YEAR   = 2050

us_pop_start = int(pop.loc[pop["Year"] == START_YEAR, "Population"].iloc[0])
us_pop_end   = int(pop.loc[pop["Year"] == END_YEAR, "Population"].iloc[0])

# Census data is in thousands
us_pop_start = us_pop_start * 1_000
us_pop_end   = us_pop_end   * 1_000

print(f"U.S. population start year ({percap_year}: {us_pop_fallback:,}")
print(f"U.S. population end year ({END_YEAR}): {us_pop_end:,}")

# %%
# --------------------------
# 3. Emissions intensity (kg CO2e / kg beef)
# --------------------------
print("Calculating emissions p/ kg of beef...")

# To calculate emissions associated with consumption of beef in the U.S.,
# emissions factors are converted to 'emissions intensity' (CO2e p/ kg of beef)

def average_beef_intensity_kgCO2e_per_kg(
    type_shares: dict,
    tCO2e_per_head: dict,
    edible_kg_per_head: dict,
) -> float:
    """
    Compute average beef emissions intensity
    (kg CO2e per kg edible beef).

    Method:
    - Convert lifetime emissions per head to kg CO2e
    - Divide by edible yield per head
    - Weight by cattle-type slaughter shares
    """

    intensity = 0.0

    for cattle_type, share in type_shares.items():
        # Convert tonnes CO2e EF's to kg
        kgCO2e_per_head = tCO2e_per_head[cattle_type] * 1000
        # Calculate kg CO2e p/ kg beef by cattle type
        kgCO2e_per_kg_beef = ( 
            kgCO2e_per_head / edible_kg_per_head[cattle_type]
        )
        # Weight cattle-specific emissions intensity by slaughter share
        # to obtain an average emissions intensity per kg of beef 
        intensity += share * kgCO2e_per_kg_beef

    return intensity

# Calculate CO2e p/ kg of beef if emissions are unmitigated
US_INTENSITY_UNMITIGATED = average_beef_intensity_kgCO2e_per_kg(
    BEEF_TYPE_SHARES,
    BEEF_TYPE_EF_UNMITIGATED,
    EDIBLE_KG_PER_HEAD,
)

# Calculate CO2e p/ kg of beef if emissions are mitigated
US_INTENSITY_MITIGATED = average_beef_intensity_kgCO2e_per_kg(
    BEEF_TYPE_SHARES,
    BEEF_TYPE_EF_MITIGATED,
    EDIBLE_KG_PER_HEAD,
)

print(f"Avg beef intensity (unmitigated): {US_INTENSITY_UNMITIGATED:.1f} kg CO2e/kg beef")
print(f"Avg beef intensity (mitigated):   {US_INTENSITY_MITIGATED:.1f} kg CO2e/kg beef")


# %%
# --------------------------
# 4. Calculate emissions budget
# --------------------------
print("Calculating national beef emissions...")

def national_emissions_Mt(percap_kg_yr, intensity_kgCO2e_per_kg, population):
    """
    Compute national annual emissions implied by beef consumption

    Parameters
    ----------
    percap_kg_yr : float
        Per-capita beef consumption (kg/person/year)
    intensity_kgCO2e_per_kg : float
        Beef emissions intensity (kg CO2e/kg beef)
    population : int
        National population (persons)

    Returns
    -------
    float
        National emissions (Mt CO2e/year)
    """
    return (percap_kg_yr * intensity_kgCO2e_per_kg * population) / 1e9

# Observed baseline emissions (current consumption)
baseline_Mt_un = national_emissions_Mt(
    percap_kg_yr_baseline,
    US_INTENSITY_UNMITIGATED,
    us_pop_fallback,
)

# Diet-consistent emissions (EAT-Lancet benchmark)
eat_lancet_kg_yr = BEEF_TARGET_G_PER_DAY * 365 / 1000

eat_lancet_Mt_un = national_emissions_Mt(
    eat_lancet_kg_yr,
    US_INTENSITY_UNMITIGATED,
    us_pop_end,
)

eat_lancet_Mt_m = national_emissions_Mt(
    eat_lancet_kg_yr,
    US_INTENSITY_MITIGATED,
    us_pop_end,
)

print(f"Current baseline beef emissions (unmitigated): "
      f"{baseline_Mt_un:.2f} Mt CO2e/year")

print(f"Implied emissions at EAT-Lancet diet (unmitigated): "
      f"{eat_lancet_Mt_un:.2f} Mt CO2e/year")

print(f"Implied emissions at EAT-Lancet diet (mitigated):   "
      f"{eat_lancet_Mt_m:.2f} Mt CO2e/year")


# %%
# --------------------------
# 5. Glidepaths and plot
# --------------------------
print("Creating glidepath...")

years = np.arange(2019, END_YEAR + 1)

glide = pd.DataFrame({
    "Year": years,
    "EL-D_Unmitigated_Budget": np.linspace(
        baseline_Mt_un,
        eat_lancet_Mt_un,
        len(years),
    ),
    "EL-D_Mitigated_Budget": np.linspace(
        baseline_Mt_un,
        eat_lancet_Mt_m,
        len(years),
    ),
})

plt.figure(figsize=(9, 5))

plt.plot(
    glide["Year"],
    glide["EL-D_Unmitigated_Budget"],
    label="Unmitigated production",
)

plt.plot(
    glide["Year"],
    glide["EL-D_Mitigated_Budget"],
    linestyle="--",
    label="Mitigated production",
)

plt.xlabel("Year")
plt.ylabel("Mt CO₂e per year")
plt.title("U.S. Beef Non-CO₂ Emissions Glidepath\n(EAT-Lancet Diet Benchmark)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.tight_layout()
plt.savefig(PLOTS_SVG)
print("Saved histogram figure.")

# %%
# --------------------------
# 6. Save file
# --------------------------
print("Saving file...")
glide.to_csv(OUT_CSV, index=False)
# %%
