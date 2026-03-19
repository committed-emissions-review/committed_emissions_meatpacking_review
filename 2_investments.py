"""
2_financial_investments.py

Purpose:
--------
Identify CAPEX investment episodes from plant-year measurements and capacity changes.

Inputs:
-------
data/processed/2_meatpacking_measurements_capacity.csv

Outputs:
--------
data/output/2_final_investments.csv
plots/change_thresholds-SI-Fig3.svg

Method:
-------
- Compute year-over-year deltas in building footprint and capacity
- Filter out noise in building measurements and determine MAD threshold
- Flag magnitude hits using MAD-based threshold (k=0.1)
- Require persistence for >=3 years
- Group hits into investment episodes within 2-year windows

See Methods and Supplementary Information (Section 4) for details.
"""

# %%
# ----------------------
# Imports and parameters
# ----------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from pathlib import Path

print("Loading parameters...")
ROOT = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "data" / "processed" / "2_meatpacking_measurements_capacity.csv"

OUTPUT_DIR = ROOT / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = OUTPUT_DIR / "2_final_investments.csv"

PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_SVG = PLOTS_DIR / "change_thresholds-SI-Fig3.svg"

# PARAMETERS
BUILDING_NOISE = 1000       # m^2 - for removing measurement noise from effecting the MAD threshold
K_MAD = 0.1                 # k's of .1 to 3 were tested and results cross-referenced with press releases/reports of actual investments to determine k = .1 as most suitable
MAD_SCALE = 1.4826          # scaling constant making MAD comparable to a standard deviation
MIN_PERSIST_YEARS = 3       # a spatial/capcity change must persist for three years to be considered an investment event
EPISODE_WINDOW_YEARS = 2    # Time window (in years) for grouping multiple hits for the same plant into a single investment event

# MAD helper
# This computes the Median Absolute Deviation (MAD) of an input array - the typical distance of an observation from the median.
# The MAD was used used to compute the thresholds above which a change in either the spatial footprint or the capacity was flagged as an investment event.
def mad(arr):
    arr = np.asarray(arr[~np.isnan(arr)])
    if arr.size == 0:
        return 0.0
    med = np.median(arr)
    return np.median(np.abs(arr - med))

# %%
# ----------------------
# 1. Load and clean file
# ----------------------
print("Importing the data...")

c = pd.read_csv(INPUT_CSV)

# clean canonical columns
c["_entity"] = c["establishment_id"].astype(str)
c["_year"] = pd.to_numeric(c["year"], errors="coerce").astype("Int64")
c["_capacity"] = pd.to_numeric(c["capacity_daily"], errors="coerce")
c["_capacity_log"] = np.log(c["capacity_daily"].clip(lower=1e-12))
c["_building_sq_m"] = pd.to_numeric(c["building_sq_m"], errors="coerce")

work = (
    c[["_entity", "_year", "_capacity", "_capacity_log", "_building_sq_m"]]
    .sort_values(["_entity", "_year"])
    .reset_index(drop=True)
)

print("Number of Plants:", work["_entity"].nunique())

# %%
# --------------------------
# 2. Compute 1y & 2y changes
# --------------------------
print("Computing year-over-year and 2-year changes...")

rows = []
for ent, g in work.groupby("_entity", sort=False):
    g = g.sort_values("_year").copy()

    years = range(int(g["_year"].min()), int(g["_year"].max()) + 1)
    gf = g.set_index("_year").reindex(years)
    gf["_entity"] = ent

    cap_log = gf["_capacity_log"]
    b = gf["_building_sq_m"]

    gf["log_cap_delta"] = cap_log.diff(1)
    gf["log_cap_delta_2y"] = cap_log.diff(2)

    gf["bldg_delta"] = b.diff(1)
    gf["bldg_delta_2y"] = b.diff(2)

    out = gf.reset_index().rename(columns={"index": "_year"})
    rows.append(out)

work_changes = (
    pd.concat(rows, ignore_index=True)
    .sort_values(["_entity", "_year"])
    .reset_index(drop=True)
)

# %%
# ---------------------------
# 3. Determine MAD thresholds
# ---------------------------
print("Computing MAD thresholds and generating histogram figure...")

bins = 60

cols = ["log_cap_delta", "log_cap_delta_2y", "bldg_delta", "bldg_delta_2y"]
work_changes[cols] = work_changes[cols].clip(lower=0)

thr_dict = {}
diag_rows = []

for col in cols:
    s = work_changes[col]
    pool = (s[s >= BUILDING_NOISE] if col.startswith("bldg") else s[s > 0]).dropna()

    if pool.empty:
        thr_dict[col] = np.nan
        diag_rows.append((col, 0, np.nan, np.nan, np.nan))
        continue

    med = float(np.median(pool))
    mad_pos = float(mad(pool))
    thr_val = med if mad_pos == 0 else med + K_MAD * MAD_SCALE * mad_pos

    thr_dict[col] = thr_val
    diag_rows.append((col, len(pool), med, mad_pos, thr_val))

diag_df = pd.DataFrame(diag_rows, columns=["variable","n_positive_used","median_pos","mad_pos","threshold"])
print(diag_df.to_string(index=False))


# %%
# ------------------------------------------------------------
# 4. Create delta histogram plot
# ------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.ravel()

median_map = dict(zip(diag_df["variable"], diag_df["median_pos"]))

for ax, col in zip(axes, cols):
    s = work_changes[col]
    is_bldg = col.startswith("bldg")
    is_2y = col.endswith("_2y")

    pos = (s[s >= BUILDING_NOISE] if is_bldg else s[s > 0]).dropna()
    if pos.empty:
        ax.set_title(f"{col} (no positive data)")
        ax.axis("off")
        continue

    med = float(median_map.get(col, np.nan))
    thr = float(thr_dict.get(col, np.nan))

    if is_bldg:
        plot_vals = pos.values
        xlabel = "Two-Year building area change (m²)" if is_2y else "Building area change (m²)"
        med_plot, thr_plot = med, thr
    else:
        plot_vals = np.expm1(pos.values) * 100.0
        xlabel = "Two-Year % capacity change" if is_2y else "Year-over-Year % capacity change"
        med_plot = np.expm1(med) * 100.0 if not np.isnan(med) else np.nan
        thr_plot = np.expm1(thr) * 100.0 if not np.isnan(thr) else np.nan

    ax.hist(plot_vals, bins=bins, linewidth=0.5)
    drew = False
    if not np.isnan(med_plot):
        ax.axvline(med_plot, linestyle=":", linewidth=1.5, label="median", zorder=10)
        drew = True
    if not np.isnan(thr_plot):
        ax.axvline(thr_plot, linestyle="--", linewidth=1.5, label=f"threshold (k={K_MAD})", zorder=11)
        drew = True

    ax.set(title=col, xlabel=xlabel, ylabel="Frequency")
    if drew:
        ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_SVG)
plt.close(fig)
print("Saved histogram figure.")


# %%
# --------------------------
# 5. Magnitude hits
# --------------------------
print("Indentifying which plants had a delta above the threshold...")

use_cols = [c for c in cols if np.isfinite(thr_dict.get(c, np.nan))]

if not use_cols:
    work_changes["mag_hit"] = False
    work_changes["which_hit"] = ""
else:
    # boolean hit matrix: rows x cols
    hit_df = pd.DataFrame(
        {c: (work_changes[c].fillna(0) >= thr_dict[c]) for c in use_cols},
        index=work_changes.index
    )

    work_changes["mag_hit"] = hit_df.any(axis=1)

    # build which_hit string only for rows with any hit
    which = hit_df.dot(pd.Index(use_cols).to_series().add(",")).str.rstrip(",")
    work_changes["which_hit"] = which.where(work_changes["mag_hit"], "")


# %%
# --------------------------
# 6. Persistence test (require sustained level for >= MIN_PERSIST_YEARS)
# --------------------------
print("Applying persistence test...")

work_changes["persistence_years"] = 0
work_changes["persistent"] = False

for ent, g in work_changes.sort_values(["_entity", "_year"]).groupby("_entity", sort=False):
    g = g.reset_index()  # keep original row indices
    years = g["_year"].to_numpy()
    cap_base = g["_capacity_log"].to_numpy() if "_capacity_log" in g.columns else None
    bldg_base = g["_building_sq_m"].to_numpy() if "_building_sq_m" in g.columns else None

    tiny_tol = 1e-6

    # only evaluate rows that are magnitude hits
    hit_pos = np.flatnonzero(g["mag_hit"].to_numpy())
    for p in hit_pos:
        which = g.at[p, "which_hit"]
        if not which or pd.isna(years[p]):
            continue

        # determine which base series to test based on which_hit
        needs_cap = ("cap_delta" in which) or ("cap_delta_2y" in which) or ("log_cap_delta" in which) or ("log_cap_delta_2y" in which)
        needs_bldg = ("bldg_delta" in which) or ("bldg_delta_2y" in which) or ("building" in which)

        best = 0

        # helper: count consecutive years forward with no drop vs level at p
        if needs_cap and cap_base is not None and not np.isnan(cap_base[p]):
            lvl = cap_base[p]
            cnt = 0
            for i in range(p, len(g)):
                v = cap_base[i]
                if np.isnan(v):
                    break
                if v + tiny_tol >= lvl:
                    cnt += 1
                else:
                    break
            best = max(best, cnt)

        if needs_bldg and bldg_base is not None and not np.isnan(bldg_base[p]):
            lvl = bldg_base[p]
            cnt = 0
            for i in range(p, len(g)):
                v = bldg_base[i]
                if np.isnan(v):
                    break
                if v + tiny_tol >= lvl:
                    cnt += 1
                else:
                    break
            best = max(best, cnt)

        idx0 = g.at[p, "index"]  # original index in work_changes
        work_changes.at[idx0, "persistence_years"] = int(best)
        work_changes.at[idx0, "persistent"] = bool(best >= MIN_PERSIST_YEARS or best == (len(g) - p))


# %%
# --------------------------
# 7. Final hits (magnitude + persistence)
# --------------------------
print("Indentifying final hits...")

meta = [c for c in ['_entity','company','name','state','_year'] if c in work_changes.columns]
cols_out = meta + [c for c in cols if c in work_changes.columns] + ['which_hit','persistence_years','persistent']

hits = work_changes.loc[work_changes['mag_hit'] & work_changes['persistent'], cols_out].copy().sort_values(['_entity','_year'])
print("Persistent hits found:", len(hits))

# %%
# --------------------------
# 8. Episode grouping (merge multi-year rollouts into episodes)
# --------------------------
print("Detecting multi-hit episodes and building episode summary...")

# classify event type from which_hit
w = hits["which_hit"].fillna("").astype(str)
cap = w.str.contains("log_cap_delta")
bldg = w.str.contains("bldg_delta|building_delta_2yr")

hits["_capex_cell"] = np.select(
    [cap & bldg, cap, bldg],
    ["Spatial/Capacity", "Non-Spatial/Capacity", "Spatial/Non-Capacity"],
    default="Non-Spatial/Non-Capacity"
)

# episode ids: within entity, start new episode if gap > window OR type changes
hits = hits.sort_values(["_entity", "_year"]).copy()
gap = hits.groupby("_entity")["_year"].diff().fillna(0)
type_change = hits["_capex_cell"].ne(hits.groupby("_entity")["_capex_cell"].shift())

new_episode = (gap > EPISODE_WINDOW_YEARS) | type_change
hits["_episode_id"] = new_episode.groupby(hits["_entity"]).cumsum().astype(int)

hits["_episode_global"] = hits["_entity"].astype(str) + "_" + hits["_episode_id"].astype(str)

base_summary = (hits.groupby(["_entity", "_episode_id"], sort=False)
                .agg(start_year=("_year", "min"),
                     end_year=("_year", "max"),
                     n_hits=("_year", "size"))
                .reset_index())

investments = base_summary.merge(
    hits.groupby(["_entity", "_episode_id"], sort=False)["_capex_cell"].agg(list).reset_index(),
    on=["_entity", "_episode_id"],
    how="left"
)
investments["types"] = investments["_capex_cell"].apply(lambda xs: ",".join(sorted(set(xs))) if isinstance(xs, list) else "")

print(f"Built episode summary with {len(investments)} episodes.")

# %%
# --------------------------
# 9. Name new plant openings (first observed year >= 2005)
# --------------------------
print("Naming 'opening' for plants with first observed year >= 2005...")

# plants with first observed year >= 2005
plants_2005_plus = (
    work_changes.groupby("_entity", sort=False)["_year"].min()
    .rename("first_year")
    .reset_index()
    .query("first_year >= 2005")
)

inv_cols = investments.columns.tolist()
list_cols = [c for c in inv_cols if investments[c].dropna().map(type).eq(list).any()]

n_open = len(plants_2005_plus)

# initialize empty rows matching investments schema
openings_df = pd.DataFrame(
    {c: ([[]] * n_open if c in list_cols else [np.nan] * n_open) for c in inv_cols}
)

# required identifiers / flags
openings_df["_entity"] = plants_2005_plus["_entity"].values
openings_df["_episode_id"] = -1
openings_df["n_hits"] = 0
openings_df["types"] = "Opening"

# anchor openings in year space
if "start_year" in inv_cols:
    openings_df["start_year"] = plants_2005_plus["first_year"].values
if "end_year" in inv_cols:
    openings_df["end_year"] = plants_2005_plus["first_year"].values

# capex cell label
if "_capex_cell" in inv_cols:
    if "_capex_cell" in list_cols:
        openings_df["_capex_cell"] = [["Opening"]] * n_open
    else:
        openings_df["_capex_cell"] = "Opening"

# append openings and sort
investments = (
    pd.concat([investments, openings_df], ignore_index=True)
    .sort_values([c for c in ["_entity", "start_year", "_episode_id"] if c in inv_cols])
    .reset_index(drop=True)
)

print("Number of openings added:", n_open)

# %%
# --------------------------
# 10. Computetotal change per episode
# --------------------------
print("Computing episode sums and merging into investments...")

measures = ["log_cap_delta", "log_cap_delta_2y", "bldg_delta", "bldg_delta_2y"]

hits["_entity"] = hits["_entity"].astype(str)
investments["_entity"] = investments["_entity"].astype(str)

episode_sums = hits.groupby(["_entity", "_episode_id"], sort=False)[measures].sum(min_count=1).reset_index()
investments = investments.merge(episode_sums, on=["_entity", "_episode_id"], how="left")

# %%
# --------------------------
# 11. Prepare inv_keys (establishment_id, end_year, types + deltas) and merge with capacity rows
# --------------------------
print("Preparing final merged investments table...")

delta_cols = ["log_cap_delta", "log_cap_delta_2y", "bldg_delta", "bldg_delta_2y"]

# episode-level keys by plant and end_year
inv_keys = (
    investments.dropna(subset=["end_year", "_entity"])
        .assign(establishment_id=investments["_entity"].astype(str))
        .groupby(["establishment_id", "end_year"], as_index=False)
        .agg(
            types=("types", lambda s: ",".join(sorted(set(s)))),
            **{c: (c, "max") for c in delta_cols}
        )
)

# prepare capacity-year table
capacity_prepped = c.assign(
    establishment_id=c["establishment_id"].astype(str),
    year=pd.to_numeric(c["year"], errors="coerce")
)

capacity_invest_years = (
    capacity_prepped.merge(
        inv_keys,
        left_on=["establishment_id", "year"],
        right_on=["establishment_id", "end_year"],
        how="inner"
    )
    .drop(columns=[
        "end_year",
        "_entity",
        "_year",
        "_capacity",
        "_capacity_log",
        "_building_sq_m"
    ], errors="ignore")
)

print(
    f"Final investments: {len(capacity_invest_years)} | "
    f"by type: {capacity_invest_years['types'].value_counts().to_dict()}"
)

# %%
# --------------------------
# 12. Write final file(s)
# --------------------------
capacity_invest_years.to_csv(OUTPUT_CSV, index=False)
print("Wrote final investments to:", OUTPUT_CSV)

# %%
