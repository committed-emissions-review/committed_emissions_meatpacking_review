"""
1_filling_measurements_capacity.py

Purpose:
--------
Take the measurements from meatpacking polygons and fill in years where measurements are missing
because a high-resolution satellite image was not available in Google Earth Engine for that year.

Inputs:
-------
data/raw_inputs/1_meatpacking_measurements_raw.csv
data/processed/1_gap_changepoints_summary.csv  <- see sample_change_detection.py for how this was constructed
data/raw_inputs/1_capacity_cbw_only.csv
data/raw_inputs/1_investments.csv

Outputs:
--------
data/output/1_meatpacking_measurements_capacity.csv

"""

# %%
# ----------------------
# Imports and parameters
# ----------------------

from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

print("Loading parameters...")
ROOT = Path(__file__).resolve().parent

RAW_DATA = ROOT / "data" / "raw_inputs" / "1_meatpacking_measurements_raw.csv"
CHANGE_YEARS = ROOT / "data" / "processed" / "1_gap_changepoints_summary.csv"
CAPACITY = ROOT / "data" / "raw_inputs" / "1_capacity_cbw_only.csv"
EVENTS = ROOT / "data" / "raw_inputs" / "1_investments.csv"

OUTPUT = ROOT / "data" / "output" / "1_meatpacking_measurements_capacity.csv"

STATE_COL = "state"
NAME_COL = "name"

ID_COL = "establishment_id"
YEAR_COL = "year"

MEASUREMENT_COLS = [
    "building_sq_m",
    "parking_sq_m",
    "ponds_sq_m",
    "trucks_sq_m"
]

NOISE_THRESHOLD = 1000
TOL = 1e-6

# %%
# ----------------------
# 1. Load and sort
# ----------------------

df = pd.read_csv(RAW_DATA)
df[ID_COL] = df[ID_COL].astype(str).str.strip()
df = df.sort_values([ID_COL, YEAR_COL]).reset_index(drop=True)

print("Loaded rows:", len(df))


# %%
# ---------------------------------------------------------------------
# 2. Compute year-over-year absolute changes
# ---------------------------------------------------------------------

for col in MEASUREMENT_COLS:

    change_col = f'{col}_abs_change'

    df[change_col] = (
        df.groupby(ID_COL)[col]
          .transform(lambda x: x - x.ffill().shift())
    )

    df.loc[df[change_col].abs() < TOL, change_col] = 0

# %%
# ---------------------------------------------------------------------
# 3. Fill STABLE gaps (no change across gap)
# ---------------------------------------------------------------------

df = df.sort_values([ID_COL, YEAR_COL]).reset_index(drop=True)

for col in MEASUREMENT_COLS:

    change_col = f'{col}_abs_change'

    for est, g in df.groupby(ID_COL):

        g = g.sort_values(YEAR_COL)
        obs_idx = g[g[col].notna()].index.to_list()

        for k in range(len(obs_idx) - 1):

            i_prev = obs_idx[k]
            i_next = obs_idx[k + 1]

            if (i_next - i_prev) <= 1:
                continue

            later_change = df.at[i_next, change_col] if change_col in df.columns else np.nan

            if pd.notna(later_change) and abs(later_change) <= TOL:

                fill_val = df.at[i_next, col]
                to_fill_idx = list(range(i_prev + 1, i_next))

                if len(to_fill_idx) > 0:
                    df.loc[to_fill_idx, col] = fill_val

# %%
# ---------------------------------------------------------------------
# 4. RECOMPUTE ABS CHANGE
# ---------------------------------------------------------------------

df = df.sort_values([ID_COL, YEAR_COL]).reset_index(drop=True)

for col in MEASUREMENT_COLS:

    change_col = f'{col}_abs_change'

    df[change_col] = (
        df.groupby(ID_COL)[col]
          .transform(lambda x: x - x.ffill().shift())
    )

    df.loc[df[change_col].abs() < TOL, change_col] = 0

# %%
# ---------------------------------------------------------------------
# 5. Flag JUMP vs NOISE
# ---------------------------------------------------------------------

df_flag = df.copy()

for col in MEASUREMENT_COLS:

    change_col = f'{col}_abs_change'
    flag_col = f'{col}_flag'

    df_flag[flag_col] = np.where(
        df_flag[change_col].isna() | (df_flag[change_col] == 0),
        '',
        np.where(df_flag[change_col].abs() > NOISE_THRESHOLD, 'jump', 'noise')
    )

# %%
# ---------------------------------------------------------------------
# 6. Fill NOISE gaps via linear interpolation
# ---------------------------------------------------------------------

df = df_flag.copy()
df = df.sort_values([ID_COL, YEAR_COL]).reset_index(drop=True)

for col in MEASUREMENT_COLS:

    flag_col = f'{col}_flag'
    filled_col = f'{col}_filled'

    df[filled_col] = pd.Series([None] * len(df), index=df.index, dtype='object')

    groups_out = []

    for est, g in df.groupby(ID_COL, sort=False):

        g = g.sort_values(YEAR_COL).reset_index().rename(columns={'index': 'orig_index'})
        observed_pos = g[g[col].notna()].index.to_list()

        for k in range(len(observed_pos) - 1):

            p_prev = observed_pos[k]
            p_next = observed_pos[k + 1]

            if (p_next - p_prev) <= 1:
                continue

            next_flag = g.at[p_next, flag_col] if flag_col in g.columns else None

            if pd.notna(next_flag) and next_flag == 'noise':

                val_prev = g.at[p_prev, col]
                val_next = g.at[p_next, col]
                year_prev = g.at[p_prev, YEAR_COL]
                year_next = g.at[p_next, YEAR_COL]

                if pd.isna(val_prev) or pd.isna(val_next) or pd.isna(year_prev) or pd.isna(year_next):
                    continue
                if year_next == year_prev:
                    continue

                to_fill_pos = list(range(p_prev + 1, p_next))
                if len(to_fill_pos) == 0:
                    continue

                years_fill = g.loc[to_fill_pos, YEAR_COL].astype(float)
                frac = (years_fill - float(year_prev)) / (float(year_next) - float(year_prev))
                interp_vals = float(val_prev) + (float(val_next) - float(val_prev)) * frac.values

                g.loc[to_fill_pos, col] = interp_vals
                g.loc[to_fill_pos, filled_col] = 'interp_noise'

        groups_out.append(g.set_index('orig_index'))

    df = pd.concat(groups_out).sort_index().reset_index(drop=True)

df_filled = df.copy()


measurements = df_filled.drop(columns=[
    'building_sq_m_filled',
    'parking_sq_m_filled',
    'ponds_sq_m_filled',
    'trucks_sq_m_filled'
])

# %%
# ---------------------------------------------------------------------
# 7. Create gap dataframe (for jump identification)
# ---------------------------------------------------------------------

MEASURES = [
    ("building_sq_m", "building_sq_m_abs_change"),
    ("trucks_sq_m",   "trucks_sq_m_abs_change"),
    ("parking_sq_m",  "parking_sq_m_abs_change"),
]

df_all = measurements.copy()
df_all[YEAR_COL] = df_all[YEAR_COL].astype(int)

rows = []

for val_col, abs_col in MEASURES:

    measure_name = val_col.replace("_sq_m","")

    for plant_id, g in tqdm(df_all.groupby(ID_COL), desc=f"plants for {measure_name}"):

        g = g.sort_values(YEAR_COL).reset_index(drop=True)
        measured_idx = np.where(~pd.isna(g[val_col].values))[0]

        if len(measured_idx) < 2:
            continue

        for k in range(len(measured_idx)-1):

            i = int(measured_idx[k])
            j = int(measured_idx[k+1])

            y_before = int(g.loc[i, YEAR_COL])
            y_after = int(g.loc[j, YEAR_COL])
            gap_years = (y_after - y_before - 1)

            if gap_years <= 0:
                continue

            value_before = float(g.loc[i, val_col]) if not pd.isna(g.loc[i, val_col]) else np.nan
            value_after  = float(g.loc[j, val_col]) if not pd.isna(g.loc[j, val_col]) else np.nan

            abs_change_val = g.loc[j, abs_col] if abs_col in g.columns else np.nan

            delta = np.nan
            if not pd.isna(abs_change_val):
                try:
                    delta = float(abs_change_val)
                except Exception:
                    delta = np.nan
            else:
                if (not pd.isna(value_before)) and (not pd.isna(value_after)):
                    delta = float(value_after - value_before)

            state = g.loc[i, STATE_COL] if STATE_COL in g.columns else None
            name  = g.loc[i, NAME_COL]  if NAME_COL in g.columns  else None

            rows.append({
                "establishment_id": plant_id,
                "state": state,
                "name": name,
                "measure": measure_name,
                "value_col": val_col,
                "abs_change_col": abs_col,
                "year_before": y_before,
                "year_after": y_after,
                "gap_years": gap_years,
                "value_before": value_before,
                "value_after": value_after,
                "delta_m2": delta
            })

gaps_df = pd.DataFrame(rows)

cols = [
    "establishment_id","state","name","measure",
    "year_before","year_after","gap_years",
    "value_before","value_after","delta_m2",
    "value_col","abs_change_col"
]

gaps_df = gaps_df[cols]

# %%
# ---------------------------------------------------------------------
# 8. IDENTIFY JUMP YEARS WITH CHANGE DETEECTION
# ---------------------------------------------------------------------
# To replicate a sample of this portion, reference sample_change_detection.py

# %%
# ------------------------------------------------------------
# 9. APPLY CHANGE YEARS TO FILL MEASUREMENT GAPS
# ------------------------------------------------------------

def apply_change_year_filling(measurements, gaps, jumps_path):

    measurements = measurements.copy()
    gaps = gaps.copy()
    jumps = pd.read_csv(jumps_path)

    # -------------------------
    # FIX COLUMN NAMES
    # -------------------------
    jumps = jumps.rename(columns={
        'establishm': 'establishment_id',
        'change_typ': 'measure'
    })

    # -------------------------
    # CLEAN + ALIGN KEYS
    # -------------------------
    measurements['establishment_id'] = measurements['establishment_id'].astype(str)
    measurements['year'] = measurements['year'].astype(int)

    gaps['establishment_id'] = gaps['establishment_id'].astype(str)
    jumps['establishment_id'] = jumps['establishment_id'].astype(str)

    # -------------------------
    # EXTRACT YEAR RANGE
    # -------------------------
    jumps[['start_year','end_year']] = (
        jumps['years_range']
        .astype(str)
        .str.replace('(', '', regex=False)
        .str.replace(')', '', regex=False)
        .str.split(',', expand=True)
        .astype(float)
        .astype('Int64')
    )

    # -------------------------
    # MERGE CHANGE YEARS INTO GAPS
    # -------------------------
    gaps = gaps.merge(
        jumps[['establishment_id','measure','start_year','end_year','consensus_change_year']],
        how='left',
        left_on=['establishment_id','measure','year_before','year_after'],
        right_on=['establishment_id','measure','start_year','end_year']
    )

    gaps = gaps.drop(columns=['start_year','end_year'])

    # -------------------------
    # MAP MEASURE → COLUMN
    # -------------------------
    measure_to_col = {
        'building': 'building_sq_m',
        'trucks': 'trucks_sq_m',
        'parking': 'parking_sq_m'
    }

    out = measurements.sort_values(['establishment_id','year']).copy()

    # -------------------------
    # APPLY GAPWISE FILLING
    # -------------------------
    for _, gap in gaps.iterrows():

        est = gap['establishment_id']
        measure = gap['measure']

        if measure not in measure_to_col:
            continue

        col = measure_to_col[measure]

        y0 = int(gap['year_before'])
        y1 = int(gap['year_after'])

        change_year = gap.get('consensus_change_year', None)

        if pd.isna(change_year):
            continue

        change_year = int(change_year)

        mask = out['establishment_id'] == est
        group = out.loc[mask].sort_values('year').reset_index(drop=True).copy()

        series = group[col].astype(float)

        ffill = series.ffill()
        bfill = series.bfill()

        pre = (group['year'] >= y0) & (group['year'] < change_year)
        post = (group['year'] >= change_year) & (group['year'] <= y1)

        group.loc[pre, col] = ffill.loc[pre]
        group.loc[post, col] = bfill.loc[post]

        out.loc[group.index, col] = group[col]

    return out

# %%
# ------------------------------------------------------------
# 10. APPLY CHANGE YEAR FILLING
# ------------------------------------------------------------

df_final = apply_change_year_filling(
    measurements=measurements,
    gaps=gaps_df,
    jumps_path=CHANGE_YEARS
)

meas_cols = [c for c in df_final.columns if c.endswith('_sq_m')]

df_final = df_final.sort_values(['establishment_id','year'])

df_final[meas_cols] = (
    df_final.groupby('establishment_id')[meas_cols]
    .ffill()
)

print("Applied change-year-based filling.")

# %%
# ------------------------------------------------------------
# 1. LOAD + CLEAN CAPACITY
# ------------------------------------------------------------

capacity = pd.read_csv(CAPACITY)

# clean headers
capacity.columns = capacity.columns.str.strip()

# drop irrelevant columns if present
capacity = capacity.drop(
    columns=[c for c in ['state', 'city', 'corn', 'grass', 'type'] if c in capacity.columns],
    errors='ignore'
)

# normalize types
capacity['establishment_id'] = capacity['establishment_id'].astype(str).str.strip()
capacity['year'] = pd.to_numeric(capacity['year'], errors='coerce').astype('Int64')

for col in ['source', 'company', 'establishment_name']:
    if col in capacity.columns:
        capacity[col] = capacity[col].astype('string').str.strip()

# deduplicate plant-year
capacity = capacity.drop_duplicates(['establishment_id', 'year'], keep='first')

print("Loaded capacity rows:", len(capacity))

# %%
# ------------------------------------------------------------
# 2. MERGE CAPACITY WITH MEASUREMENTS
# ------------------------------------------------------------

def clean_id(series):
    return (
        pd.to_numeric(series, errors='coerce')
        .astype('Int64')
        .astype(str)
        .str.strip()
    )

df_cap = df_final.copy()

df_cap['establishment_id'] = clean_id(df_cap['establishment_id'])
capacity['establishment_id'] = clean_id(capacity['establishment_id'])

df_cap['year'] = pd.to_numeric(df_cap['year'], errors='coerce').astype('Int64')
capacity['year'] = pd.to_numeric(capacity['year'], errors='coerce').astype('Int64')

capacity_merged = df_cap.merge(
    capacity,
    on=['establishment_id', 'year'],
    how='left'
)

print("Merged rows:", len(capacity_merged))
print("Non-null capacity:", capacity_merged['capacity_daily'].notna().sum())

# %%
# ------------------------------------------------------------
# 3. FILL STABLE GAPS (EQUAL ENDPOINTS)
# ------------------------------------------------------------

cm = capacity_merged.copy()

cm['capacity_daily'] = (
    cm['capacity_daily']
    .astype(str)
    .str.replace(",", "", regex=False)
)
cm['capacity_daily'] = pd.to_numeric(cm['capacity_daily'], errors='coerce')

cm = cm.sort_values(['establishment_id', 'year'])

for est, g in cm.groupby('establishment_id'):

    g = g.sort_values('year')
    obs = g[g['capacity_daily'].notna()]

    for i in range(len(obs) - 1):

        a = obs.iloc[i]
        b = obs.iloc[i+1]

        if (b.year - a.year) <= 1:
            continue

        if pd.notna(a.capacity_daily) and pd.notna(b.capacity_daily) and np.isclose(a.capacity_daily, b.capacity_daily):

            mask = (
                (cm['establishment_id'] == est) &
                (cm['year'] > a.year) &
                (cm['year'] < b.year) &
                (cm['capacity_daily'].isna())
            )

            cm.loc[mask, 'capacity_daily'] = a.capacity_daily

print("Stable gap filling complete.")

# %%
# ------------------------------------------------------------
# 4. FLAG JUMP VS NOISE
# ------------------------------------------------------------

cm['flag'] = np.nan

for est, g in cm.groupby('establishment_id'):

    g = g.sort_values('year')
    obs = g[g['capacity_daily'].notna()]

    if len(obs) < 2:
        continue

    prev = obs['capacity_daily'].shift()
    year_gap = obs['year'] - obs['year'].shift()
    delta = (obs['capacity_daily'] - prev).abs()

    mask = year_gap > 1

    cm.loc[obs.index[mask & (delta > 100)], 'flag'] = 'jump'
    cm.loc[obs.index[mask & (delta <= 100)], 'flag'] = 'noise'

print("Jump/noise classification complete.")

# %%
# ------------------------------------------------------------
# 5. FILL NOISE GAPS (AVERAGE)
# ------------------------------------------------------------

for est, g in cm.groupby('establishment_id'):

    g = g.sort_values('year')
    obs = g[g['capacity_daily'].notna()]

    for i in range(1, len(obs)):

        curr = obs.iloc[i]
        prev = obs.iloc[i-1]

        if curr.flag != 'noise':
            continue

        if (curr.year - prev.year) <= 1:
            continue

        fill_val = (curr.capacity_daily + prev.capacity_daily) / 2

        mask = (
            (cm['establishment_id'] == est) &
            (cm['year'] > prev.year) &
            (cm['year'] < curr.year) &
            (cm['capacity_daily'].isna())
        )

        cm.loc[mask, 'capacity_daily'] = fill_val
        cm.loc[mask, 'flag'] = 'filled_noise'

print("Noise gap filling complete.")

# %%
# ------------------------------------------------------------
# 6. FILL EVENT-BASED GAPS
# ------------------------------------------------------------

events = pd.read_csv(EVENTS)

events['year'] = events['year'].astype(int)
cm['year'] = cm['year'].astype(int)

events['establishment_id'] = clean_id(events['establishment_id'])
cm['establishment_id'] = clean_id(cm['establishment_id'])

cm = cm.merge(
    events[['establishment_id', 'year', 'type']],
    on=['establishment_id', 'year'],
    how='left'
)

for est, g in cm.groupby('establishment_id'):

    g = g.sort_values('year')
    obs = g[g['capacity_daily'].notna()]

    for _, row in g[g['type'].notna()].iterrows():

        y = row['year']

        prev = obs[obs['year'] < y].tail(1)
        next_ = obs[obs['year'] > y].head(1)

        if not prev.empty:
            pv = prev['capacity_daily'].values[0]
            py = prev['year'].values[0]

            mask = (
                (cm['establishment_id'] == est) &
                (cm['year'] >= py) &
                (cm['year'] < y) &
                (cm['capacity_daily'].isna())
            )
            cm.loc[mask, 'capacity_daily'] = pv

        if not next_.empty:
            nv = next_['capacity_daily'].values[0]
            ny = next_['year'].values[0]

            mask = (
                (cm['establishment_id'] == est) &
                (cm['year'] >= y) &
                (cm['year'] < ny) &
                (cm['capacity_daily'].isna())
            )
            cm.loc[mask, 'capacity_daily'] = nv

print("Event-based filling complete.")

# %%
# ------------------------------------------------------------
# 7. FINAL FORWARD FILL
# ------------------------------------------------------------

cm = cm.sort_values(['establishment_id', 'year'])

cm['capacity_daily'] = (
    cm.groupby('establishment_id')['capacity_daily']
    .ffill()
)

print("Final forward fill complete.")

# %%
# ------------------------------------------------------------
# MANUALLY ADD NEW PLANT OPENINGS
# ------------------------------------------------------------
# These are manually added since historical satellite imagery was not available at time of data processing

new_rows = [
    {
        'state': 'nebraska',
        'establishment_id': '6168099',
        'company': 'Sustainable Beef',
        'name': 'Sustainable Beef',
        'year': 2024,
        'building_sq_m': pd.NA,
        'trucks_sq_m': pd.NA,
        'parking_sq_m': pd.NA,
        'ponds_sq_m': pd.NA,
        'capacity_daily': 1500,
    },
    {
        'state': 'missouri',
        'establishment_id': '6167739',
        'company': 'American Foods Group',
        'name': "American Foods Group",
        'year': 2024,
        'building_sq_m': pd.NA,
        'trucks_sq_m': pd.NA,
        'parking_sq_m': pd.NA,
        'ponds_sq_m': pd.NA,
        'capacity_daily': 2400,
    }
]

new_df = pd.DataFrame(new_rows)

cm = pd.concat([cm, new_df], ignore_index=True)

print("Added new plant openings.")

# %%
# ------------------------------------------------------------
# 8. SAVE FINAL OUTPUT
# ------------------------------------------------------------

cm = cm.drop(columns=['building_sq_m_abs_change',
                      'parking_sq_m_abs_change',
                      'ponds_sq_m_abs_change',
                      'trucks_sq_m_abs_change',
                      'building_sq_m_flag',
                      'parking_sq_m_flag',
                      'ponds_sq_m_flag',
                      'trucks_sq_m_flag',
                      'company',
                      'establishment_name',
                      'flag',
                      'type',
                      'source',
                      'filled_event_prev_span',
                      'filled_event_next_span'], errors='ignore')

cm = cm[cm['capacity_daily'].notna()].copy()
cm = cm.sort_values(['establishment_id','year'])

cm.to_csv(OUTPUT, index=False)

print("Saved final capacity dataset.")

# %%
