"""
sample_change_detection.py

Purpose:
--------
This script outlines the process followed to determine the year that the size of a plant changed when there was
a gap in high-resolution imagery. Due to data size, a sample set of polygons for one meatpacking plant is provided in
data/raw_inputs/4143_tyson to which the following script can be applied.

The script follows three stages:
1) create a shapefile of the difference between polygon A's and polygon B's between two years
2) calculate band metrics of the rasters of the change area for each gap year [requires Google Earth Engine asset
authentication to replicate]
3) apply the PELT change detection algorithm to the raster metrics

Inputs:
-------
data/raw_inputs/polygons.zip <-- this is a sample of the raw polygon outlines taken from Google Earth Pro

Outputs:
--------
data/raw_inputs/4143_tyson/GEE_asset/example_changeareas_4143_tyson.shp <-- this is the file that must be uploaded 
into GEE as an asset in order to replicate the script
data/processed/sample_change_detection/building_change_metrics.csv
data/processed/sample_change_detection/building_change_pelt_summary.csv

"""

# %%
# ---------------------------------------------------------------------
# INPUTS
# ---------------------------------------------------------------------

from pathlib import Path
import geopandas as gpd
import pandas as pd
import re
from shapely.ops import unary_union
import zipfile
import uuid
import ee
import pandas as pd
import numpy as np
import ruptures as rpt
import json


# %%
# ---------------------------------------------------------------------
# CONFIG — SINGLE PLANT ONLY
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
PLANT_ROOT = ROOT / "data" / "raw_inputs" / "4143_tyson"

TIF_METRICS = ROOT / "data" / "processed" / "sample_change_detection" / "building_change_metrics.csv"
CHANGE_YEARS = ROOT / "data" / "processed" / "sample_change_detection" / "building_change_metrics.csv"

OUT_CSV = ROOT / "data" / "processed" / "sample_change_detection" / "building_change_pelt_summary.csv"

TARGET_CRS = "EPSG:4326"

MEAS_TYPES = {
    "building": "Building",
    "trucks": "Trucks",
    "parking": "Parking",
    "ponds": "Ponds"
}

YEAR_COL = "year"

FEATURES = ['ndvi_p50', 'swir_red_p50', 'swir1_p50']

PELT_PEN_MULT = 3.0
MIN_YEARS_FOR_PELT = 4


# %%
# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def parse_year(folder_name):
    m = re.match(r"^(\d{4})", folder_name)
    return int(m.group(1)) if m else None


def merge_folder_geometries(folder: Path):

    files = list(folder.glob("*.shp")) + list(folder.glob("*.gpkg")) + list(folder.glob("*.geojson"))
    if not files:
        return None

    gdfs = []
    for f in files:
        g = gpd.read_file(f)
        if g is not None and not g.empty:
            gdfs.append(g)

    if not gdfs:
        return None

    all_gdf = pd.concat(gdfs, ignore_index=True)

    if all_gdf.crs is None:
        all_gdf.set_crs(TARGET_CRS, inplace=True)

    all_gdf = all_gdf.to_crs(TARGET_CRS)

    valid_geoms = [geom for geom in all_gdf.geometry if geom is not None and not geom.is_empty]
    if not valid_geoms:
        return None

    union_geom = unary_union(valid_geoms)
    return gpd.GeoDataFrame({"geometry": [union_geom]}, crs=TARGET_CRS)

# %%
# ---------------------------------------------------------------------
# UNPACK KMZ's
# ---------------------------------------------------------------------

def merge_folder_geometries(folder: Path):

    gdfs = []
    extracted_files = []

    # ---- Handle KMZ ----
    for kmz in folder.glob("*.kmz"):
        try:
            with zipfile.ZipFile(kmz, "r") as z:
                kml_names = [n for n in z.namelist() if n.lower().endswith(".kml")]
                for kml_name in kml_names:
                    temp_name = f"{kmz.stem}_{uuid.uuid4().hex[:6]}.kml"
                    temp_path = folder / temp_name
                    with z.open(kml_name) as src, open(temp_path, "wb") as dst:
                        dst.write(src.read())
                    extracted_files.append(temp_path)
        except Exception:
            continue

    # ---- Read all KML + SHP ----
    for f in list(folder.glob("*.kml")) + extracted_files:
        try:
            g = gpd.read_file(f)
            if g is not None and not g.empty:
                gdfs.append(g)
        except Exception:
            continue

    # Cleanup extracted temp files
    for f in extracted_files:
        try:
            f.unlink()
        except Exception:
            pass

    if not gdfs:
        return None

    all_gdf = pd.concat(gdfs, ignore_index=True)

    if all_gdf.crs is None:
        all_gdf.set_crs(TARGET_CRS, inplace=True)

    all_gdf = all_gdf.to_crs(TARGET_CRS)

    valid_geoms = [geom for geom in all_gdf.geometry if geom and not geom.is_empty]
    if not valid_geoms:
        return None

    union_geom = unary_union(valid_geoms)
    return gpd.GeoDataFrame({"geometry": [union_geom]}, crs=TARGET_CRS)

# %%
# ---------------------------------------------------------------------
# 1. MERGE EACH YEAR / TYPE
# ---------------------------------------------------------------------

year_type_dirs = sorted([d for d in PLANT_ROOT.iterdir() if d.is_dir()])

records = []

for folder in year_type_dirs:

    year = parse_year(folder.name)
    if year is None:
        continue

    for suffix, display in MEAS_TYPES.items():

        if not folder.name.endswith(f"_{suffix}"):
            continue

        merged = merge_folder_geometries(folder)
        if merged is None:
            continue

        records.append({
            "year": year,
            "type": suffix,
            "gdf": merged
        })

print(f"Found {len(records)} merged geometries.")

# %%
# ---------------------------------------------------------------------
# 2. COMPUTE CHANGE AREAS
# ---------------------------------------------------------------------

change_records = []

# group records by measurement type
for suffix in MEAS_TYPES.keys():

    type_records = [r for r in records if r["type"] == suffix]
    type_records = sorted(type_records, key=lambda x: x["year"])

    for i in range(len(type_records) - 1):

        old = type_records[i]
        new = type_records[i+1]

        change = gpd.overlay(new["gdf"], old["gdf"], how="difference")

        if change is None or change.empty:
            continue

        change["start_year"] = old["year"]
        change["end_year"] = new["year"]
        change["change_type"] = suffix

        change_records.append(change)

# %%
# ---------------------------------------------------------------------
# 3. SAVE SINGLE-PLANT OUTPUT
# ---------------------------------------------------------------------

if change_records:

    final = gpd.GeoDataFrame(pd.concat(change_records, ignore_index=True))
    final = final.to_crs("EPSG:4326")

    out_dir = PLANT_ROOT / "4143_tyson" / "GEE_asset"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "example_changeareas_4143_tyson.shp"

    final = final.to_crs("EPSG:4326")  # EE expects WGS84

    final.to_file(out_path, driver="ESRI Shapefile")

    print(f"Saved example output to {out_path}")
else:
    print("No change areas computed.")

# %%
# ------------------------------------------------------------
# BUILDING CHANGE METRIC EXPORT (MATCHES ORIGINAL RAW SCRIPT)
# ------------------------------------------------------------

CHANGE_ASSET = "projects/[ENTER-GEE-ID-HERE]/assets/example_changeareas_4143_tyson"
CHANGE_TYPE = "building"

SCALE = 30
CLOUD_THRESH = 10

COLLECTIONS = [
    {'id': 'LANDSAT/LT05/C02/T1_L2', 'label': 'L5',
     'bands': {'blue':'SR_B1','green':'SR_B2','red':'SR_B3','nir':'SR_B4','swir1':'SR_B5','swir2':'SR_B7'}},
    {'id': 'LANDSAT/LE07/C02/T1_L2', 'label': 'L7',
     'bands': {'blue':'SR_B1','green':'SR_B2','red':'SR_B3','nir':'SR_B4','swir1':'SR_B5','swir2':'SR_B7'}},
    {'id': 'LANDSAT/LC08/C02/T1_L2', 'label': 'L8',
     'bands': {'blue':'SR_B2','green':'SR_B3','red':'SR_B4','nir':'SR_B5','swir1':'SR_B6','swir2':'SR_B7'}}
]

COMMON_BANDS = ['red','green','blue','nir','swir1','swir2']

# ------------------------------------------------------------
# EE INIT
# ------------------------------------------------------------

try:
    ee.Initialize(project="[ENTER-GEE-ID-HERE]")
except:
    ee.Authenticate()
    ee.Initialize(project="[ENTER-GEE-ID-HERE]")

print("Earth Engine initialized.")

# ------------------------------------------------------------
# HELPERS (MATCH ORIGINAL BEHAVIOR)
# ------------------------------------------------------------

def maybe_cloud_filter(col):
    return col.filter(ee.Filter.lt('CLOUD_COVER', CLOUD_THRESH))

def scale_to_reflectance(img):
    return img.multiply(0.0000275).add(-0.2)

def rename_bands(img, mapping):
    mapping = ee.Dictionary(mapping)
    dsts = COMMON_BANDS
    out = ee.Image().select()

    def fn(dst, acc):
        dst = ee.String(dst)
        acc = ee.Image(acc)
        src = ee.String(mapping.get(dst))
        return acc.addBands(img.select([src]).rename([dst]))

    return ee.Image(ee.List(dsts).iterate(fn, out))

def mask_clouds(img):
    qa = img.select('QA_PIXEL')
    cloud = qa.bitwiseAnd(1 << 3).neq(0)
    shadow = qa.bitwiseAnd(1 << 4).neq(0)
    snow = qa.bitwiseAnd(1 << 5).neq(0)
    cirrus = qa.bitwiseAnd(1 << 7).neq(0)
    clear = cloud.Or(shadow).Or(snow).Or(cirrus).Not()
    return img.updateMask(clear)

# ------------------------------------------------------------
# LOAD CHANGE POLYGONS
# ------------------------------------------------------------

change_fc = (
    ee.FeatureCollection(CHANGE_ASSET)
    .filter(ee.Filter.eq("change_typ", CHANGE_TYPE))
)

n_features = change_fc.size().getInfo()
print("Building change windows:", n_features)

rows = []

# ------------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------------

for i in range(n_features):

    feature = ee.Feature(change_fc.toList(1, i).get(0))
    geom = feature.geometry()

    start_year = int(feature.get("start_year").getInfo())
    end_year = int(feature.get("end_year").getInfo())

    print(f"\nProcessing window {start_year}–{end_year}")

    for year in range(start_year, end_year + 1):

        for coll in COLLECTIONS:

            col = (
                ee.ImageCollection(coll["id"])
                .filterDate(f"{year}-01-01", f"{year}-12-31")
                .filterBounds(geom)
            )

            col = maybe_cloud_filter(col)

            if col.size().getInfo() == 0:
                continue

            def prep(img):
                img = mask_clouds(img)
                img = rename_bands(img, coll["bands"])
                img = scale_to_reflectance(img)
                return img.clip(geom)

            mapped = col.map(prep)

            raw_count_img = mapped.count()
            count_any = raw_count_img.reduce(ee.Reducer.max())

            median = mapped.median()
            median_sel = median.select(COMMON_BANDS)

            # SINGLE MASK
            mask_any = median_sel.mask().reduce(ee.Reducer.sum()).gt(0)
            valid_pixels = count_any.gt(0).And(mask_any)

            ones = ee.Image.constant(1).updateMask(valid_pixels)

            pixelCount = ones.reduceRegion(
                reducer=ee.Reducer.count(),
                geometry=geom,
                scale=SCALE,
                maxPixels=1e9
            ).getInfo()

            pixelCount = list(pixelCount.values())[0] if pixelCount else 0

            # --------------------------------------------------
            # PER-BAND STATS
            # --------------------------------------------------

            band_stats = {}

            for b in COMMON_BANDS:

                stats = median.select(b).updateMask(valid_pixels).reduceRegion(
                    reducer=ee.Reducer.percentile([25,50,75])
                            .combine(ee.Reducer.count(), '', True),
                    geometry=geom,
                    scale=SCALE,
                    maxPixels=1e9
                ).getInfo()

                band_stats[f"{b}_p25"] = stats.get(f"{b}_p25")
                band_stats[f"{b}_p50"] = stats.get(f"{b}_p50")
                band_stats[f"{b}_p75"] = stats.get(f"{b}_p75")
                band_stats[f"{b}_count"] = stats.get(f"{b}_count")

            # --------------------------------------------------
            # INDICES
            # --------------------------------------------------

            median_sel = median.select(COMMON_BANDS)

            mask_all = median_sel.mask().reduce(ee.Reducer.min()).gt(0)

            sc = median.updateMask(mask_all)

            # NDVI
            denom = sc.select('nir').add(sc.select('red'))
            denom_mask = denom.abs().gt(1e-6)

            ndvi = sc.expression(
                "(NIR - RED) / (NIR + RED)",
                {"NIR": sc.select("nir"), "RED": sc.select("red")}
            ).updateMask(denom_mask).rename('ndvi')

            ndvi_stats = ndvi.reduceRegion(
                reducer=ee.Reducer.percentile([25,50,75])
                        .combine(ee.Reducer.count(), '', True),
                geometry=geom,
                scale=SCALE,
                maxPixels=1e9
            ).getInfo()

            # SWIR / RED
            denom = sc.select('red')
            denom_mask = denom.abs().gt(1e-6)

            swir_red = sc.select("swir1").divide(sc.select("red")) \
                .updateMask(denom_mask) \
                .rename('swir_red')

            swir_red_stats = swir_red.reduceRegion(
                reducer=ee.Reducer.percentile([25,50,75])
                        .combine(ee.Reducer.count(), '', True),
                geometry=geom,
                scale=SCALE,
                maxPixels=1e9
            ).getInfo()

            # --------------------------------------------------
            # APPEND
            # --------------------------------------------------

            rows.append({
                "change_type": CHANGE_TYPE,
                "start_year": start_year,
                "end_year": end_year,
                "year": year,
                "collection": coll["label"],
                "pixelCount_changeGeom": pixelCount,
                **band_stats,
                "ndvi_p25": ndvi_stats.get("ndvi_p25"),
                "ndvi_p50": ndvi_stats.get("ndvi_p50"),
                "ndvi_p75": ndvi_stats.get("ndvi_p75"),
                "ndvi_count": ndvi_stats.get("ndvi_count"),
                "swir_red_p25": swir_red_stats.get("swir_red_p25"),
                "swir_red_p50": swir_red_stats.get("swir_red_p50"),
                "swir_red_p75": swir_red_stats.get("swir_red_p75"),
                "swir_red_count": swir_red_stats.get("swir_red_count")
            })

# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

df = pd.DataFrame(rows)
df.to_csv(TIF_METRICS, index=False)

print("Full metric export complete.")
# %%

# ------------------------------------------------------------
# RUN PELT CHANGE DETECTION
# ------------------------------------------------------------

# %%

# %%
# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def find_max_jump_year(series, years):
    s = np.array(series, dtype=float)
    years = np.array(years)

    if len(s) < 2 or np.isnan(s).all():
        return None, None

    diffs = s[1:] - s[:-1]
    valid = np.isfinite(diffs)

    if not np.any(valid):
        return None, None

    idx = np.nanargmax(np.abs(diffs))
    return int(years[idx + 1]), float(diffs[idx])


def run_pelt(y, pen_mult=PELT_PEN_MULT):
    y = np.array(y, dtype=float)

    if len(y) < 2 or np.isnan(y).any():
        return []

    sigma = np.nanstd(y)
    pen = pen_mult * np.log(len(y)) * (sigma if sigma > 0 else 1.0)

    algo = rpt.Pelt(model="l2").fit(y.reshape(-1, 1))
    bkps = algo.predict(pen=pen)

    return [b for b in bkps if b < len(y)]

def select_dominant_collection(g):
    """
    Replicates original logic:
    - choose most frequent collection
    - tie-break: L8 > L7 > L5
    """
    if 'collection' not in g.columns:
        return None

    counts = g['collection'].value_counts()

    if len(counts) == 1:
        return counts.index[0]

    # tie-break logic
    priority = {'L8': 3, 'L7': 2, 'L5': 1}

    return max(
        counts.index,
        key=lambda x: (counts[x], priority.get(str(x).upper(), 0))
    )

# %%
# ------------------------------------------------------------
# DETECTION
# ------------------------------------------------------------
def detect_timeseries(df):

    years = sorted(df[YEAR_COL].dropna().unique())
    years_full = np.arange(min(years), max(years) + 1)

    df_full = pd.DataFrame({YEAR_COL: years_full})
    df = df.groupby(YEAR_COL).median(numeric_only=True).reset_index()

    merged = df_full.merge(df, on=YEAR_COL, how="left")

    feature_results = {}

    # -------------------------
    # UNIVARIATE
    # -------------------------
    for f in FEATURES:

        if f not in merged.columns:
            feature_results[f] = {'present': False}
            continue

        y = merged[f].values.astype(float) * 1000.0

        if np.all(np.isnan(y)):
            feature_results[f] = {'present': True, 'has_data': False}
            continue

        if np.nanstd(y) == 0 or len(y) < 2:
            feature_results[f] = {'method': 'none', 'break_year': None}
            continue

        nonnan = np.isfinite(y).sum()

        if nonnan >= MIN_YEARS_FOR_PELT and not np.isnan(y).any():
            bkps = run_pelt(y)

            if bkps:
                idx = bkps[0] - 1
                feature_results[f] = {
                    'method': 'pelt',
                    'break_year': int(years_full[idx])
                }
                continue

        # fallback
        yr, jump = find_max_jump_year(y, years_full)

        feature_results[f] = {
            'method': 'maxdiff_fallback',
            'break_year': yr
        }

    # -------------------------
    # MULTIVARIATE
    # -------------------------
    valid_feats = [f for f in FEATURES if f in merged.columns]

    multivar = {'method': 'none', 'break_year': None}

    if valid_feats:
        stack = np.vstack([merged[f].values * 1000.0 for f in valid_feats]).T

        if not np.isnan(stack).any() and len(stack) >= MIN_YEARS_FOR_PELT:

            sigma = np.nanstd(stack)
            pen = PELT_PEN_MULT * np.log(len(stack)) * (sigma if sigma > 0 else 1.0)

            algo = rpt.Pelt(model="l2").fit(stack)
            bkps = algo.predict(pen=pen)

            bkps = [b for b in bkps if 0 < b < len(stack)]

            if bkps:
                idx = bkps[0] - 1
                multivar = {
                    'method': 'pelt',
                    'break_year': int(years_full[idx])
                }
            else:
                diffs = np.sum(np.abs(np.diff(stack, axis=0)), axis=1)
                idx = np.argmax(diffs)
                multivar = {
                    'method': 'maxsumdiff_fallback',
                    'break_year': int(years_full[idx + 1])
                }

    # -------------------------
    # CONSENSUS (IDENTICAL LOGIC)
    # -------------------------
    candidates = []

    for f, r in feature_results.items():
        if isinstance(r, dict) and r.get('break_year') is not None:
            candidates.append(r['break_year'])

    if multivar.get('break_year') is not None:
        candidates.append(multivar['break_year'])

    consensus = min(candidates) if candidates else None

    return {
        'feature_results': feature_results,
        'multivariate': multivar,
        'consensus_change_year': consensus
    }

# %%
# -------------------------
# apply to csv
# -------------------------
df = pd.read_csv(TIF_METRICS)

# enforce types (important for consistent grouping)
df['start_year'] = pd.to_numeric(df['start_year'], errors='coerce').astype('Int64')
df['end_year'] = pd.to_numeric(df['end_year'], errors='coerce').astype('Int64')
df['change_type'] = df['change_type'].astype(str)

# define grouping columns
group_cols = ['start_year', 'end_year', 'change_type']

# create stable integer IDs
df['gap_uid'] = (
    df[group_cols]
    .astype(str)
    .agg('_'.join, axis=1)
)

print("Created gap_uid. Unique groups:", df['gap_uid'].nunique())

results = []

# group = each change polygon
group_cols = ['start_year', 'end_year', 'change_type']

for key, g in df.groupby('gap_uid'):

    # -------------------------
    # SELECT SINGLE COLLECTION (CRITICAL)
    # -------------------------
    collection_used = select_dominant_collection(g)

    if collection_used is not None:
        g = g[g['collection'] == collection_used].copy()

    # safety: skip empty
    if g.empty:
        continue

    # -------------------------
    # RUN DETECTION
    # -------------------------
    res = detect_timeseries(g)

    results.append({
        'gap_uid': key,
        'start_year': g['start_year'].iloc[0],
        'end_year': g['end_year'].iloc[0],
        'change_type': g['change_type'].iloc[0],
        'collection_used': collection_used,
        'consensus_change_year': res['consensus_change_year'],
        'feature_results': json.dumps(res['feature_results']),
        'multivariate': json.dumps(res['multivariate'])
    })

out = pd.DataFrame(results)
out.to_csv(OUT_CSV, index=False)

print("PELT detection complete:", OUT_CSV)
# %%
