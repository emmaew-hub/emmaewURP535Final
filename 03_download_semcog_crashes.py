"""
03_download_semcog_crashes.py
Download SEMCOG "Crash Locations, 2016-2025" for the study area box and years 2021-2025
straight from the ArcGIS feature layer (no portal filters needed).

HOW TO USE
  1. The layer URL below is already filled in (it ends in /FeatureServer/<number>).
  2. Run the script. It prints the layer's field names, then downloads in pages.
  3. Output (next to this script):
       semcog_crashes_2021_2025.gpkg   points with every field
       semcog_crashes_2021_2025.csv    same table with lon/lat columns
       semcog_fields.csv               list of the layer's fields (for reference)

Requires: requests, pandas, geopandas   (pip install requests geopandas pandas)
"""

import json
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests


# CONFIGURATIOM

LAYER_URL = "https://services1.arcgis.com/xUx8EjNc6egUPYWh/arcgis/rest/services/crash2025_10year/FeatureServer/0"
YEAR_FIELD = "YEAR"
YEAR_MIN, YEAR_MAX = 2021, 2025
#west, south, east, north (lon/lat). Same as CORE_BBOX in the routing script.
BBOX = (-83.15, 42.29, -83.02, 42.43)
PAGE = 1000          #records per request (lowers this if the server's limit is smaller)

OUT_DIR = Path(__file__).resolve().parent
KEYWORDS = ["PED", "BIC", "BIKE", "SPEED", "ALC", "DRUG", "LAT", "LON", "AADT",
            "INJ", "SEV", "FATAL", "CITY", "MUNI", "COMM", "COUNTY", "ROAD", "STREET"]


def get_json(url, params):
    for attempt in range(4):
        try:
            r = requests.post(url, data=params, timeout=120)   #POST: long ID lists don't fit in a URL
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(json.dumps(data["error"]))
            return data
        except Exception as e:                       #retry transient failures
            if attempt == 3:
                raise
            print(f"  retrying after error: {e}")
            time.sleep(3 * (attempt + 1))


def main():
    if "PASTE_" in LAYER_URL:
        raise SystemExit("Paste the layer URL into LAYER_URL at the top of the script first.")
    url = LAYER_URL.split("/query")[0].rstrip("/")   # accept a pasted /query?... link too

    #  layer info: fields and server page limit 
    info = get_json(url, {"f": "json"})
    fields = info.get("fields", [])
    names = [f["name"] for f in fields]
    print(f"Layer: {info.get('name')}   fields: {len(names)}")
    pd.DataFrame([{"name": f["name"], "alias": f.get("alias"), "type": f.get("type")}
                  for f in fields]).to_csv(OUT_DIR / "semcog_fields.csv", index=False)
    print("Fields that may matter:")
    for n in names:
        if any(k in n.upper() for k in KEYWORDS):
            print("   ", n)
    if YEAR_FIELD not in names:
        raise SystemExit(f"Field {YEAR_FIELD!r} not found. Check semcog_fields.csv and edit YEAR_FIELD.")
    page = min(PAGE, int(info.get("maxRecordCount", PAGE)))

    where = f"{YEAR_FIELD} >= {YEAR_MIN} AND {YEAR_FIELD} <= {YEAR_MAX}"
    w, s, e, n = BBOX
    geom = {"geometry": f"{w},{s},{e},{n}", "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"}

    #  how many records? 
    total = get_json(url + "/query", {"f": "json", "where": where, "returnCountOnly": "true", **geom})["count"]
    print(f"Records matching years {YEAR_MIN}-{YEAR_MAX} inside the box: {total:,}")
    if total == 0:
        raise SystemExit("Zero records. Check the layer URL, YEAR field, and BBOX.")

    #  download in pages (by object id, which is the most reliable) 
    ids = get_json(url + "/query", {"f": "json", "where": where, "returnIdsOnly": "true", **geom})
    oid_name = ids["objectIdFieldName"]
    oids = sorted(ids["objectIds"])
    frames = []
    for i in range(0, len(oids), page):
        chunk = oids[i:i + page]
        data = get_json(url + "/query", {
            "f": "geojson", "outFields": "*", "outSR": 4326, "returnGeometry": "true",
            "where": f"{oid_name} IN ({','.join(map(str, chunk))})"})
        gdf = gpd.GeoDataFrame.from_features(data["features"], crs=4326)
        frames.append(gdf)
        if (i // page) % 10 == 0:
            print(f"  {min(i + page, len(oids)):,} / {len(oids):,}")
    out = pd.concat(frames, ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=4326)

    #  sanity checks 
    print(f"\nDownloaded {len(out):,} rows (server said {total:,})")
    if len(out) != total:
        print("  !! row count differs from the server count: re-run before using this file")
    print("Rows per year:", out[YEAR_FIELD].value_counts().sort_index().to_dict())
    id_cols = [c for c in out.columns if "CRASHID" in c.upper()]
    if id_cols:
        print(f"Duplicate {id_cols[0]} values:", int(out[id_cols[0]].duplicated().sum()))

    out.to_file(OUT_DIR / "semcog_crashes_2021_2025.gpkg", driver="GPKG")
    csv = pd.DataFrame(out.drop(columns="geometry"))
    csv["lon"], csv["lat"] = out.geometry.x, out.geometry.y
    csv.to_csv(OUT_DIR / "semcog_crashes_2021_2025.csv", index=False)
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()