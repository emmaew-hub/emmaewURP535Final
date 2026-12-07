"""
05_census_demographics.py
Attaches neighborhood demographics (ACS 5-year, block group level) to the street segments and
compare residents near high-exposure streets with residents near other streets.

Reads (same folder):   edge_analysis.gpkg      from script 04
Downloads:             ACS 5-year estimates for Wayne County block groups (needs Census API)
                       Census TIGER block-group boundaries
Writes:
    acs_blockgroups.gpkg           block groups with demographics + average street exposure
    edge_analysis_acs.gpkg / .csv  street segments with their block group's demographics
    demographic_comparison.csv     high-exposure vs other local streets (segment level)
    bg_exposure_quartiles.csv      block groups grouped into exposure quartiles
    bg_exposure_correlations.csv   Spearman correlations (block group level)

Requires: geopandas, pandas, numpy, scipy, requests
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu, spearmanr

HERE = Path(__file__).resolve().parent
EDGE_FILE = HERE / "edge_analysis.gpkg"

CENSUS_KEY = "#API_KEY#"   #get a census.gov API key and paste here 
YEARS_TO_TRY = [2024, 2023]    #ACS 5-year vintage (2024 = 2020-2024 estimates); falls back to 2023
STATE, COUNTY = "26", "163"     #Michigan, Wayne County (Detroit, Hamtramck, Highland Park)
UTM = 32617

VARS = {
    "B19013_001E": "median_income",       #median household income (past 12 months, $)
    "B03002_001E": "pop_total",           #total population
    "B03002_003E": "pop_white_nh",        #White alone, not Hispanic
    "B03002_004E": "pop_black_nh",        #Black alone, not Hispanic
    "B03002_012E": "pop_hispanic",        #Hispanic or Latino
    "B25044_001E": "households",          #total occupied households
    "B25044_003E": "owner_no_veh",        #owner-occupied: no vehicle available
    "B25044_010E": "renter_no_veh",       #renter-occupied: no vehicle available
}


def fetch_acs(year):
    get = ",".join(["NAME"] + list(VARS))
    url = (f"https://api.census.gov/data/{year}/acs/acs5?get={get}"
           f"&for=block%20group:*&in=state:{STATE}&in=county:{COUNTY}&in=tract:*&key={CENSUS_KEY}")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return parse_acs(r.json())


def parse_acs(rows):
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df["GEOID"] = df["state"] + df["county"] + df["tract"] + df["block group"]
    df = df.rename(columns=VARS)
    for c in VARS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan            # Census codes missing values as large negatives
    df["hh_no_vehicle"] = df["owner_no_veh"] + df["renter_no_veh"]
    ok = df["pop_total"] > 0
    df.loc[ok, "pct_black"] = 100 * df.loc[ok, "pop_black_nh"] / df.loc[ok, "pop_total"]
    df.loc[ok, "pct_white"] = 100 * df.loc[ok, "pop_white_nh"] / df.loc[ok, "pop_total"]
    df.loc[ok, "pct_hispanic"] = 100 * df.loc[ok, "pop_hispanic"] / df.loc[ok, "pop_total"]
    hh = df["households"] > 0
    df.loc[hh, "pct_no_vehicle"] = 100 * df.loc[hh, "hh_no_vehicle"] / df.loc[hh, "households"]
    keep = ["GEOID", "NAME", "pop_total", "households", "median_income",
            "pct_black", "pct_white", "pct_hispanic", "pct_no_vehicle"]
    return df[keep]


def fetch_boundaries(year):
    zpath = HERE / f"tl_{year}_{STATE}_bg.zip"
    if not zpath.exists():
        url = f"https://www2.census.gov/geo/tiger/TIGER{year}/BG/tl_{year}_{STATE}_bg.zip"
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        zpath.write_bytes(r.content)
    bg = gpd.read_file(zpath)
    return bg[bg["COUNTYFP"] == COUNTY][["GEOID", "geometry"]]


DEMO = ["median_income", "pct_black", "pct_white", "pct_hispanic", "pct_no_vehicle"]


def main():
    seg = gpd.read_file(EDGE_FILE)
    print(f"{len(seg):,} street segments loaded")

    acs = bg = None
    for year in YEARS_TO_TRY:
        try:
            acs, bg = fetch_acs(year), fetch_boundaries(year)
            print(f"Using ACS {year-4}-{year} 5-year estimates and TIGER{year} boundaries")
            print(f"Block groups with vehicle data: {acs['pct_no_vehicle'].notna().sum():,} of {len(acs):,}")
            ACS_LABEL = f"ACS {year-4}-{year} 5-year"
            break
        except Exception as err:
            print(f"  {year} failed: {err}")
    if acs is None:
        raise SystemExit("Could not download ACS/boundary data. Paste the messages above to Claude.")

    bgs = bg.merge(acs, on="GEOID", how="inner").to_crs(UTM)
    print(f"{len(bgs):,} Wayne County block groups")

    #  assign each street segment to the block group containing its midpoint 
    seg_p = seg.to_crs(UTM)
    mid = seg_p.copy()
    mid["geometry"] = seg_p.geometry.interpolate(0.5, normalized=True)
    j = gpd.sjoin(mid[["geometry"]], bgs[["GEOID", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    seg["GEOID"] = j["GEOID"].reindex(seg.index).values
    seg = seg.merge(acs.drop(columns="NAME"), on="GEOID", how="left")
    print(f"Segments matched to a block group: {seg['GEOID'].notna().mean():.1%}")

    #  1) segment level: high-exposure local streets vs other local streets 
    loc = seg[(seg["road_class"] == "local")].dropna(subset=["GEOID"])
    hi, lo = loc[loc["high_exposure"] == 1], loc[loc["high_exposure"] == 0]
    rows = []
    for v in DEMO:
        a, b = hi[v].dropna(), lo[v].dropna()
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 5 and len(b) > 5 else np.nan
        rows.append({"variable": v, "high_exposure_median": round(a.median(), 1),
                     "other_local_median": round(b.median(), 1), "high_n": len(a),
                     "other_n": len(b), "mann_whitney_p": p})
    comp = pd.DataFrame(rows)
    print("\nHigh-exposure vs other LOCAL street segments (block-group values):")
    print(comp.to_string(index=False))
    comp.to_csv(HERE / "demographic_comparison.csv", index=False)

    #  2) block group level: average exposure of local streets vs demographics 
    def wmean(g):
        return np.average(g["exposure_mean"], weights=g["length"])
    bg_exp = (loc.groupby("GEOID").apply(wmean, include_groups=False)
              .rename("local_exposure_wmean").reset_index())
    km = loc.groupby("GEOID")["length"].sum().div(1000).rename("local_street_km").reset_index()
    bgs = bgs.merge(bg_exp, on="GEOID", how="left").merge(km, on="GEOID", how="left")
    d = bgs.dropna(subset=["local_exposure_wmean"]).copy()
    d = d[d["local_street_km"] >= 0.5]                       # skip block groups with almost no streets
    print(f"\nBlock groups with local streets (>=0.5 km): {len(d):,}")

    cor = []
    for v in DEMO:
        x = d[["local_exposure_wmean", v]].dropna()
        if len(x) > 10:
            rho, p = spearmanr(x["local_exposure_wmean"], x[v])
            cor.append({"variable": v, "spearman_rho": round(rho, 3), "p_value": p, "n": len(x)})
    cor = pd.DataFrame(cor)
    print("\nSpearman correlation: block-group exposure vs demographics")
    print(cor.to_string(index=False))
    cor.to_csv(HERE / "bg_exposure_correlations.csv", index=False)

    d["exposure_quartile"] = pd.qcut(d["local_exposure_wmean"], 4,
                                     labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"])
    q = d.groupby("exposure_quartile", observed=True)[DEMO].median().round(1)
    q["block_groups"] = d.groupby("exposure_quartile", observed=True).size()
    print("\nMedian demographics by block-group exposure quartile:")
    print(q.to_string())
    q.to_csv(HERE / "bg_exposure_quartiles.csv")

    bgs.to_crs(4326).to_file(HERE / "acs_blockgroups.gpkg", driver="GPKG")
    seg.to_file(HERE / "edge_analysis_acs.gpkg", driver="GPKG")
    pd.DataFrame(seg.drop(columns="geometry")).to_csv(HERE / "edge_analysis_acs.csv", index=False)
    print(f"\nSource: {ACS_LABEL}. Saved files to {HERE}")


if __name__ == "__main__":
    main()