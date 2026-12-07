"""
04_crashes_and_regression.py
Step 1: collapse the directed routing edges to one row per street segment.
Step 2: snaps each crash to the nearest street segment and count crashes per segment.
Step 3: negative binomial regression: do high-exposure streets have more crashes?
Step 4: high vs low exposure comparison.

Reads (saved in folder with this script):
    edge_exposure.gpkg                 from script 02
    semcog_crashes_2021_2025.csv       from script 03
Writes:
    edge_analysis.gpkg / edge_analysis.csv     one row per street segment
    regression_results.csv                     one row per model term
    crash_snap_report.csv                      how many crashes were kept / dropped and why

Requires: geopandas, pandas, numpy, statsmodels, scipy
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
EDGE_FILE = HERE / "edge_exposure.gpkg"
CRASH_FILE = HERE / "semcog_crashes_2021_2025.csv"

CITIES = {"Detroit", "Hamtramck", "Highland Park"}   #drops Dearborn / Westland
SNAP_M = 40       #a crash farther than this from any street is dropped
UTM = 32617      #UTM zone 17N (metres)
PLACES = ["Detroit", "Hamtramck", "Highland Park"]   #Census place names
STUDY_BBOX = (-83.15, 42.29, -83.02, 42.43)   #must match BBOX in script 03 (crash download)
HIGH_Q = 0.75    #"high exposure" = top quartile of exposure among local streets


def build_segments():
    """One row per undirected street segment (routing edges are directed)."""
    e = gpd.read_file(EDGE_FILE)
    e["a"] = e[["u", "v"]].min(axis=1)
    e["b"] = e[["u", "v"]].max(axis=1)
    sum_cols = [c for c in e.columns if c == "base_count"
                or c.startswith("exposure_total") or c.startswith("exposure_mean")
                or c.endswith("_diff")]
    max_cols = [c for c in e.columns if c.startswith("n_gained")]
    agg = {c: "sum" for c in sum_cols}
    agg.update({c: "max" for c in max_cols})
    sums = e.groupby(["a", "b"]).agg(agg).reset_index()
    base = e.drop_duplicates(["a", "b"])[["a", "b", "name_str", "highway_str",
                                          "road_class", "length", "geometry"]]
    seg = base.merge(sums, on=["a", "b"], how="left")
    return gpd.GeoDataFrame(seg, geometry="geometry", crs=e.crs)


def study_area_mask(seg):
    """True for segments whose midpoint is inside one of the three cities and inside the box the
    crash data was downloaded for. Streets outside have no crash data, so their crash counts are
    zero by construction; they must not enter the comparison or the regression."""
    zpath = HERE / "tl_2024_26_place.zip"
    if not zpath.exists():
        r = requests.get("https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_26_place.zip",
                         timeout=300)
        r.raise_for_status()
        zpath.write_bytes(r.content)
    pl = gpd.read_file(zpath)
    pl = pl[pl["NAME"].isin(PLACES)].to_crs(UTM)
    if len(pl) == 0:
        raise SystemExit("Could not find the city boundaries in the Census places file.")
    print("  city boundaries used:", sorted(pl["NAME"].tolist()))
    poly = pl.geometry.union_all() if hasattr(pl.geometry, "union_all") else pl.geometry.unary_union
    seg_p = seg.to_crs(UTM)
    mid = gpd.GeoSeries(seg_p.geometry.interpolate(0.5, normalized=True), crs=UTM)
    in_city = mid.within(poly)
    ll = mid.to_crs(4326)
    w, s_, e, n = STUDY_BBOX
    in_box = (ll.x >= w) & (ll.x <= e) & (ll.y >= s_) & (ll.y <= n)
    return (in_city & in_box).values


def snap_crashes(seg):
    c = pd.read_csv(CRASH_FILE, low_memory=False)
    report = {"crashes_in_file": len(c)}
    c = c[c["community"].isin(CITIES)].copy()
    report["in_three_cities"] = len(c)
    pts = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c["lon"], c["lat"]),
                           crs=4326).to_crs(UTM)
    seg_p = seg.to_crs(UTM)[["a", "b", "highway_str", "geometry"]]
    j = gpd.sjoin_nearest(pts, seg_p, how="left", max_distance=SNAP_M, distance_col="snap_m")
    j = j.drop_duplicates("CRASHID_UD10")           # ties between equally near segments
    unsnapped = j["a"].isna()
    freeway = j["highway_str"].astype(str).str.startswith("motorway")
    report["not_within_snap_distance"] = int(unsnapped.sum())
    report["on_freeway_dropped"] = int((freeway & ~unsnapped).sum())
    fw = j[freeway & ~unsnapped]
    named = fw["MAINROAD"].astype(str).str.contains(r"^(?:I[ -]?\d|M[ -]?\d|US[ -]?\d)", regex=True)
    report["freeway_dropped_with_freeway_name"] = int(named.sum())
    print("  Most common MAINROAD names among crashes dropped as 'freeway':")
    print("   ", fw["MAINROAD"].value_counts().head(10).to_dict())
    keep = j[~unsnapped & ~freeway].copy()
    report["kept"] = len(keep)
    report["median_snap_m"] = float(keep["snap_m"].median())
    return keep, report


def crash_counts(keep):
    g = keep.groupby(["a", "b"])
    out = pd.DataFrame({
        "crashes": g["CRASHID_UD10"].size(),
        "ped": g["PEDESTRIAN"].sum(),
        "bike": g["BICYCLE"].sum(),
        "speeding": g["SPEEDING"].sum(),
        "injury": g["TOTAL_INJURY"].apply(lambda s: int((s > 0).sum())),
        "aadt_med": g["AADTR"].apply(lambda s: s[s > 0].median()),
    }).reset_index()
    out["a"] = out["a"].astype("int64")
    out["b"] = out["b"].astype("int64")
    return out


def fit_models(formula, data):
    """Return {model_name: (fit, alpha)}.
    - negative binomial (kept only if it converged with finite standard errors)
    - Poisson with robust standard errors clustered by street name (safe for sparse counts)
    """
    import warnings
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    out = {}
    off = np.log(data["length"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = smf.negativebinomial(formula, data=data, offset=off).fit(disp=0, maxiter=300)
            ok = bool(m.mle_retvals.get("converged", False)) and np.isfinite(m.bse).all()
            if ok:
                out["negative binomial"] = (m, float(m.params.get("alpha", np.nan)))
        except Exception:
            pass
        names = data["name_str"].fillna("").astype(str)
        groups = pd.factorize(np.where(names == "", "seg_" + data.index.astype(str), names))[0]
        m = smf.glm(formula, data=data, family=sm.families.Poisson(), offset=off).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        out["Poisson (SE clustered by street)"] = (m, np.nan)
    return out


def main():
    print("Building street segments ...")
    seg = build_segments()
    keep_mask = study_area_mask(seg)
    print(f"  {keep_mask.sum():,} of {len(seg):,} segments are inside the three cities and the "
          f"crash-data box (the rest are dropped from the analysis)")
    seg = seg[keep_mask].reset_index(drop=True)

    print("Snapping crashes ...")
    keep, report = snap_crashes(seg)
    pd.Series(report).to_csv(HERE / "crash_snap_report.csv", header=["count"])
    for k, v in report.items():
        print(f"  {k}: {v:,.1f}" if isinstance(v, float) else f"  {k}: {v:,}")

    cnt = crash_counts(keep)
    df = seg.merge(cnt, on=["a", "b"], how="left")
    for c in ["crashes", "ped", "bike", "speeding", "injury"]:
        df[c] = df[c].fillna(0).astype(int)
    df = df[~df["highway_str"].astype(str).str.startswith("motorway")].copy()
    df = df[df["length"] > 0].copy()

    #  variables for the model 
    df["exposure_z"] = (df["exposure_mean"] - df["exposure_mean"].mean()) / df["exposure_mean"].std()
    df["log_traffic"] = np.log1p(df["base_count"])       # traffic-volume proxy from the simulation
    local = df[df["road_class"] == "local"].copy()
    thresh = local["exposure_mean"].quantile(HIGH_Q)
    df["high_exposure"] = ((df["road_class"] == "local") & (df["exposure_mean"] >= thresh)).astype(int)
    print(f"\nHigh-exposure local streets: exposure_mean >= {thresh:.4f} "
          f"({int(df['high_exposure'].sum()):,} segments)")

    #  check the traffic proxy against AADT (where crashes give us one) 
    both = df.dropna(subset=["aadt_med"])
    both = both[(both["aadt_med"] > 0) & (both["base_count"] > 0)]
    if len(both) > 10:
        from scipy.stats import spearmanr
        rho, p = spearmanr(both["aadt_med"], both["base_count"])
        print(f"Traffic proxy check: Spearman rho between crash-record AADT and simulated "
              f"route count = {rho:.2f} (n={len(both):,} segments)")

    #  descriptive comparison 
    loc = df[df["road_class"] == "local"]
    rows = []
    for name, grp in [("high exposure (top quartile)", loc[loc["high_exposure"] == 1]),
                      ("other local streets", loc[loc["high_exposure"] == 0])]:
        km = grp["length"].sum() / 1000
        rows.append({"group": name, "segments": len(grp), "km": round(km, 1),
                     "crashes_per_km": round(grp["crashes"].sum() / km, 2),
                     "ped_per_km": round(grp["ped"].sum() / km, 3),
                     "speeding_per_km": round(grp["speeding"].sum() / km, 2)})
    desc = pd.DataFrame(rows)
    print("\nDescriptive comparison (local streets):")
    print(desc.to_string(index=False))
    desc.to_csv(HERE / "high_vs_low_exposure_crashes.csv", index=False)

    # regressions 
    #exposure is standardized within each sample, "per 1 SD" refers to that sample
    results = []
    local_df = df[df["road_class"] == "local"].copy()
    specs = [("all non-freeway streets", df, "exposure_z + log_traffic + C(road_class)", "exposure_z"),
             ("local streets only", local_df, "exposure_z + log_traffic", "exposure_z"),
             ("local streets: top-quartile indicator", local_df, "high_exposure + log_traffic",
              "high_exposure")]
    for label, data, rhs, key in specs:
        data = data.copy()
        data["exposure_z"] = (data["exposure_mean"] - data["exposure_mean"].mean()) / data["exposure_mean"].std()
        print(f"\n=== {label} (n={len(data):,}); correlation of exposure with traffic proxy: "
              f"{data['exposure_z'].corr(data['log_traffic']):.2f}")
        for y in ["crashes", "ped", "speeding"]:
            print(f"  outcome: {y}  (segments with at least one: {(data[y] > 0).mean():.1%})")
            fits = fit_models(f"{y} ~ {rhs}", data)
            if "negative binomial" not in fits:
                print("     negative binomial did not converge cleanly -> not reported")
            for kind, (m, alpha) in fits.items():
                ci = m.conf_int()
                for term in m.params.index:
                    if term == "alpha":
                        continue
                    results.append({"sample": label, "outcome": y, "model": kind, "term": term,
                                    "IRR": float(np.exp(m.params[term])),
                                    "IRR_low": float(np.exp(ci.loc[term, 0])),
                                    "IRR_high": float(np.exp(ci.loc[term, 1])),
                                    "p_value": float(m.pvalues[term]), "n": len(data),
                                    "alpha": alpha})
                t = m.params[key]
                print(f"     {kind}: IRR = {np.exp(t):.2f} "
                      f"[{np.exp(ci.loc[key, 0]):.2f}, {np.exp(ci.loc[key, 1]):.2f}], "
                      f"p = {m.pvalues[key]:.3g}")
    pd.DataFrame(results).to_csv(HERE / "regression_results.csv", index=False)

    df.to_file(HERE / "edge_analysis.gpkg", driver="GPKG")
    pd.DataFrame(df.drop(columns="geometry")).to_csv(HERE / "edge_analysis.csv", index=False)
    print(f"\nSaved edge_analysis.gpkg/.csv, regression_results.csv, crash_snap_report.csv "
          f"and high_vs_low_exposure_crashes.csv to {HERE}")


if __name__ == "__main__":
    main()