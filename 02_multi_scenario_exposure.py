"""
02_multi_scenario_exposure.py
Diversion exposure averaged over a lot of arterial disruptions.

For every arterial segment (street name x ~600 m grid cell) inside the core study
area, slow it down and (separately) close it, re route only the trips that used it, and
record which streets gain traffic. A street's exposure is how much diverted
traffic it absorbs, averaged across all disruption scenarios.

Outputs (saved in folder):
  edge_exposure.gpkg         every street: base_count, exposure_mean, exposure_total,
                             n_scenarios_gained, plus one diff column per case study
  scenario_summary.csv       one row per scenario run

Requires: osmnx >= 2.0, geopandas, pandas, numpy, shapely
"""

import os
import random
import time
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import box


# CONFIGURATIION

CORE_BBOX = (-83.15, 42.29, -83.02, 42.43)   # west, south, east, north
BUFFER_DEG = 0.02
N_OD_PAIRS = 20000         # sampled trips (more = smoother, more stable exposure scores)
MIN_TRIP_M = 1000
SEED = 42

MODES = ["slow", "close"]  # run EVERY arterial segment under both disruption types
FACTOR = 4.0               # slowdown multiplier for "slow" (travel time x FACTOR)
SEGMENT_M = 600            # arterial segment size (grid cell, metres)
MAX_SCEN_MINUTES = None    # None = run every segment (full analysis). Only set a number
                           # (per mode) if you ever want a quick test run.
UTM_CRS = 32617            # UTM zone 17N (Detroit)

# Named case studies 
# PLACEHOLDER: replace with a real MDOT / City of Detroit closure. didn''t end up using these but can input a real one if you want to test specific closeures.
# CASE_STUDIES = {
#     "woodward_slow": {
#         "names": ["Woodward Avenue"],
#         "bbox": (-83.07, 42.36, -83.05, 42.38),
#         "mode": "slow",
#         "factor": 4.0,
#     },
#     "woodward_close": {
#         "names": ["Woodward Avenue"],
#         "bbox": (-83.07, 42.36, -83.05, 42.38),
#         "mode": "close",
#         "factor": None,
#     },
# }

SCENARIO_CLASSES = {"trunk", "primary", "secondary", "tertiary"}  # what gets disrupted
ARTERIAL = {"motorway", "motorway_link", "trunk", "trunk_link", "primary",
            "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"}
LOCAL = {"residential", "unclassified", "living_street"}

OUT_DIR = Path(__file__).resolve().parent
GPKG_NAME = "edge_exposure.gpkg"        # same names as the first script, so
CSV_NAME = "scenario_summary.csv"       # each run overwrites the old results
START = time.time()


def log(msg):
    print(f"[{time.time() - START:6.0f}s] {msg}", flush=True)



# Helpers

def first(x):
    if isinstance(x, list):
        return x[0] if x else None
    return x


def road_class(highway):
    h = first(highway)
    if h in ARTERIAL:
        return "arterial"
    if h in LOCAL:
        return "local"
    return "other"


def load_graph():
    w, s, e, n = CORE_BBOX
    bbox = (w - BUFFER_DEG, s - BUFFER_DEG, e + BUFFER_DEG, n + BUFFER_DEG)
    G = ox.graph_from_bbox(bbox=bbox, network_type="drive")
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    return G


def build_edge_table(G):
    edges = ox.graph_to_gdfs(G, nodes=False).reset_index()
    edges = edges.sort_values("travel_time").drop_duplicates(["u", "v"]).copy()
    edges["road_class"] = edges["highway"].apply(road_class)
    edges["highway_str"] = edges["highway"].apply(first)
    edges["name_str"] = edges["name"].apply(lambda x: first(x) if first(x) else "")

    #projected centroids grid cell id and lon/lat (for core test)
    cent = edges.to_crs(UTM_CRS).geometry.centroid
    edges["cx"] = (cent.x.values // SEGMENT_M).astype(int)
    edges["cy"] = (cent.y.values // SEGMENT_M).astype(int)
    ll = gpd.GeoSeries(cent.values, crs=UTM_CRS).to_crs(4326)
    edges["lon"] = ll.x.values
    edges["lat"] = ll.y.values
    return edges


def sample_od_pairs(G, n_pairs, seed):
    rng = np.random.default_rng(seed)
    nodes = ox.graph_to_gdfs(G, edges=False)
    w, s, e, n = CORE_BBOX
    core = nodes[(nodes.x.between(w, e)) & (nodes.y.between(s, n))]
    ids = core.index.to_numpy()
    xs, ys = core.x.to_dict(), core.y.to_dict()
    origins, dests = [], []
    while len(origins) < n_pairs:
        o, d = rng.choice(ids, 2, replace=False)
        if ox.distance.great_circle(ys[o], xs[o], ys[d], xs[d]) >= MIN_TRIP_M:
            origins.append(o)
            dests.append(d)
    return origins, dests


def route_batch(G, origins, dests, cpus="auto"):
    if cpus == "auto":
        cpus = 1 if len(origins) < 200 else None   # small batches: skip pool overhead
    return ox.routing.shortest_path(G, origins, dests, weight="travel_time", cpus=cpus)


def path_edges(path):
    return list(zip(path[:-1], path[1:])) if path else []


def edge_counts(paths):
    c = Counter()
    for p in paths:
        c.update(path_edges(p))
    return c


def disrupt(G, disrupted, mode, factor):
    """Modify G in place; return an undo list."""
    undo = []
    for u, v in disrupted:
        if not G.has_edge(u, v):
            continue
        for k in list(G[u][v].keys()):
            data = G[u][v][k]
            if mode == "close":
                undo.append((u, v, k, dict(data)))
                G.remove_edge(u, v, k)
            else:
                undo.append((u, v, k, data["travel_time"]))
                data["travel_time"] *= factor
    return undo


def restore(G, undo, mode):
    for u, v, k, x in undo:
        if mode == "close":
            G.add_edge(u, v, key=k, **x)
        else:
            G[u][v][k]["travel_time"] = x


def run_scenario(G, disrupted, base_paths, trips_by_edge, origins, dests, mode, factor):
    """Re-route only affected trips. Returns (net_diff Counter, n_affected, n_rerouted, n_unreachable)."""
    affected = sorted(set().union(*[trips_by_edge.get(e, ()) for e in disrupted]))
    if not affected:
        return None
    undo = disrupt(G, disrupted, mode, factor)
    try:
        new_paths = route_batch(G, [origins[i] for i in affected],
                                [dests[i] for i in affected])
    finally:
        restore(G, undo, mode)
    old = edge_counts([base_paths[i] for i in affected])
    new = edge_counts(new_paths)
    diff = Counter(new)
    diff.subtract(old)
    rerouted = sum(1 for i, p in zip(affected, new_paths) if p != base_paths[i])
    unreachable = sum(1 for p in new_paths if p is None)
    return diff, len(affected), rerouted, unreachable


def select_by_name(edges, names, bbox):
    w, s, e, n = bbox
    in_box = edges.geometry.intersects(box(w, s, e, n))

    def match(x):
        vals = x if isinstance(x, list) else [x]
        return any(v in names for v in vals if isinstance(v, str))

    hit = edges[in_box & edges["name"].apply(match)]
    return set(zip(hit["u"], hit["v"]))



#Main

def main():
    log("Loading network ...")
    G = load_graph()
    log(f"{len(G.nodes):,} nodes, {len(G.edges):,} edges")
    edges = build_edge_table(G)

    log(f"Sampling {N_OD_PAIRS} OD pairs ...")
    origins, dests = sample_od_pairs(G, N_OD_PAIRS, SEED)

    #timing probes: single core cost per route, and parallel cost per route
    t = time.time()
    route_batch(G, origins[:50], dests[:50], cpus=1)
    per_route_1 = (time.time() - t) / 50

    log("Baseline routing (all trips) ...")
    t = time.time()
    base_paths = route_batch(G, origins, dests, cpus=None)
    per_route_par = (time.time() - t) / len(origins)
    log(f"Baseline done: {per_route_1*1000:.0f} ms/route single-core, "
        f"{per_route_par*1000:.0f} ms/route parallel")

    unrouted = sum(1 for p in base_paths if p is None)
    if unrouted:
        log(f"  note: {unrouted} baseline trips had no route")

    trips_by_edge = {}
    for i, p in enumerate(base_paths):
        for e in set(path_edges(p)):
            trips_by_edge.setdefault(e, set()).add(i)
    base_counts = edge_counts(base_paths)

    # builds automatic arterial scenarios 
    w, s, e, n = CORE_BBOX
    cand = edges[edges["highway_str"].isin(SCENARIO_CLASSES)
                 & edges["lon"].between(w, e) & edges["lat"].between(s, n)].copy()
    cand["seg"] = (cand["name_str"] + "|" + cand["cx"].astype(str)
                   + "|" + cand["cy"].astype(str))
    scen = []
    for seg, grp in cand.groupby("seg"):
        dis = set(zip(grp["u"], grp["v"]))
        n_aff = len(set().union(*[trips_by_edge.get(x, ()) for x in dis]))
        if n_aff > 0:
            scen.append((seg, dis, n_aff, grp["name_str"].iloc[0]))
    log(f"{len(cand)} arterial edges -> {len(scen)} segments with at least 1 trip")

    # output table, saved after every stage so a long run is never lost 
    result = edges[["u", "v", "name_str", "highway_str", "road_class",
                    "length", "geometry"]].copy()
    keys = list(zip(result["u"], result["v"]))
    result["base_count"] = [base_counts.get(k, 0) for k in keys]
    rows = []

    def save():
        mean_cols = [f"exposure_mean_{m}" for m in MODES if f"exposure_mean_{m}" in result]
        if mean_cols:
            result["exposure_mean"] = result[mean_cols].mean(axis=1)
        gpd.GeoDataFrame(result, geometry="geometry", crs=edges.crs).to_file(
            OUT_DIR / GPKG_NAME, driver="GPKG")
        pd.DataFrame(rows).to_csv(OUT_DIR / CSV_NAME, index=False)

    def est_seconds(n_aff):
        return n_aff * (per_route_par if n_aff >= 200 else per_route_1)

    #  every arterial segment, under each disruption mode 
    for mode in MODES:
        plan = list(scen)
        random.Random(SEED).shuffle(plan)
        if MAX_SCEN_MINUTES is not None:        # optional, test runs only
            budget, used, kept = MAX_SCEN_MINUTES * 60, 0.0, []
            for item in plan:
                c = est_seconds(item[2])
                if used + c <= budget:
                    kept.append(item)
                    used += c
            plan = kept
        total_est = sum(est_seconds(i[2]) for i in plan)
        log(f"Mode '{mode}': running {len(plan)} of {len(scen)} segments "
            f"(rough estimate {total_est/60:.0f} min)")

        gain, n_gain, n_run = Counter(), Counter(), 0
        for k, (seg, dis, n_aff, name) in enumerate(plan, 1):
            out = run_scenario(G, dis, base_paths, trips_by_edge, origins, dests,
                               mode, FACTOR)
            if out is None:
                continue
            diff, n_a, n_r, n_u = out
            n_run += 1
            for edge, v in diff.items():
                if v > 0:
                    gain[edge] += v
                    n_gain[edge] += 1
            rows.append({"scenario": seg, "street": name, "mode": mode,
                         "disrupted_edges": len(dis), "trips_affected": n_a,
                         "trips_rerouted": n_r, "trips_unreachable": n_u})
            if k % 25 == 0:
                log(f"  {mode}: {k}/{len(plan)} scenarios done")

        result[f"exposure_total_{mode}"] = [gain.get(x, 0) for x in keys]
        result[f"exposure_mean_{mode}"] = result[f"exposure_total_{mode}"] / max(n_run, 1)
        result[f"n_gained_{mode}"] = [n_gain.get(x, 0) for x in keys]
        save()
        log(f"Mode '{mode}' finished and saved")

    #named case studies 
    # for name, cs in CASE_STUDIES.items():
    #     dis = select_by_name(edges, cs["names"], cs["bbox"])
    #     log(f"Case study '{name}': {len(dis)} edges")
    #     out = run_scenario(G, dis, base_paths, trips_by_edge, origins, dests,
    #                        cs["mode"], cs["factor"]) if dis else None
    #     if out is None:
    #         log("  !! no edges matched or no trips affected")
    #         continue
    #     diff, n_a, n_r, n_u = out
    #     result[f"{name}_diff"] = [diff.get(x, 0) for x in keys]
    #     rows.append({"scenario": name, "street": "|".join(cs["names"]), "mode": cs["mode"],
    #                  "disrupted_edges": len(dis), "trips_affected": n_a,
    #                  "trips_rerouted": n_r, "trips_unreachable": n_u})
    # save()

    log("Top 15 local streets by mean exposure:")
    top = (result[result.road_class == "local"]
           .sort_values("exposure_mean", ascending=False)
           .head(15)[["name_str", "exposure_mean", "length"]])
    print(top.to_string(index=False))
    gained = pd.concat([result[f"exposure_total_{m}"] > 0 for m in MODES], axis=1).any(axis=1)
    log(f"{gained.mean():.0%} of streets gained diverted traffic in at least one scenario")
    log(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()