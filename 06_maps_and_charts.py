"""
06_maps_and_charts.py
Makes the final maps (title, legend, scale bar, north arrow, 300 dpi) and charts.
Reads files written by scripts 04 and 05 from the same folder as this script.
Saves PNGs to a "figures" subfolder.
"""
import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
UTM = 32617
DPI = 300
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

COL_HIGH = "#c0392b"
COL_OTHER = "#7f8c8d"
SEQ = ["#fee8c8", "#fdbb84", "#e34a33", "#7f0000"]  # 4 classes light -> dark


def p(name):
    return os.path.join(HERE, name)


#  helpers 
def north_arrow(ax, x=0.94, y=0.90, size=0.07):
    ax.annotate("", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6))
    ax.text(x, y + 0.012, "N", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=11, fontweight="bold")


def scale_bar(ax, length_km=2, x=0.06, y=0.05):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx = x0 + (x1 - x0) * x
    sy = y0 + (y1 - y0) * y
    L = length_km * 1000
    ax.plot([sx - 150, sx + L + 150], [sy, sy], color="white", lw=22, solid_capstyle="butt", zorder=20)
    ax.plot([sx, sx + L], [sy, sy], color="black", lw=3, solid_capstyle="butt", zorder=21)
    ax.plot([sx, sx + L / 2], [sy, sy], color="white", lw=1.5, solid_capstyle="butt", zorder=22)
    for xx, lab in [(sx, "0"), (sx + L / 2, f"{length_km/2:g}"), (sx + L, f"{length_km:g} km")]:
        ax.text(xx, sy + (y1 - y0) * 0.012, lab, ha="center", va="bottom", fontsize=8, zorder=23)


def finish_map(ax, title, subtitle=None):
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
    if subtitle:
        ax.text(0, 1.005, subtitle, transform=ax.transAxes, fontsize=8,
                color="#444444", va="bottom")
    north_arrow(ax)
    scale_bar(ax)


def classes_by_quantile(s, q=4):
    """Quartile classes 0..q-1 plus break values (computed on s)."""
    s = s.dropna()
    cls = pd.qcut(s.rank(method="first"), q, labels=False)
    breaks = [s[cls == k].min() for k in range(q)] + [s.max()]
    return cls, breaks


def legend_from_breaks(breaks, fmt="{:.1f}", unit=""):
    items = []
    for k in range(len(breaks) - 1):
        lo, hi = breaks[k], breaks[k + 1]
        items.append(Line2D([0], [0], color=SEQ[k], lw=3,
                            label=f"{fmt.format(lo)} – {fmt.format(hi)}{unit}"))
    return items


def pick(df, options):
    low = {c.lower(): c for c in df.columns}
    for o in options:
        if o.lower() in low:
            return low[o.lower()]
    return None


#  load 
f = p("edge_analysis_acs.gpkg")
if not os.path.exists(f):
    f = p("edge_analysis.gpkg")
edges = gpd.read_file(f).to_crs(UTM)
print(f"Loaded {len(edges):,} segments from {os.path.basename(f)}")
print("road_class values:", edges["road_class"].value_counts().to_dict())

rc = edges["road_class"].astype(str).str.lower()
is_local = rc.str.contains("local|resid|service|living|unclass")
if is_local.sum() == 0 or is_local.all():
    # fall back: local = rows where high_exposure is defined
    is_local = edges["high_exposure"].notna()
edges["is_local"] = is_local
local = edges[is_local].copy()
arterial = edges[~is_local].copy()
print(f"Local segments: {len(local):,}; non-local: {len(arterial):,}")

hi = local["high_exposure"].astype(float) == 1
local["len_km"] = local["length"] / 1000.0
local["crash_per_km"] = local["crashes"] / local["len_km"].clip(lower=0.02)

xmin, ymin, xmax, ymax = edges.total_bounds
pad = 600
XL, YL = (xmin - pad, xmax + pad), (ymin - pad, ymax + pad)

#  boundaries of the three cities
# cities = None
# try:
#     zf = [x for x in os.listdir(HERE) if x.startswith("tl_2024_26_place")]
#     cities = gpd.read_file(p(zf[0])) if zf else None
# except Exception:
#     cities = None


def base(ax):
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    arterial.plot(ax=ax, color="#bdbdbd", linewidth=0.35, zorder=1)


#  MAP 1: exposure on local streets 
expo_col = "exposure_mean" if "exposure_mean" in local.columns else "exposure_z"
cls, br = classes_by_quantile(local[expo_col])
local["expo_cls"] = cls
fig, ax = plt.subplots(figsize=(8.5, 10))
base(ax)
for k in range(4):
    sub = local[local["expo_cls"] == k]
    sub.plot(ax=ax, color=SEQ[k], linewidth=0.5 + 0.35 * k, zorder=2 + k)
finish_map(ax, "Diversion exposure on residential (local) streets",
           "Southwest Detroit, Midtown, Hamtramck, Highland Park | simulated closures/slowdowns of arterials")
leg = ax.legend(handles=legend_from_breaks(br, "{:.2g}") + [Line2D([0], [0], color="#bdbdbd", lw=1, label="Arterial / other roads")],
                title="Diversion exposure (quartiles of\nmean gained trips per scenario)", loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=True, fontsize=8, title_fontsize=8)
ax.text(0, -0.14, "Source: OpenStreetMap (osmnx) routing simulation, 20,000 OD trips x 2 disruption modes.",
        transform=ax.transAxes, fontsize=7, color="#555555")
fig.savefig(os.path.join(FIG, "map1_diversion_exposure.png"), dpi=DPI, bbox_inches="tight")
plt.close(fig)

#  MAP 2: high-exposure streets + crash rate 
fig, axes = plt.subplots(1, 2, figsize=(12.5, 9), gridspec_kw={'wspace': 0.02})
ax = axes[0]
base(ax)
local[~hi].plot(ax=ax, color=COL_OTHER, linewidth=0.45, zorder=2)
local[hi].plot(ax=ax, color=COL_HIGH, linewidth=1.1, zorder=3)
finish_map(ax, "A. High-exposure local streets", "Top quartile of diversion exposure")
ax.legend(handles=[Line2D([0], [0], color=COL_HIGH, lw=2, label="High exposure (top 25%)"),
                   Line2D([0], [0], color=COL_OTHER, lw=1, label="Other local streets"),
                   Line2D([0], [0], color="#bdbdbd", lw=1, label="Arterial / other roads")],
          loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=True, fontsize=8)

ax = axes[1]
base(ax)
cr = local["crash_per_km"]
pos = cr > 0
cls2 = pd.Series(0, index=local.index)
c3, br3 = classes_by_quantile(cr[pos], 3)
cls2[pos] = c3.reindex(cr[pos].index).astype(int) + 1
for k in range(4):
    sub = local[cls2 == k]
    sub.plot(ax=ax, color=SEQ[k], linewidth=0.5 + 0.35 * k, zorder=2 + k)
finish_map(ax, "B. Crash rate on local streets", "Crashes per km, 2021-2025 (SEMCOG)")
crash_handles = [Line2D([0], [0], color=SEQ[0], lw=3, label="No crashes")] + [
    Line2D([0], [0], color=SEQ[k + 1], lw=3, label=f"{br3[k]:.1f} – {br3[k + 1]:.1f}") for k in range(3)]
ax.legend(handles=crash_handles, title="Crashes per km (2021-2025)",
          loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=True, fontsize=8, title_fontsize=8)
fig.savefig(os.path.join(FIG, "map2_exposure_and_crashes.png"), dpi=DPI, bbox_inches="tight")
plt.close(fig)

#  MAP 3: pedestrian + speeding crashes on high-exposure streets 
fig, ax = plt.subplots(figsize=(8.5, 10))
base(ax)
local[~hi].plot(ax=ax, color="#d9d9d9", linewidth=0.4, zorder=2)
hp = local[hi & (local["ped"] > 0)]
hs = local[hi & (local["speeding"] > 0) & ~(local["ped"] > 0)]
hn = local[hi & ~(local["ped"] > 0) & ~(local["speeding"] > 0)]
hn.plot(ax=ax, color="#fcae91", linewidth=0.7, zorder=3)
hs.plot(ax=ax, color="#fb6a4a", linewidth=1.2, zorder=4)
hp.plot(ax=ax, color="#67000d", linewidth=1.6, zorder=5)
finish_map(ax, "High-exposure local streets with pedestrian or speeding crashes",
           "Top-quartile diversion exposure streets, 2021-2025")
ax.legend(handles=[Line2D([0], [0], color="#67000d", lw=2.5, label="Had pedestrian crash(es)"),
                   Line2D([0], [0], color="#fb6a4a", lw=2.5, label="Speeding-related crash(es), no pedestrian"),
                   Line2D([0], [0], color="#fcae91", lw=2, label="Other high-exposure streets"),
                   Line2D([0], [0], color="#d9d9d9", lw=1, label="Other local streets")],
          loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=True, fontsize=8)
fig.savefig(os.path.join(FIG, "map3_ped_speeding_high_exposure.png"), dpi=DPI, bbox_inches="tight")
plt.close(fig)

#  MAP 4: demographics (block groups) with high-exposure streets 
bgf = p("acs_blockgroups.gpkg")
if os.path.exists(bgf):
    bg = gpd.read_file(bgf).to_crs(UTM)
    bg = bg[bg.intersects(edges.unary_union.envelope.buffer(300))]
    panels = [("median_income", "Median household income ($)", "Greys", "{:,.0f}"),
              ("pct_no_vehicle", "Households without a vehicle (%)", "Blues", "{:.0f}"),
              ("pct_black", "Black residents (%)", "Purples", "{:.0f}")]
    panels = [t for t in panels if t[0] in bg.columns]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 8))
        axes = np.atleast_1d(axes)
        for ax, (col, lab, cmap, fmt) in zip(axes, panels):
            vals = bg[col].replace([np.inf, -np.inf], np.nan)
            q = vals.dropna().quantile([0, .2, .4, .6, .8, 1]).values
            q = np.unique(q)
            cm = plt.get_cmap(cmap, len(q) - 1)
            ax.set_xlim(*XL)
            ax.set_ylim(*YL)
            bgc = bg.copy()
            bgc["_c"] = pd.cut(vals, q, labels=False, include_lowest=True)
            bgc[bgc["_c"].isna()].plot(ax=ax, color="#f0f0f0", edgecolor="white", linewidth=0.3)
            for k in range(len(q) - 1):
                bgc[bgc["_c"] == k].plot(ax=ax, color=cm(k), edgecolor="white", linewidth=0.3)
            local[hi].plot(ax=ax, color=COL_HIGH, linewidth=0.7, zorder=5)
            finish_map(ax, lab, "Block groups (ACS 2020-2024) with high-exposure streets in red")
            handles = [Patch(facecolor=cm(k), edgecolor="#999999", linewidth=0.5, label=f"{fmt.format(q[k])} – {fmt.format(q[k+1])}")
                       for k in range(len(q) - 1)]
            handles += [Patch(facecolor="#f0f0f0", label="No data"),
                        Line2D([0], [0], color=COL_HIGH, lw=2, label="High-exposure local streets")]
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3,
                      frameon=True, fontsize=7.5, title="Quintiles", title_fontsize=8)
        fig.savefig(os.path.join(FIG, "map4_demographics.png"), dpi=DPI, bbox_inches="tight")
        plt.close(fig)

#  CHART 1: crash rate high vs other 
rows = []
for lab, col in [("All crashes", "crashes"), ("Pedestrian", "ped"), ("Speeding-related", "speeding")]:
    for grp, mask in [("High exposure (top 25%)", hi), ("Other local streets", ~hi)]:
        s = local[mask]
        rows.append((lab, grp, s[col].sum() / s["len_km"].sum()))
d = pd.DataFrame(rows, columns=["outcome", "group", "rate"])
fig, axs = plt.subplots(1, 3, figsize=(10, 4))
for ax, lab in zip(axs, ["All crashes", "Pedestrian", "Speeding-related"]):
    s = d[d.outcome == lab]
    bars = ax.bar(["High\nexposure", "Other\nlocal"], s["rate"], color=[COL_HIGH, COL_OTHER], width=0.6)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_title(lab, fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, s["rate"].max() * 1.18)
axs[0].set_ylabel("Crashes per km of street (2021-2025)")
fig.suptitle("Crash rates on high- vs other local streets", fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "chart1_crash_rates.png"), dpi=DPI, bbox_inches="tight")
plt.close(fig)

#  CHART 2: IRR forest plot 
rf = p("regression_results.csv")
if os.path.exists(rf):
    r = pd.read_csv(rf)
    print("regression_results.csv columns:", list(r.columns))
    c_spec = pick(r, ["spec", "specification", "sample"])
    c_out = pick(r, ["outcome", "dependent", "y"])
    c_mod = pick(r, ["model"])
    c_term = pick(r, ["term", "variable", "param"])
    c_irr = pick(r, ["IRR", "irr", "exp_coef"])
    c_lo = pick(r, ["IRR_lo", "irr_low", "ci_low", "ci_lower", "lo", "irr_lower", "irr_ci_low"])
    c_hi = pick(r, ["IRR_hi", "irr_high", "ci_high", "ci_upper", "hi", "irr_upper", "irr_ci_high"])
    if all([c_irr, c_lo, c_hi]):
        rr = r.copy()
        if c_mod:
            rr = rr[rr[c_mod].astype(str).str.contains("Poisson", case=False)]
        if c_term:
            rr = rr[rr[c_term].astype(str).str.contains("high_exposure|exposure", case=False)]
        if c_spec:
            rr = rr[rr[c_spec].astype(str).str.contains("top-quartile|indicator", case=False)]
        if len(rr):
            rr = rr.reset_index(drop=True)
            nice = {"crashes": "All crashes", "ped": "Pedestrian crashes", "speeding": "Speeding-related crashes"}
            labels = [nice.get(str(v), str(v)) for v in rr[c_out]] if c_out else [str(i) for i in range(len(rr))]
            fig, ax = plt.subplots(figsize=(7, 3.2))
            y = np.arange(len(rr))[::-1]
            ax.errorbar(rr[c_irr], y, xerr=[rr[c_irr] - rr[c_lo], rr[c_hi] - rr[c_irr]],
                        fmt="o", color=COL_HIGH, ecolor="#444444", capsize=4)
            ax.axvline(1, color="black", lw=0.8, ls="--")
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Incidence rate ratio (95% CI), high vs other local streets")
            ax.set_title("Crash risk on high-exposure local streets\n(Poisson, SE clustered by street; controls: traffic proxy, length offset)",
                         fontsize=10, fontweight="bold", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(os.path.join(FIG, "chart2_irr_forest.png"), dpi=DPI, bbox_inches="tight")
            plt.close(fig)
        else:
            print("Forest plot: no matching rows; check regression_results.csv labels.")
    else:
        print("Forest plot skipped: could not find IRR / CI columns. Paste the columns line above and I will adjust.")

#  CHART 3: demographics by exposure quartile 
qf = p("bg_exposure_quartiles.csv")
if os.path.exists(qf):
    q = pd.read_csv(qf)
    q = q.rename(columns={q.columns[0]: "quartile"})
    metrics = [("median_income", "Median income ($)"), ("pct_black", "% Black"),
               ("pct_white", "% White"), ("pct_no_vehicle", "% households with no vehicle")]
    metrics = [m for m in metrics if m[0] in q.columns]
    fig, axs = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 3.6))
    axs = np.atleast_1d(axs)
    for ax, (c, lab) in zip(axs, metrics):
        ax.bar(range(len(q)), q[c], color=SEQ + ["#7f0000"] * 4, width=0.65)
        ax.set_xticks(range(len(q)))
        ax.set_xticklabels([s.replace(" ", "\n", 1) for s in q["quartile"]], fontsize=7)
        ax.set_title(lab, fontsize=9, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        if c == "median_income":
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.suptitle("Median block-group demographics by street exposure quartile (Q1 lowest, Q4 highest)\n"
                 "No statistically significant trend in any measure (Spearman p > 0.20)",
                 fontsize=11, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "chart3_demographics_by_quartile.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)

print("Done. Figures saved in:", FIG)
for fn in sorted(os.listdir(FIG)):
    print("  ", fn)