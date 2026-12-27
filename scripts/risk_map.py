"""First waterlogging risk map for Sri Ganganagar, from the possible causes only.

In plain words:
  1. "Risky" = wet for MIN_STEPS 12-day steps in a row or more (3 = about 1 month).
     Change it with:  MIN_STEPS=5 .venv-ee/bin/python scripts/risk_map.py
  2. Causes: height, slope, low-lying ground, rain, soil, distance to canals,
     rivers, depth of groundwater. (Drains are left out: OpenStreetMap has almost none
     mapped in this district.) No water index (MNDWI/NDWI) and no
     radar goes in, because those made the water maps.
  3. A Random Forest learns which mix of causes goes with long-wet land.
  4. Test: the district is cut into 10 km squares. Each square is scored by a
     model that never saw that square. All scores in the tables come from this.
  5. The final map uses a model trained on all squares.

Needs: risk_layers_ee.py and risk_wells.py first, plus in data/risk_layers/
  osm_waterways.json (OpenStreetMap canals, drains, rivers) and
  clay/sand_*.tif (SoilGrids).
Answer sheet: results/water_types/30m/waterlogging_30m.tif (1 = real waterlogging).
Long-wet land that is a pond, canal, rice or the 2025 flood is left out of training
and scoring, and so is all ground within 60 m of a canal or river line. LABEL_TIF=path.tif uses another map; LABEL_TIF="" uses all long-wet land.
Output folder can be changed with OUT_DIR.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
L = os.path.join(ROOT, "data", "risk_layers")
OUT = os.environ.get("OUT_DIR", os.path.join(ROOT, "results", "risk_map"))
WET = os.path.join(ROOT, "results", "ganganagar_perdate_2023_2025", "30m", "wet_share_30m.tif")
MIN_STEPS = int(os.environ.get("MIN_STEPS", "3"))
LABEL_TIF = os.environ.get("LABEL_TIF", os.path.join(
    ROOT, "results", "water_types", "30m", "waterlogging_30m.tif"))   # "" = all long-wet land
BLOCK_M, FOLDS, SEED = 10_000, 5, 42
CHANNEL_M = 60                       # ground this close to a canal or river line is skipped
CLASSES = ["very low", "low", "medium", "high", "very high"]
CUTS = [0.40, 0.70, 0.85, 0.95]      # share of the district below each class edge
NAMES = {
    "height": "Height above sea", "low_1km": "Lower/higher than land within 1 km",
    "low_5km": "Lower/higher than land within 5 km", "slope": "Slope",
    "above_drain": "Height above nearest natural drain", "rain_year": "Yearly rain",
    "rain_monsoon": "Monsoon rain", "clay_top": "Clay, top soil", "sand_top": "Sand, top soil",
    "clay_deep": "Clay, 30-60 cm", "sand_deep": "Sand, 30-60 cm",
    "dist_canal": "Distance to canal",
    "dist_river": "Distance to river (Ghaggar)", "groundwater": "Depth of groundwater (2022)",
}


def warp(path, band, like, resampling=Resampling.bilinear, nodata=None):
    out = np.full(like.shape, np.nan, "float32")
    with rasterio.open(path) as f:
        a = f.read(band).astype("float32")
        if nodata is not None:
            a[a == nodata] = np.nan
        reproject(a, out, src_transform=f.transform, src_crs=f.crs, src_nodata=np.nan,
                  dst_transform=like.transform, dst_crs=like.crs, dst_nodata=np.nan,
                  resampling=resampling)
    return out


def fill(a):
    bad = ~np.isfinite(a)
    if bad.any():
        idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
    return a


def factors(like):
    dem = np.full(like.shape, np.nan, "float32")
    for i in range(4):
        piece = warp(os.path.join(L, f"dem_part_{i}.tif"), 1, like, Resampling.nearest, -32768)
        dem = np.where(np.isfinite(dem), dem, piece / 10)
    dem = fill(dem)
    smooth = ndi.gaussian_filter(dem, 1.5)      # calm the speckle in this flat district
    gy, gx = np.gradient(smooth, 30)
    f = {"height": smooth,
         "low_1km": smooth - ndi.uniform_filter(dem, 67),
         "low_5km": smooth - ndi.uniform_filter(dem, 333),
         "slope": np.degrees(np.arctan(np.hypot(gx, gy))),
         "above_drain": fill(warp(os.path.join(L, "merit.tif"), 1, like, nodata=-9999)),
         "rain_year": fill(warp(os.path.join(L, "rain.tif"), 1, like)),
         "rain_monsoon": fill(warp(os.path.join(L, "rain.tif"), 2, like))}
    for n in ("clay", "sand"):
        for d, t in (("0-5cm", "top"), ("30-60cm", "deep")):
            f[f"{n}_{t}"] = fill(warp(os.path.join(L, f"{n}_{d}.tif"), 1, like, nodata=0)) / 10
    tr = Transformer.from_crs(4326, like.crs, always_xy=True)
    lines = {"canal": [], "drain": [], "river": []}
    with open(os.path.join(L, "osm_waterways.json")) as fh:
        for e in json.load(fh)["elements"]:
            kind = {"stream": "river"}.get(e["tags"]["waterway"], e["tags"]["waterway"])
            if kind in lines and len(e["geometry"]) > 1:
                x, y = tr.transform([p["lon"] for p in e["geometry"]],
                                    [p["lat"] for p in e["geometry"]])
                lines[kind].append({"type": "LineString", "coordinates": list(zip(x, y))})
    for k, g in lines.items():
        hit = rasterize(g, out_shape=like.shape, transform=like.transform, all_touched=True)
        f[f"dist_{k}"] = (ndi.distance_transform_edt(hit == 0) * 30).astype("float32")
    # Groundwater: nearby wells count more (inverse distance squared), on a 990 m grid
    with open(os.path.join(ROOT, "results", "risk_map", "wells_pre_monsoon_2022.csv")) as fh:
        wells = list(csv.DictReader(fh))
    wx, wy = tr.transform([float(w["lon"]) for w in wells], [float(w["lat"]) for w in wells])
    depth = np.array([float(w["depth_to_water_m"]) for w in wells])
    rows, cols = np.arange(0, like.shape[0], 33), np.arange(0, like.shape[1], 33)
    X = like.transform.c + 30 * (cols + .5)
    Y = like.transform.f - 30 * (rows + .5)
    d2 = (X[None, :, None] - np.array(wx)) ** 2 + (Y[:, None, None] - np.array(wy)) ** 2 + 500 ** 2
    grid = ((depth / d2).sum(-1) / (1 / d2).sum(-1)).astype("float32")
    r, c = np.mgrid[0:like.shape[0], 0:like.shape[1]].astype("float32") / 33
    f["groundwater"] = ndi.map_coordinates(grid, [r, c], order=1, mode="nearest")
    return {k: f[k].astype("float32") for k in NAMES}


def forest():
    return RandomForestClassifier(150, min_samples_leaf=20, max_samples=0.5, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    with rasterio.open(os.path.join(L, "longest_steps_30m.tif")) as like, rasterio.open(WET) as w:
        r0 = round((like.transform.f - w.transform.f) / 30)
        c0 = round((w.transform.c - like.transform.c) / 30)
        win = (slice(r0, r0 + w.height), slice(c0, c0 + w.width))
        inside = w.read(1) != 255
        steps = like.read(1)[win]
        steps = np.where(steps == 255, 0, steps)
        fac = {k: v[win] for k, v in factors(like).items()}
        prof, bounds, tf = w.profile, w.bounds, w.transform
    if LABEL_TIF:
        with rasterio.open(LABEL_TIF) as f:
            assert f.shape == inside.shape and f.transform == tf, "label grid differs"
            wet_map = (f.read(1) == 1) & inside
        keep = inside & (wet_map | (steps < MIN_STEPS))
    else:
        wet_map = (steps >= MIN_STEPS) & inside
        keep = inside
    # The canal or river channel itself is not land: leave it out of training and scoring
    keep &= (fac["dist_canal"] > CHANNEL_M) & (fac["dist_river"] > CHANNEL_M)
    X = np.stack([fac[k][keep] for k in NAMES], 1)
    y = wet_map[keep]
    rr, cc = np.nonzero(keep)
    block = (rr * 30 // BLOCK_M) * 1000 + cc * 30 // BLOCK_M
    ids = rng.permutation(np.unique(block))
    # Deal squares to folds so that each fold gets a similar amount of wet land
    wet_in = {b: n for b, n in zip(*np.unique(block[y], return_counts=True))}
    load, fold_of = np.zeros(FOLDS), {}
    for b in sorted(ids, key=lambda b: -wet_in.get(b, 0)):
        k = int(np.argmin(load))
        fold_of[b] = k
        load[k] += wet_in.get(b, 0) + 1
    fold = np.vectorize(fold_of.get)(block)
    print(f"wet land {y.sum() * 9e-4:.1f} km2 of {len(y) * 9e-4:.0f}; {len(ids)} squares", flush=True)

    def sample(mask):
        pos, neg = np.flatnonzero(mask & y), np.flatnonzero(mask & ~y)
        return np.concatenate([rng.choice(pos, min(20000, len(pos)), False),
                               rng.choice(neg, min(60000, len(neg)), False)])

    held = np.zeros(len(y), "float32")       # score from a model that never saw the square
    drop = np.zeros((FOLDS, len(NAMES)))
    per_fold = []
    for k in range(FOLDS):
        tr_i = sample(fold != k)
        m = forest().fit(X[tr_i], y[tr_i])
        te = np.flatnonzero(fold == k)
        held[te] = m.predict_proba(X[te])[:, 1]
        t = sample(fold == k)
        base = roc_auc_score(y[t], held[t])
        for j in range(len(NAMES)):          # how much worse without this cause?
            Z = X[t].copy()
            Z[:, j] = rng.permutation(Z[:, j])
            drop[k, j] = base - roc_auc_score(y[t], m.predict_proba(Z)[:, 1])
        per_fold.append(roc_auc_score(y[te], held[te]))
        print(f"fold {k + 1}: AUC {per_fold[-1]:.3f}", flush=True)

    edges = np.quantile(held, CUTS)
    cls = np.digitize(held, edges)
    rows = [[CLASSES[i], round((cls == i).sum() * 9e-4), round(y[cls == i].sum() * 9e-4, 1),
             round(100 * y[cls == i].sum() / y.sum(), 1), round(100 * y[cls == i].mean(), 2)]
            for i in range(5)]
    with open(os.path.join(OUT, "risk_classes_tested.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["class", "area_km2", "long_wet_km2", "share_of_all_long_wet_pct",
                                  "long_wet_inside_class_pct"]] + rows)
    single = {k: roc_auc_score(y, X[:, j]) for j, k in enumerate(NAMES)}
    order = np.argsort(-drop.mean(0))
    with open(os.path.join(OUT, "cause_importance.csv"), "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["cause", "score_drop_when_shuffled", "min_over_folds", "max_over_folds",
                    "median_on_long_wet_land", "median_on_other_land", "auc_alone"])
        for j in order:
            k = list(NAMES)[j]
            c.writerow([NAMES[k], *np.round([drop[:, j].mean(), drop[:, j].min(), drop[:, j].max(),
                                             np.median(X[y, j]), np.median(X[~y, j]),
                                             max(single[k], 1 - single[k])], 3)])
    summary = {"rule": os.path.relpath(LABEL_TIF, ROOT) if LABEL_TIF else f"wet {MIN_STEPS}+ steps of 12 days in a row",
               "long_wet_km2": round(float(y.sum() * 9e-4), 1), "squares": len(ids),
               "auc_all_held_out": round(float(roc_auc_score(y, held)), 3),
               "auc_per_fold": [round(float(a), 3) for a in per_fold],
               "average_precision": round(float(average_precision_score(y, held)), 3),
               "wet_share_of_district": round(float(y.mean()), 4)}

    a = sample(np.ones(len(y), bool))
    final = forest().fit(X[a], y[a])
    everywhere = np.stack([fac[k][inside] for k in NAMES], 1)
    score = np.concatenate([final.predict_proba(q)[:, 1]
                            for q in np.array_split(everywhere, 20)])
    fcls = np.digitize(score, np.quantile(score, CUTS))
    summary["note"] = "scores are held-out; the map uses a model trained on all squares"
    with open(os.path.join(OUT, "test_scores.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(open(os.path.join(OUT, "risk_classes_tested.csv")).read())
    print(open(os.path.join(OUT, "cause_importance.csv")).read())

    img = np.full(inside.shape, 255, "uint8")
    img[inside] = fcls + 1
    prof.update(dtype="uint8", nodata=255, compress="deflate", count=1)
    with rasterio.open(os.path.join(OUT, "risk_class_30m.tif"), "w", **prof) as f:
        f.write(img, 1)

    # Picture: risk classes, with the long-wet land outlined next to it
    small = img[::3, ::3].astype(float)
    small[small == 255] = np.nan
    wet_small = ndi.maximum_filter(wet_map, 3)[::3, ::3]
    cols = ["#f3efe6", "#e9d3a4", "#e0a458", "#c7622b", "#7a1f1f"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.6))
    ax[0].imshow(small, cmap=ListedColormap(cols), vmin=.5, vmax=5.5, interpolation="nearest")
    ax[0].set_title("First risk map, from causes only", fontsize=14)
    ax[0].legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec="#999") for c in cols[::-1]],
                 [f"{n} ({p}% of land)" for n, p in zip(CLASSES[::-1], (5, 10, 15, 30, 40))],
                 loc="lower left", frameon=False, title="Risk")
    ax[1].imshow(np.where(np.isfinite(small), 1.0, np.nan), cmap=ListedColormap(["#ececec"]))
    ax[1].imshow(np.where(wet_small & np.isfinite(small), 1.0, np.nan),
                 cmap=ListedColormap(["#0b4f8a"]), interpolation="nearest")
    ax[1].set_title("Land marked as waterlogged, 2023-2025 (from satellite)", fontsize=14)
    for q in ax:
        q.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=0.02)
    fig.savefig(os.path.join(OUT, "risk_map.png"), dpi=150)


if __name__ == "__main__":
    main()
