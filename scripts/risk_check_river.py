"""Does the risk map say anything beyond "close to the Ghaggar river"?

Compares, on 10 km squares the model never saw: (a) distance to river alone,
(b) all causes; then repeats the test only on land over 5 km from the river.
Output: results/risk_map/river_check.json
"""
import json
import os

import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from risk_map import BLOCK_M, CHANNEL_M, L, LABEL_TIF, MIN_STEPS, NAMES, OUT, WET, factors

rng = np.random.default_rng(42)
with rasterio.open(os.path.join(L, "longest_steps_30m.tif")) as like, rasterio.open(WET) as w:
    r0 = round((like.transform.f - w.transform.f) / 30)
    c0 = round((w.transform.c - like.transform.c) / 30)
    win = (slice(r0, r0 + w.height), slice(c0, c0 + w.width))
    inside = w.read(1) != 255
    s = like.read(1)[win]
    long_wet = (s != 255) & (s >= MIN_STEPS)
    if LABEL_TIF:                    # leave out ponds, canals, rice and the 2025 flood
        with rasterio.open(LABEL_TIF) as f:
            label = f.read(1) == 1
        inside &= label | ~long_wet
        long_wet = label
    fac = {k: v[win] for k, v in factors(like).items()}
    inside &= (fac["dist_canal"] > CHANNEL_M) & (fac["dist_river"] > CHANNEL_M)
    y = long_wet[inside]
    X = np.stack([fac[k][inside] for k in NAMES], 1)
rr, cc = np.nonzero(inside)
block = (rr * 30 // BLOCK_M) * 1000 + cc * 30 // BLOCK_M
river = X[:, list(NAMES).index("dist_river")]
out = {"long_wet_km2_by_distance_to_river": {
    f"{a}-{b} km": round(float(y[(river >= a * 1000) & (river < b * 1000)].sum() * 9e-4), 1)
    for a, b in [(0, 1), (1, 2), (2, 5), (5, 10), (10, 99)]}}


def test(use, name):
    idx = np.flatnonzero(use)
    pos, neg = idx[y[idx]], idx[~y[idx]]
    # Even random sample for scoring: every long-wet spot (up to 40000) and 80000 others
    i = np.concatenate([rng.choice(pos, min(40000, len(pos)), False),
                        rng.choice(neg, 80000, False)])
    ids = rng.permutation(np.unique(block[i]))
    fold = np.searchsorted(np.sort(ids), block[i])
    fold = rng.integers(0, 5, len(ids))[fold]
    p = np.zeros(len(i))
    for k in range(5):
        m = RandomForestClassifier(100, min_samples_leaf=20, max_samples=0.5, n_jobs=6,
                                   class_weight="balanced_subsample", random_state=1)
        p[fold == k] = m.fit(X[i][fold != k], y[i][fold != k]).predict_proba(X[i][fold == k])[:, 1]
    # Weight the "other" land up so shares are per real area
    wt = np.where(y[i], len(pos) / y[i].sum(), len(neg) / 80000)

    def caught(score, top=0.05):
        o = np.argsort(-score)
        n = np.searchsorted(np.cumsum(wt[o]), top * wt.sum())
        return round(100 * float(y[i][o[:n]].sum() / y[i].sum()), 1)
    out[name] = {"land_km2": round(len(idx) * 9e-4), "long_wet_km2": round(len(pos) * 9e-4, 1),
                 "auc_all_causes": round(float(roc_auc_score(y[i], p)), 3),
                 "auc_river_distance_only": round(float(roc_auc_score(y[i], -river[i])), 3),
                 "long_wet_caught_in_top5pct_all_causes": caught(p),
                 "long_wet_caught_in_top5pct_river_only": caught(-river[i])}
    print(name, out[name], flush=True)


print(out)
test(np.ones(len(y), bool), "whole district")
test(river > 5000, "over 5 km from the river")
with open(os.path.join(OUT, "river_check.json"), "w") as f:
    json.dump(out, f, indent=1)
