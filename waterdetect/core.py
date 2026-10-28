"""Raster loading, feature definitions, evaluation and geodesic area.

Sen1Floods11 S1 is already calibrated in dB. S2 is L1C TOA reflectance
scaled by 10,000. The benchmark labels are NEVER an inference input.
"""
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Geod

FEATURE_NAMES = [
    "vv_db", "vh_db", "vv_minus_vh_db", "blue", "green", "red",
    "nir", "swir1", "swir2", "ndwi", "mndwi", "ndvi", "ndmi",
]
MODEL_COLUMNS = {"sar_rf": list(range(3)), "optical_rf": list(range(3, 13)),
                 "fusion_rf": list(range(13))}
S2_BANDS = [2, 3, 4, 8, 12, 13]  # 1-based raster bands: B2,B3,B4,B8,B11,B12


def aligned(a, b):
    return (a.crs == b.crs and a.shape == b.shape
            and np.allclose(tuple(a.transform), tuple(b.transform), rtol=0, atol=1e-10))


def ratio(a, b):
    den = a + b
    return np.divide(a - b, den, out=np.zeros_like(a, dtype=np.float32),
                     where=np.abs(den) > 1e-6)


def features_from_arrays(s1, s2=None):
    vv, vh = s1.astype(np.float32)
    layers = [vv, vh, vv - vh]
    if s2 is not None:
        blue, green, red, nir, sw1, sw2 = s2.astype(np.float32) / 10000.0
        layers += [blue, green, red, nir, sw1, sw2,
                   ratio(green, nir), ratio(green, sw1), ratio(nir, red), ratio(nir, sw1)]
    return np.stack(layers, axis=-1).astype(np.float32)


def load_inputs(s1_path, s2_path=None):
    """Return features, input-only validity, georeferencing and optional RGB.

    Does not read reference masks. Source nodata/finite checks are not a cloud
    mask. No claim of autonomous cloud rejection is made for the optical branch.
    """
    with rasterio.open(s1_path) as a:
        if a.count != 2:
            raise ValueError("Expected two S1 bands in VV,VH order, calibrated in dB")
        s1 = a.read().astype(np.float32)
        valid = np.all(a.read_masks() > 0, axis=0) & np.all(np.isfinite(s1), axis=0)
        profile = a.profile.copy()
        rgb = None
        s2 = None
        if s2_path is not None:
            with rasterio.open(s2_path) as b:
                if b.count != 13 or not aligned(a, b):
                    raise ValueError("S2 must be an aligned 13-band Sen1Floods11 L1C image")
                s2 = b.read(S2_BANDS).astype(np.float32)
                valid &= np.all(b.read_masks(S2_BANDS) > 0, axis=0)
                valid &= np.all(np.isfinite(s2), axis=0)
                rgb = np.stack([s2[2], s2[1], s2[0]], axis=-1) / 10000.0
    feats = features_from_arrays(s1, s2)
    valid &= np.all(np.isfinite(feats), axis=-1)
    return feats, valid, profile, rgb


def load_reference(path, profile):
    with rasterio.open(path) as src:
        if (src.count != 1 or src.crs != profile["crs"]
                or src.shape != (profile["height"], profile["width"])
                or not np.allclose(tuple(src.transform), tuple(profile["transform"]), rtol=0, atol=1e-10)):
            raise ValueError("Reference mask does not align with inputs")
        y = src.read(1)
    if not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Unexpected reference codes; expected -1, 0, 1")
    return y


def confusion(y, prediction, weights=None):
    y = np.asarray(y).ravel()
    p = np.asarray(prediction).ravel()
    if len(y) != len(p) or not np.isin(y, [0, 1]).all() or not np.isin(p, [0, 1]).all():
        raise ValueError("Confusion requires equally sized, valid binary inputs")
    return np.bincount(2 * y.astype(int) + p.astype(int), weights=weights, minlength=4)


def metrics(counts):
    tn, fp, fn, tp = (float(x) for x in counts)
    def div(a, b):
        return a / b if b else None
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, pixels=tn+fp+fn+tp,
                precision=div(tp, tp+fp), recall=div(tp, tp+fn),
                f1=div(2*tp, 2*tp+fp+fn), iou=div(tp, tp+fp+fn),
                false_positive_rate=div(fp, fp+tn), accuracy=div(tp+tn, tn+fp+fn+tp))


def select_threshold(scores, y, weights, candidates, direction="greater"):
    rows = []
    for threshold in candidates:
        p = scores >= threshold if direction == "greater" else scores <= threshold
        m = metrics(confusion(y, p, weights))
        rows.append({"threshold": float(threshold), **m})
    # Grid is fixed in config. Highest weighted validation F1, first grid value on ties.
    best = max(rows, key=lambda row: row["f1"] if row["f1"] is not None else -1)
    return best["threshold"], rows


def predict_scores(bundle, features, valid, chunk=65536):
    cols = bundle["columns"]
    flat = features.reshape(-1, features.shape[-1])
    ids = np.flatnonzero(valid.ravel())
    out = np.full(len(flat), np.nan, np.float32)
    for start in range(0, len(ids), chunk):
        loc = ids[start:start+chunk]
        out[loc] = bundle["model"].predict_proba(flat[loc][:, cols])[:, 1]
    return out.reshape(valid.shape)


def write_outputs(prefix, probability, valid, profile, threshold):
    """Preserve input footprint; never use a label to decide output nodata."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    base = dict(driver="GTiff", height=profile["height"], width=profile["width"],
                count=1, crs=profile["crs"], transform=profile["transform"],
                compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    mask = np.full(valid.shape, 255, np.uint8)
    mask[valid] = probability[valid] >= threshold
    p = np.where(valid, probability, -9999).astype(np.float32)
    with rasterio.open(str(prefix)+"_water.tif", "w", dtype="uint8", nodata=255, **base) as dst:
        dst.write(mask, 1)
        dst.set_band_description(1, "0=non-water; 1=surface water; 255=input nodata")
        dst.update_tags(threshold=str(threshold), product="surface water, not waterlogging")
    with rasterio.open(str(prefix)+"_score.tif", "w", dtype="float32", nodata=-9999, **base) as dst:
        dst.write(p, 1)
        dst.set_band_description(1, "Random Forest water score; not calibrated probability")


def pixel_area_grid(profile):
    """WGS84 geodesic areas: an EPSG:4326 pixel is NOT assumed to be 100 m2."""
    if str(profile["crs"]) != "EPSG:4326":
        raise ValueError("Area helper is defined for this benchmark's EPSG:4326 rasters")
    t = profile["transform"]
    if abs(t.b) > 1e-12 or abs(t.d) > 1e-12:
        raise ValueError("Rotated grids are not supported by row-area helper")
    geod = Geod(ellps="WGS84")
    areas = []
    for row in range(profile["height"]):
        x0, y0 = t * (0, row)
        x1, y1 = t * (1, row+1)
        area, _ = geod.polygon_area_perimeter([x0,x1,x1,x0], [y0,y0,y1,y1])
        areas.append(abs(area))
    return np.broadcast_to(np.array(areas)[:, None], (profile["height"], profile["width"]))
