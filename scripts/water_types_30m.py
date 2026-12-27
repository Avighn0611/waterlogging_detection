"""30 m map of real waterlogging, on the same grid as wet_share_30m.tif.

1 = waterlogging: wet RISK_MIN_DAYS days or more in a row at 30 m (from the
    Earth Engine asset ganganagar/wet_summary_30m, band longest_steps), and not
    called ponds / canals, 2025 flood or rice fields by scripts/water_types.py,
    and more than 60 m from an OpenStreetMap canal or river line
0 = not waterlogging, 255 = outside the district

Run scripts/water_types.py first. Then:
  .venv-ee/bin/python scripts/water_types_30m.py
Output: results/water_types/30m/waterlogging_30m.tif, longest_steps_30m.tif
"""
import math
import os
import urllib.request

import ee
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject

from water_perdate_ganganagar import ASSETS
from water_types import OUT, RISK_MIN_DAYS, STEP_DAYS
from water_types_layers import connect_any
from water_channels import NEAR_M, channel

D = os.path.join(OUT, "30m")
GRID = os.path.join(OUT, "..", "ganganagar_perdate_2023_2025", "30m", "wet_share_30m.tif")


def download_longest():
    path = os.path.join(D, "longest_steps_30m.tif")
    if os.path.exists(path):
        return path
    connect_any()
    region = (ee.FeatureCollection("FAO/GAUL/2015/level2")
              .filter(ee.Filter.eq("ADM1_NAME", "Rajasthan"))
              .filter(ee.Filter.eq("ADM2_NAME", "Ganganagar")).geometry())
    img = (ee.Image(f"{ASSETS}/wet_summary_30m").select("longest_steps").toByte()
           .unmask(255).clip(region).unmask(255, False))
    b = region.bounds().coordinates().get(0).getInfo()
    x0, y0 = b[0]
    x1, y1 = b[2]
    parts = []
    for i, (xa, xb) in enumerate([(x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)]):
        for j, (ya, yb) in enumerate([(y0, (y0 + y1) / 2), ((y0 + y1) / 2, y1)]):
            p = os.path.join(D, f"part_{i}{j}.tif")
            url = img.getDownloadURL({"region": ee.Geometry.Rectangle([xa, ya, xb, yb]),
                                      "scale": 30, "crs": "EPSG:32643", "format": "GEO_TIFF"})
            urllib.request.urlretrieve(url, p)
            with rasterio.open(p, "r+") as f:
                f.nodata = 255          # 0 means "never wet", not "no data"
            parts.append(p)
    srcs = [rasterio.open(p) for p in parts]
    mosaic, tr = merge(srcs, nodata=255)
    prof = srcs[0].profile
    prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tr, nodata=255,
                compress="deflate")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(mosaic)
    for s, p in zip(srcs, parts):
        s.close()
        os.remove(p)
    return path


def main():
    os.makedirs(D, exist_ok=True)
    with rasterio.open(GRID) as g:
        prof, shape, tr = g.profile, g.shape, g.transform
        inside = g.read(1) != 255
    # put the 30 m longest-spell map exactly on the wet_share_30m grid
    longest = np.full(shape, 255, np.uint8)
    with rasterio.open(download_longest()) as src:
        reproject(rasterio.band(src, 1), longest, dst_transform=tr, dst_crs=prof["crs"],
                  src_nodata=255, dst_nodata=255, resampling=Resampling.nearest)
    types = np.full(shape, 255, np.uint8)
    with rasterio.open(os.path.join(OUT, "water_types.tif")) as src:
        reproject(rasterio.band(src, 1), types, dst_transform=tr, dst_crs=prof["crs"],
                  src_nodata=255, dst_nodata=255, resampling=Resampling.nearest)
    need = math.ceil(RISK_MIN_DAYS / STEP_DAYS)
    other = np.isin(types, [1, 2, 3])        # ponds / canals, 2025 flood, rice
    bed = channel(tr, shape)                 # within 60 m of a canal or river line
    other |= bed
    logged = (longest != 255) & (longest >= need) & ~other
    out = np.where(inside, logged.astype(np.uint8), 255).astype(np.uint8)
    prof.update(dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(os.path.join(D, "waterlogging_30m.tif"), "w", **prof) as dst:
        dst.write(out, 1)
    long_all = ((longest != 255) & (longest >= need) & inside).sum() * 0.0009
    print(f"wet {RISK_MIN_DAYS}+ days in a row at 30 m: {long_all:.1f} km2")
    print(f"of that, canal or river bed (within {NEAR_M} m of the lines): "
          f"{((longest != 255) & (longest >= need) & inside & bed).sum() * 0.0009:.1f} km2")
    print(f"of which real waterlogging (not ponds, flood, rice): {logged.sum() * 0.0009:.1f} km2")


if __name__ == "__main__":
    main()
