"""Download the risk-map layers that come from Earth Engine (small, light requests).

data/risk_layers/ (kept out of git)
  longest_steps_30m.tif  longest run of wet 12-day steps in 2023-2025 (255 = outside)
  merit.tif              height above nearest drain (m) and upstream area (km2), 90 m
  dem_part_0..3.tif      ground height, Copernicus 30 m (four pieces)
  rain.tif               mean yearly rain and mean Jul-Sep rain 2023-2025 (CHIRPS, ~5 km)

Run:  .venv-ee/bin/python scripts/risk_layers_ee.py
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import ee
import rasterio
from rasterio.merge import merge

from s1_monthly_water_ganganagar import connect
from water_perdate_ganganagar import ASSETS, ROOT, fetch

D = os.path.join(ROOT, "data", "risk_layers")


def get(img, name, region, scale):
    path = os.path.join(D, name)
    if not os.path.exists(path):
        fetch(img.getDownloadURL({"region": region, "scale": scale, "crs": "EPSG:32643",
                                  "format": "GEO_TIFF"}), path)
        print("saved", name, flush=True)
    return path


def labels(box):
    x0, y0, x1, y1 = box
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    img = ee.Image(f"{ASSETS}/wet_summary_30m").select("longest_steps").toByte().unmask(255, False)
    out = os.path.join(D, "longest_steps_30m.tif")
    if os.path.exists(out):
        return
    parts = [get(img, f"part_{i}.tif", ee.Geometry.Rectangle(b), 30) for i, b in enumerate(
        [(x0, y0, xm, ym), (x0, ym, xm, y1), (xm, y0, x1, ym), (xm, ym, x1, y1)])]
    srcs = [rasterio.open(p) for p in parts]
    mosaic, tr = merge(srcs, nodata=255, masked=False)
    prof = srcs[0].profile
    prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tr, nodata=255,
                compress="deflate")
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(mosaic)
    for s in srcs:
        s.close()
    for p in parts:
        os.remove(p)
    print("saved longest_steps_30m.tif", flush=True)


def dem(box):
    """Height in decimetres (whole numbers keep the files small), in four pieces."""
    x0, y0, x1, y1 = box
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    img = (col.mosaic().setDefaultProjection(col.first().projection()).resample("bilinear")
           .multiply(10).round().toInt16())
    for i, b in enumerate([(x0, y0, xm, ym), (x0, ym, xm, y1), (xm, y0, x1, ym), (xm, ym, x1, y1)]):
        get(img, f"dem_part_{i}.tif", ee.Geometry.Rectangle(b), 30)


def main():
    os.makedirs(D, exist_ok=True)
    connect()
    box = (72.60, 28.65, 74.36, 30.25)
    region = ee.Geometry.Rectangle(box)
    merit = ee.Image("MERIT/Hydro/v1_0_1").select(["hnd", "upa"]).toFloat().unmask(-9999)
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate("2023-01-01", "2026-01-01")
    rain = (chirps.sum().divide(3).rename("rain_year")
            .addBands(chirps.filter(ee.Filter.calendarRange(7, 9, "month")).sum().divide(3)
                      .rename("rain_jas"))).toFloat()
    jobs = {"labels": lambda: labels(box),
            "dem": lambda: dem(box),
            "merit": lambda: get(merit, "merit.tif", region, 90),
            "rain": lambda: get(rain, "rain.tif", region, 5000)}
    todo = sys.argv[1:] or list(jobs)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda k: jobs[k](), todo))


if __name__ == "__main__":
    main()
