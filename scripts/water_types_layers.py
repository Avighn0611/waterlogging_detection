"""Download the extra layers needed to sort wet land into types and to compare crops.

All on the same 100 m grid as the 12-day step maps
(results/ganganagar_perdate_2023_2025/steps), so they line up pixel for pixel.

  jrc_occurrence.tif   how often the spot was water in 1984-2021 (JRC, 0-100 %)
  worldcover.tif       land cover class (ESA WorldCover 2021; 40 = farmland)
  ndvi_kharif_YYYY.tif crop greenness at its high point, Aug-Oct (summer crop:
                       rice, cotton, guar), NDVI x 1000
  ndvi_rabi_YYYY.tif   crop greenness at its high point, mid Jan-Mar (winter
                       crop: wheat, mustard), NDVI x 1000
  worldcover_30m.tif   land cover at 30 m, 0 = outside

Run:  .venv-ee/bin/python scripts/water_types_layers.py
"""
import os
import subprocess

import ee
import google.oauth2.credentials

from s1_monthly_water_ganganagar import PROJECT, connect
from water_perdate_ganganagar import fetch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "water_types", "layers")
NODATA = -32768


def connect_any():
    """Use the saved Earth Engine login; if it has expired, borrow gcloud's (1 hour)."""
    try:
        connect()
        ee.Number(1).getInfo()
    except Exception:
        token = subprocess.check_output(["gcloud", "auth", "print-access-token"],
                                        text=True).strip()
        ee.Initialize(credentials=google.oauth2.credentials.Credentials(token),
                      project=PROJECT)


def main():
    connect_any()
    os.makedirs(OUT, exist_ok=True)
    district = (
        ee.FeatureCollection("FAO/GAUL/2015/level2")
        .filter(ee.Filter.eq("ADM1_NAME", "Rajasthan"))
        .filter(ee.Filter.eq("ADM2_NAME", "Ganganagar"))
    )
    region = district.geometry()
    photos = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
        .map(lambda i: i.updateMask(
            i.select("SCL").remap([4, 5, 6, 7], [1, 1, 1, 1], 0)
            .And(i.select("B2").lt(1500)))       # no cloud, no haze
            .normalizedDifference(["B8", "B4"]).rename("ndvi")
            .copyProperties(i, ["system:time_start"]))
    )

    def ndvi_peak(start, end):
        # 90th percentile, not the maximum, so a missed cloud edge does not count
        return photos.filterDate(start, end).reduce(ee.Reducer.percentile([90]))

    layers = {
        "jrc_occurrence": ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("occurrence").unmask(0).toInt16(),
        "worldcover": ee.Image(ee.ImageCollection("ESA/WorldCover/v200").first())
        .select("Map").toInt16(),
    }
    for y in (2023, 2024, 2025):
        layers[f"ndvi_kharif_{y}"] = ndvi_peak(f"{y}-08-01", f"{y}-11-01")
    for y in (2023, 2024, 2025, 2026):
        layers[f"ndvi_rabi_{y}"] = ndvi_peak(f"{y}-01-15", f"{y}-04-01")
    for name, img in layers.items():
        path = os.path.join(OUT, name + ".tif")
        if os.path.exists(path):
            continue
        if name.startswith("ndvi"):
            img = img.multiply(1000).round().toInt16()
        img = img.unmask(NODATA).clip(region).unmask(NODATA, False).toInt16()
        url = img.getDownloadURL({"region": region.bounds(), "scale": 100,
                                  "crs": "EPSG:32643", "format": "GEO_TIFF"})
        fetch(url, path)
        print("saved", path, flush=True)

    # Land cover at 30 m too (10 m classes sampled at 30 m), for
    # telling river channel from farmland beside it. Byte, 0 = outside.
    path = os.path.join(OUT, "worldcover_30m.tif")
    if not os.path.exists(path):
        wc = ee.Image(ee.ImageCollection("ESA/WorldCover/v200").first()).select("Map")
        import rasterio
        from rasterio.merge import merge
        img = wc.unmask(0).clip(region).unmask(0, False).toByte()
        b = region.bounds().coordinates().get(0).getInfo()
        x0, y0 = b[0]
        x1, y1 = b[2]
        parts = []
        for i, (ya, yb) in enumerate([(y0, (y0 + y1) / 2), ((y0 + y1) / 2, y1)]):
            p = os.path.join(OUT, f"wc_part_{i}.tif")      # one file may not pass 48 MB
            url = img.getDownloadURL({"region": ee.Geometry.Rectangle([x0, ya, x1, yb]),
                                      "scale": 30, "crs": "EPSG:32643", "format": "GEO_TIFF"})
            fetch(url, p)
            parts.append(p)
        srcs = [rasterio.open(p) for p in parts]
        mosaic, tr = merge(srcs, nodata=0)
        prof = srcs[0].profile
        prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tr, nodata=0,
                    compress="deflate")
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(mosaic)
        for s_, p in zip(srcs, parts):
            s_.close()
            os.remove(p)
        print("saved", path, flush=True)


if __name__ == "__main__":
    main()
