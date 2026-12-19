"""Monthly water / no-water maps for Sri Ganganagar district from Sentinel-1 radar.

How it works (simple version):
  - Radar sends a signal to the ground. Calm water acts like a mirror and sends
    almost nothing back, so water looks very dark in radar images.
  - For each month we take all Sentinel-1 images over the district, smooth out
    the noise, and take the middle (median) value per pixel.
  - Pixels darker than a cut-off (-18 dB in the VV band) are marked as water.

Output (in results/ganganagar_s1_<year>/):
  - water_<year>_<MM>.png  : blue = water, light grey = land, per month
  - water_area_<year>.csv  : water area (km2) per month

Run:
  source .venv-ee/bin/activate
  python scripts/s1_monthly_water_ganganagar.py --year 2025
"""
import argparse
import csv
import os
import urllib.request

import ee
import google.oauth2.credentials
from ee import oauth

PROJECT = "waterlogging-analysis"
WATER_CUTOFF_DB = -18  # darker than this (VV band) = water


def connect():
    # The saved login only allows the Earth Engine + Cloud scopes, so ask for just those.
    args = oauth.get_credentials_arguments()
    args.pop("quota_project_id", None)
    args["scopes"] = [
        "https://www.googleapis.com/auth/earthengine",
        "https://www.googleapis.com/auth/cloud-platform",
    ]
    creds = google.oauth2.credentials.Credentials(None, **args)
    ee.Initialize(credentials=creds, project=PROJECT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    year = ap.parse_args().year

    connect()

    district = (
        ee.FeatureCollection("FAO/GAUL/2015/level2")
        .filter(ee.Filter.eq("ADM1_NAME", "Rajasthan"))
        .filter(ee.Filter.eq("ADM2_NAME", "Ganganagar"))
    )
    region = district.geometry()

    radar = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
    )

    out_dir = os.path.join(os.path.dirname(__file__), "..", "results", f"ganganagar_s1_{year}")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for month in range(1, 13):
        start = ee.Date.fromYMD(year, month, 1)
        imgs = radar.filterDate(start, start.advance(1, "month"))
        n = imgs.size().getInfo()
        if n == 0:
            print(f"{year}-{month:02d}: no images, skipped")
            rows.append([f"{year}-{month:02d}", 0, ""])
            continue

        # Smooth speckle noise, then take the monthly median.
        vv = imgs.map(lambda i: i.focal_median(50, "circle", "meters")).median().clip(region)
        water = vv.lt(WATER_CUTOFF_DB).rename("water")

        # Water area in km2
        area = (
            water.multiply(ee.Image.pixelArea())
            .reduceRegion(ee.Reducer.sum(), region, scale=30, maxPixels=1e10, bestEffort=True)
            .get("water")
        )
        km2 = round(ee.Number(area).divide(1e6).getInfo(), 2)
        rows.append([f"{year}-{month:02d}", n, km2])
        print(f"{year}-{month:02d}: {n} images, water = {km2} km2")

        # Picture: land light grey, water blue, district outline dark
        land_water = water.visualize(min=0, max=1, palette=["e8e8e8", "1f5fbf"])
        outline = ee.Image().paint(district, 1, 2).visualize(palette=["333333"])
        pic = ee.ImageCollection([land_water, outline]).mosaic()
        url = pic.getThumbURL({"region": region.bounds(), "dimensions": 1000, "format": "png"})
        urllib.request.urlretrieve(url, os.path.join(out_dir, f"water_{year}_{month:02d}.png"))

    csv_path = os.path.join(out_dir, f"water_area_{year}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["month", "radar_images", "water_km2"])
        w.writerows(rows)
    print("Saved to", out_dir)


if __name__ == "__main__":
    main()
