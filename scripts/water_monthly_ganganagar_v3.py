"""Monthly water maps for Sri Ganganagar district, version 3.

Version 3 = version 2 plus the two extra checks from the 12-day maps
(scripts/water_perdate_ganganagar.py):
  - fog / haze: photo-only water must be dark in blue light (B2 below 0.15),
  - under cloud (no photo check): radar water must also be at least 3 dB darker
    than the same spot in last year's dry months (Apr-Jun).
Results go to results/ganganagar_<year>_v3; the v2 results are left as they are.

---- version 2 notes ----

Why version 1 was wrong:
  Radar shows calm water as very dark. But dry sand and bare, freshly ploughed
  fields are also very dark. In April to June there is a lot of both, so
  version 1 (VV darker than -18 dB = water) marked 860 to 1480 km2 of dry land
  as water.

The version 2 rule, step by step:
  1. Radar check (Sentinel-1): monthly middle value of VV darker than -18 dB.
  2. Drop places that cannot be a flood:
       - sand / bare ground and built-up areas (ESA WorldCover 2021 map),
       - slopes steeper than 5 degrees (SRTM height map),
       - places that were dark on at least half of all radar dates in the year
         before (that is dry sand, not water).
     Places that are known to hold water (JRC Global Surface Water, water at
     least 10% of the time since 1984) are always kept.
  3. Photo check (Sentinel-2, where the sky was clear at least twice this month):
       - radar water only counts if the photo also looks wet (MNDWI > 0),
       - the photo alone counts as water when it is clearly wet (MNDWI > 0.1).
         This catches water standing between crops, which radar misses.
     Where clouds hide the ground all month (monsoon), the radar result is used.

Output (in results/ganganagar_2025_v2/):
  - water_<year>_<MM>.png : blue = water, grey = land, per month
  - water_area_<year>.csv : old area, radar-only cleaned area, final area (km2)
  - water_area_<year>.png : chart, old vs new

Run:
  source .venv-ee/bin/activate
  python scripts/water_monthly_ganganagar_v3.py --year 2025
"""
import argparse
import csv
import os
import urllib.request

import ee

from s1_monthly_water_ganganagar import connect

WATER_CUTOFF_DB = -18      # radar: darker than this (VV) = possibly water
MAX_SLOPE_DEG = 5          # water does not sit on slopes
DRY_SAND_SHARE = 0.5       # dark on this share of last year's dates = sand
KNOWN_WATER_PCT = 10       # JRC: water at least this % of the time
PHOTO_WET = 0.0            # Sentinel-2 MNDWI above this = looks wet
PHOTO_WATER = 0.1          # Sentinel-2 MNDWI above this = clearly water
MAX_BLUE = 1500          # photo-only water must be dark in blue (fog is bright)
DROP_DB = 3              # no photo: radar must be this much darker than dry-season normal
MIN_CLEAR_PHOTOS = 2       # clear Sentinel-2 looks needed to use the photo check


def km2(img, region):
    return img.multiply(ee.Image.pixelArea()).divide(1e6).reduceRegion(
        ee.Reducer.sum(), region, scale=30, maxPixels=1e10, tileScale=4
    )


MAX_MONTHS = int(os.environ.get("MAX_MONTHS", "12"))   # months to do in this run


def main():
    global MAX_MONTHS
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
        .map(lambda i: i.focal_median(50, "circle", "meters")
             .copyProperties(i, ["system:time_start"]))
    )

    # Fixed masks
    landcover = ee.Image(ee.ImageCollection("ESA/WorldCover/v200").first()).select("Map")
    known_water = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
        .gt(KNOWN_WATER_PCT)
    )
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
    can_flood = landcover.neq(60).And(landcover.neq(50)).And(slope.lt(MAX_SLOPE_DEG))

    # Places dark on most radar dates of the previous year = dry sand
    last_year = radar.filterDate(f"{year - 1}-01-01", f"{year}-01-01")
    dark_share = last_year.map(lambda i: i.lt(WATER_CUTOFF_DB)).mean()
    not_sand = dark_share.lt(DRY_SAND_SHARE)
    dry_ref = radar.filterDate(f"{year - 1}-04-01", f"{year - 1}-07-01").median()

    photos = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        # keep only clear pixels: vegetation, bare soil, water, unclassified
        .map(lambda i: i.updateMask(i.select("SCL").remap([4, 5, 6, 7], [1, 1, 1, 1], 0)))
    )

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = os.path.join(root, "results", f"ganganagar_{year}_v3")
    os.makedirs(out_dir, exist_ok=True)

    old = {}
    old_csv = os.path.join(root, "results", f"ganganagar_s1_{year}", f"water_area_{year}.csv")
    if os.path.exists(old_csv):
        with open(old_csv) as f:
            old = {r["month"]: r["water_km2"] for r in csv.DictReader(f)}

    csv_path = os.path.join(out_dir, f"water_area_{year}.csv")
    cols = ["month", "old_water_km2", "radar_cleaned_km2", "final_water_km2", "photo_clear_pct"]
    done = {}
    if os.path.exists(csv_path):       # carry on from an earlier, unfinished run
        with open(csv_path) as f:
            done = {r["month"]: [r[c] for c in cols] for r in csv.DictReader(f)}
    for month in range(1, 13):
        label = f"{year}-{month:02d}"
        if label in done:
            continue
        if MAX_MONTHS <= 0:
            break
        MAX_MONTHS -= 1
        start = ee.Date.fromYMD(year, month, 1)
        end = start.advance(1, "month")

        vv = radar.filterDate(start, end).median().clip(region)
        radar_water = vv.lt(WATER_CUTOFF_DB).And(can_flood.And(not_sand).Or(known_water))

        month_photos = photos.filterDate(start, end)
        clear = month_photos.select("B3").count().unmask(0).gte(MIN_CLEAR_PHOTOS)
        med = month_photos.median()
        mndwi = med.normalizedDifference(["B3", "B11"]).unmask(-1)
        not_fog = med.select("B2").lt(MAX_BLUE).unmask(0)
        dropped = vv.lt(dry_ref.subtract(DROP_DB)).unmask(0)

        water = (
            radar_water.And(clear.Not().And(dropped).Or(clear.And(mndwi.gt(PHOTO_WET))))
            .Or(clear.And(mndwi.gt(PHOTO_WATER)).And(not_fog))
        )
        # Copy onto a plain 0 image: the JRC layer has soft edges in its mask,
        # which otherwise show up as white holes in the pictures.
        water = ee.Image(0).where(water, 1).clip(region)

        stats = km2(
            ee.Image.cat([
                radar_water.rename("radar"),
                water.rename("final"),
                clear.rename("clear"),
                ee.Image.constant(1).clip(region).rename("all"),
            ]),
            region,
        ).getInfo()
        clear_pct = round(100 * stats["clear"] / stats["all"])
        row = [label, old.get(label, ""), round(stats["radar"], 1), round(stats["final"], 1), clear_pct]
        done[label] = row
        print(f"{label}: old {row[1]}  radar-only cleaned {row[2]}  final {row[3]} km2"
              f"  (photos clear over {clear_pct}% of district)", flush=True)

        land_water = water.visualize(min=0, max=1, palette=["e8e8e8", "1f5fbf"])
        outline = ee.Image().paint(district, 1, 2).visualize(palette=["333333"])
        pic = ee.ImageCollection([land_water, outline]).mosaic()
        url = pic.getThumbURL({"region": region.bounds(), "dimensions": 1000, "format": "png"})
        urllib.request.urlretrieve(url, os.path.join(out_dir, f"water_{year}_{month:02d}.png"))
        with open(csv_path, "w", newline="") as f:      # save after every month
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(done[k] for k in sorted(done))
    print("Saved to", out_dir)


if __name__ == "__main__":
    main()
