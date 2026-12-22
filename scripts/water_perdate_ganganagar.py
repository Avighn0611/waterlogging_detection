"""Water map for every 12-day step, 2023-2025, Sri Ganganagar, plus daily rain.

What it does, in plain words:
  1. Cuts 2023-2025 into 12-day steps. The radar satellite (Sentinel-1) passes
     over the whole district once in each step (4 passes, 12 days apart each).
  2. For each step, finds water with the same rule as the monthly v2 script:
       radar dark (VV < -18 dB), not sand / built-up / slope, not dark most of
       the year before (dry sand), known water always kept; then, where the
       Sentinel-2 photo had a clear look in that step, the photo must agree
       (MNDWI > 0), and clearly wet photo pixels (MNDWI > 0.1) count on their own,
       but only if they are dark in blue light (fog and haze are bright).
     Where clouds hide the ground, radar water must also be at least 3 dB
     darker than the same spot in last year's dry months (Apr-Jun), so dry
     ploughed fields, which are dark every summer, drop out.
  3. Pulls daily rain (CHIRPS) as the district average, mm per day.
  4. For every pixel, works out:
       - wet share: in what share of the steps it was under water,
       - typical wet spell: when it gets wet, how many days it stays wet
         (on average, and the longest),
  5. Saves a picture per step, the tables and the summary maps.

Output: results/ganganagar_perdate_2023_2025/
  rain_daily.csv          date, rain_mm (district average)
  water_per_date.csv      one row per 12-day step: water km2, rain in the step
  maps/water_<date>.png   blue = water, grey = land
  steps/water_<date>.tif  100 m map per step: 1 water, 0 land, 255 not seen
  wet_share.tif           share of steps a pixel was wet (0-1), 100 m pixels
  wet_spell_days.tif      average days a pixel stays wet once wet
  longest_spell_days.tif  longest time a pixel stayed wet (days)
  (pictures and the summary table: scripts/plot_wet_maps.py;
   drying after rain: scripts/drying_after_rain.py)

Run (about 30-40 min in all; MAX_STEPS=20 does 20 steps per run, run again
to continue, nothing is lost):
  source .venv-ee/bin/activate
  MAX_STEPS=20 python scripts/water_perdate_ganganagar.py
"""
import csv
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import ee

from s1_monthly_water_ganganagar import connect

START, END = date(2023, 1, 1), date(2026, 1, 1)
STEP_DAYS = 12

WATER_CUTOFF_DB = -18
MAX_SLOPE_DEG = 5
DRY_SAND_SHARE = 0.5
KNOWN_WATER_PCT = 10
PHOTO_WET = 0.0
PHOTO_WATER = 0.1
MAX_BLUE = 1500         # photo-only water must have blue reflectance below 0.15 (not fog)
DROP_DB = 3            # no photo: radar must be this much darker than dry-season normal

ASSETS = "projects/waterlogging-analysis/assets/ganganagar"
MAX_STEPS = int(os.environ.get("MAX_STEPS", "1000"))   # do only this many per run
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "ganganagar_perdate_2023_2025")


def fetch(url, path, tries=6):
    """Download a file, waiting and trying again if Earth Engine says 'too busy'."""
    import time
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)    # only a whole file gets the real name
            return
        except Exception as err:
            if k == tries - 1:
                raise
            print("retry", os.path.basename(path), err, flush=True)
            time.sleep(10 * 2 ** k)


def steps():
    s = START
    while s < END:
        e = min(s + timedelta(days=STEP_DAYS), END)
        yield s, e
        s = e


def setup():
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
    landcover = ee.Image(ee.ImageCollection("ESA/WorldCover/v200").first()).select("Map")
    known_water = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
        .gt(KNOWN_WATER_PCT)
    )
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
    can_flood = landcover.neq(60).And(landcover.neq(50)).And(slope.lt(MAX_SLOPE_DEG))
    allowed, dry_ref = {}, {}
    for y in range(START.year, END.year):
        # Normal look of each spot in the dry months (Apr-Jun) of the year before
        dry_ref[y] = radar.filterDate(f"{y - 1}-04-01", f"{y - 1}-07-01").median()
        prev = radar.filterDate(f"{y - 1}-01-01", f"{y}-01-01")
        not_sand = prev.map(lambda i: i.lt(WATER_CUTOFF_DB)).mean().lt(DRY_SAND_SHARE)
        allowed[y] = can_flood.And(not_sand).Or(known_water)
    photos = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .map(lambda i: i.updateMask(i.select("SCL").remap([4, 5, 6, 7], [1, 1, 1, 1], 0)))
    )
    # Faster: use the saved copies of these masks if they exist (made once with
    # Export.image.toAsset). Working them out on the fly runs out of memory
    # when downloading whole-district files.
    for y in allowed:
        asset = f"{ASSETS}/masks_{y}"
        try:
            ee.data.getAsset(asset)
        except ee.EEException:
            continue
        saved = ee.Image(asset)
        allowed[y] = saved.select("allowed").eq(1)
        dry_ref[y] = saved.select("dry_ref")
    return district, region, radar, photos, (allowed, dry_ref)


def step_water(s, e, region, radar, photos, allowed):
    """1 = water, 0 = land, masked = no radar this step."""
    vv = radar.filterDate(str(s), str(e)).median()
    has_radar = vv.mask().gt(0)
    allowed, dry_ref = allowed
    radar_water = vv.lt(WATER_CUTOFF_DB).And(allowed[s.year]).unmask(0)
    # Under cloud there is no photo to check against. Then radar water must also
    # be clearly darker (by DROP_DB) than the same spot in last year's dry
    # months. Dry ploughed fields are dark every summer, so they drop out.
    dropped = vv.lt(dry_ref[s.year].subtract(DROP_DB)).unmask(0)
    p = photos.filterDate(str(s), str(e))
    clear = p.select("B3").count().unmask(0).gte(1)
    med = p.median()
    mndwi = med.normalizedDifference(["B3", "B11"]).unmask(-1)
    # Winter fog and haze can pass the cloud mask and look "wet". Clean water is
    # dark in blue light; fog is bright. So photo-only water must be dark in blue.
    not_fog = med.select("B2").lt(MAX_BLUE).unmask(0)
    water = (
        radar_water.And(clear.Not().And(dropped).Or(clear.And(mndwi.gt(PHOTO_WET))))
        .Or(clear.And(mndwi.gt(PHOTO_WATER)).And(not_fog))
    )
    water = ee.Image(0).where(water, 1).updateMask(has_radar.Or(clear)).clip(region)
    return water, radar_water, clear


def rain_daily(region):
    path = os.path.join(OUT, "rain_daily.csv")
    if os.path.exists(path):
        return
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(str(START), str(END))
    fc = chirps.map(lambda i: ee.Feature(None, {
        "date": i.date().format("YYYY-MM-dd"),
        "rain_mm": i.reduceRegion(ee.Reducer.mean(), region, 5000).get("precipitation"),
    }))
    rows = fc.reduceColumns(ee.Reducer.toList(2), ["date", "rain_mm"]).get("list").getInfo()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "rain_mm"])
        for d, r in rows:
            w.writerow([d, round(r, 2)])
    print("rain: saved", len(rows), "days", flush=True)


def one_step(s, e, district, region, radar, photos, allowed):
    water, radar_water, clear = step_water(s, e, region, radar, photos, allowed)
    area = ee.Image.pixelArea().divide(1e6)
    stats = ee.Image.cat([
        radar_water.clip(region).multiply(area).rename("radar"),
        water.unmask(0).multiply(area).rename("final"),
        clear.clip(region).multiply(area).rename("clear"),
        water.mask().gt(0).multiply(area).rename("seen"),
        ee.Image.constant(1).clip(region).multiply(area).rename("all"),
    ]).reduceRegion(ee.Reducer.sum(), region, scale=30, maxPixels=1e10, tileScale=4).getInfo()
    pic_path = os.path.join(OUT, "maps", f"water_{s}.png")
    if not os.path.exists(pic_path):
        land_water = water.unmask(2).visualize(min=0, max=2,
                                               palette=["e8e8e8", "1f5fbf", "ffffff"])
        outline = ee.Image().paint(district, 1, 2).visualize(palette=["333333"])
        pic = ee.ImageCollection([land_water.clip(region), outline]).mosaic()
        url = pic.getThumbURL({"region": region.bounds(), "dimensions": 800, "format": "png"})
        fetch(url, pic_path)
    row = {
        "step_start": str(s), "step_end": str(e - timedelta(days=1)),
        "radar_cleaned_km2": round(stats["radar"], 1),
        "water_km2": round(stats["final"], 1),
        "photo_clear_pct": round(100 * stats["clear"] / stats["all"]),
        "seen_pct": round(100 * stats["seen"] / stats["all"]),
    }
    print(row, flush=True)
    return row


def per_date(district, region, radar, photos, allowed):
    path = os.path.join(OUT, "water_per_date.csv")
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            done = {r["step_start"]: r for r in csv.DictReader(f)}
    todo = [(s, e) for s, e in steps() if str(s) not in done][:MAX_STEPS]
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(lambda se: one_step(*se, district, region, radar, photos, allowed),
                            todo):
            done[row["step_start"]] = row
            write_rows(path, done)


def write_rows(path, done):
    rain = {}
    rp = os.path.join(OUT, "rain_daily.csv")
    if os.path.exists(rp):
        with open(rp) as f:
            rain = {r["date"]: float(r["rain_mm"]) for r in csv.DictReader(f)}
    cols = ["step_start", "step_end", "rain_in_step_mm", "water_km2",
            "radar_cleaned_km2", "photo_clear_pct", "seen_pct"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for k in sorted(done):
            r = dict(done[k])
            s = date.fromisoformat(r["step_start"])
            e = date.fromisoformat(r["step_end"])
            r["rain_in_step_mm"] = round(sum(
                rain.get(str(s + timedelta(days=i)), 0) for i in range((e - s).days + 1)), 1)
            w.writerow(r)


def download_steps(region, radar, photos, allowed):
    """Save each step's water map as a 100 m GeoTIFF: 1 water, 0 land, 255 not seen."""
    folder = os.path.join(OUT, "steps")
    os.makedirs(folder, exist_ok=True)

    def get(se):
        s, e = se
        path = os.path.join(folder, f"water_{s}.tif")
        if os.path.exists(path):
            return
        water = step_water(s, e, region, radar, photos, allowed)[0]
        img = water.unmask(255).clip(region).unmask(255, False).toByte()
        url = img.getDownloadURL({"region": region.bounds(), "scale": 100,
                                  "crs": "EPSG:32643", "format": "GEO_TIFF"})
        fetch(url, path)
        print("saved", path, flush=True)

    todo = [se for se in steps()
            if not os.path.exists(os.path.join(folder, f"water_{se[0]}.tif"))][:MAX_STEPS]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, todo))


def summary_maps():
    """Wet share and wet spell length per pixel, worked out on this computer."""
    import numpy as np
    import rasterio
    files = [os.path.join(OUT, "steps", f"water_{s}.tif") for s, _ in steps()]
    with rasterio.open(files[0]) as src:
        prof = src.profile
        inside = src.read(1) != 255
    stack = np.stack([rasterio.open(f).read(1) for f in files])   # steps x rows x cols
    seen = stack != 255
    wet = stack == 1
    inside |= seen.any(0)

    wet_steps = wet.sum(0)
    wet_share = np.where(seen.sum(0) > 0, wet_steps / np.maximum(seen.sum(0), 1), np.nan)
    starts = wet.copy()
    starts[1:] &= ~wet[:-1]                     # wet now, not wet the step before
    spells = starts.sum(0)
    spell_days = np.where(spells > 0, wet_steps * STEP_DAYS / np.maximum(spells, 1), np.nan)
    run = np.zeros(wet.shape[1:], np.int16)
    longest = np.zeros_like(run)
    for w in wet:
        run = (run + 1) * w
        longest = np.maximum(longest, run)
    longest_days = np.where(longest > 0, longest * STEP_DAYS, np.nan)

    prof.update(dtype="float32", nodata=np.nan, count=1, compress="deflate")
    for name, arr in [("wet_share", wet_share), ("wet_spell_days", spell_days),
                      ("longest_spell_days", longest_days)]:
        arr = np.where(inside, arr, np.nan).astype("float32")
        with rasterio.open(os.path.join(OUT, f"{name}.tif"), "w", **prof) as dst:
            dst.write(arr, 1)
    return wet_share, longest_days, inside


def main():
    os.makedirs(os.path.join(OUT, "maps"), exist_ok=True)
    connect()
    district, region, radar, photos, allowed = setup()
    rain_daily(region)
    per_date(district, region, radar, photos, allowed)
    download_steps(region, radar, photos, allowed)
    n_tif = len([f for f in os.listdir(os.path.join(OUT, "steps")) if f.endswith(".tif")])
    if n_tif < len(list(steps())):
        print(f"{n_tif} step files so far; run again to continue")
        return
    summary_maps()
    print("Done:", OUT)


if __name__ == "__main__":
    main()
