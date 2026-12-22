"""Pick ~300 spots for a person to check by eye (wet / dry / not sure).

Plain words:
  - Uses the 12-day water maps (results/ganganagar_perdate_2023_2025/steps).
  - Picks spots our maps call wet and spots they call dry, spread over the
    district, the three years and all seasons. Some dry spots are picked close
    to wet ones, because those are the hard cases.
  - For each spot, finds a Sentinel-2 photo date inside that 12-day step where
    the sky over the spot was clear, so the checker can actually see the ground.
  - Writes two files:
      check_spots_for_checker.csv : spot id, latitude, longitude, photo date.
          Rows are shuffled and ids are random, so nothing hints at our answer.
      private/check_spots_answer_key.csv : the same spots with our map's answer.
          The private/ folder is kept out of GitHub.

Run:
  source .venv-ee/bin/activate
  python scripts/make_check_spots.py
"""
import csv
import glob
import os
import random
from datetime import date, timedelta

import ee
import numpy as np
import rasterio
from rasterio.warp import transform

from s1_monthly_water_ganganagar import connect

SEED = 2026
N_WET, N_DRY_NEAR, N_DRY = 150, 70, 150     # picked; spots without a clear photo drop out
TARGET = 300
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STEPS = os.path.join(ROOT, "results", "ganganagar_perdate_2023_2025", "steps")
OUT = os.path.join(ROOT, "results", "check_spots")
PRIVATE = os.path.join(ROOT, "private")


def season(d):
    m = d.month
    return ("winter" if m in (12, 1, 2) else "summer" if m in (3, 4, 5, 6)
            else "monsoon" if m in (7, 8, 9) else "after_monsoon")


def main():
    rng = random.Random(SEED)
    files = sorted(glob.glob(os.path.join(STEPS, "water_*.tif")))
    cands = {"wet": [], "dry_near_wet": [], "dry": []}
    for f in files:
        s = date.fromisoformat(os.path.basename(f)[6:16])
        with rasterio.open(f) as src:
            a = src.read(1)
            tr, crs = src.transform, src.crs
        wet = a == 1
        dry = a == 0
        # dry within ~1 km of water in the same step (hard cases)
        near = np.zeros_like(wet)
        for dy in range(-10, 11, 2):
            for dx in range(-10, 11, 2):
                near |= np.roll(np.roll(wet, dy, 0), dx, 1)
        for kind, mask in [("wet", wet), ("dry_near_wet", dry & near), ("dry", dry)]:
            rr, cc = np.nonzero(mask)
            if len(rr) == 0:
                continue
            take = rng.sample(range(len(rr)), min(len(rr), 30))
            for k in take:
                x, y = tr * (cc[k] + 0.5, rr[k] + 0.5)
                cands[kind].append((s, x, y, crs))

    picked = []
    for kind, n in [("wet", N_WET), ("dry_near_wet", N_DRY_NEAR), ("dry", N_DRY)]:
        # spread over seasons: same number from each season where possible
        by_season = {}
        for c in cands[kind]:
            by_season.setdefault(season(c[0]), []).append(c)
        per = -(-n // len(by_season))
        for lst in by_season.values():
            rng.shuffle(lst)
            picked += [(kind,) + c for c in lst[:per]]

    lons, lats = transform(picked[0][4], "EPSG:4326",
                           [p[2] for p in picked], [p[3] for p in picked])

    connect()
    photos = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    feats = []
    for i, (p, lon, lat) in enumerate(zip(picked, lons, lats)):
        s = p[1]
        feats.append(ee.Feature(ee.Geometry.Point(lon, lat), {
            "i": i, "start": str(s), "end": str(s + timedelta(days=12))}))

    def clear_date(f):
        pt = f.geometry()
        col = photos.filterBounds(pt).filterDate(f.get("start"), f.get("end"))

        def look(img):
            # 1 where the sky is clear (SCL 4-7) and not hazy (blue below 0.15)
            ok = (img.select("SCL").remap([4, 5, 6, 7], [1, 1, 1, 1], 0)
                  .And(img.select("B2").lt(1500)).rename("ok"))
            return img.set("ok", ok.reduceRegion(ee.Reducer.first(), pt, 10).get("ok"))
        good = col.map(look).filter(ee.Filter.eq("ok", 1))
        return f.set("photo_date", ee.Algorithms.If(
            good.size().gt(0),
            ee.Image(good.sort("system:time_start").first()).date().format("YYYY-MM-dd"),
            ""))

    dates = {}
    for k in range(0, len(feats), 60):
        res = ee.FeatureCollection(feats[k:k + 60]).map(clear_date) \
            .reduceColumns(ee.Reducer.toList(2), ["i", "photo_date"]).get("list").getInfo()
        dates.update({int(i): d for i, d in res})
        print("checked", k + 60, flush=True)

    rows = []
    for i, (p, lon, lat) in enumerate(zip(picked, lons, lats)):
        if dates.get(i):
            rows.append({"lat": round(lat, 5), "lon": round(lon, 5), "photo_date": dates[i],
                         "our_map_says": "wet" if p[0] == "wet" else "dry",
                         "kind": p[0], "season": season(p[1]), "step_start": str(p[1])})
    # keep the balance after dropping cloudy ones, trim to TARGET
    rng.shuffle(rows)
    want = {"wet": 130,
            "dry_near_wet": 50}
    want["dry"] = TARGET - want["wet"] - want["dry_near_wet"]
    final, used = [], {k: 0 for k in want}
    for r in rows:
        if used[r["kind"]] < want[r["kind"]]:
            final.append(r)
            used[r["kind"]] += 1
    rng.shuffle(final)
    ids = rng.sample(range(1000, 10000), len(final))
    for r, sid in zip(final, ids):
        r["spot_id"] = f"S{sid}"

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PRIVATE, exist_ok=True)
    with open(os.path.join(OUT, "check_spots_for_checker.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["spot_id", "latitude", "longitude", "photo_date", "your_answer",
                    "note"])
        for r in final:
            w.writerow([r["spot_id"], r["lat"], r["lon"], r["photo_date"], "", ""])
    with open(os.path.join(PRIVATE, "check_spots_answer_key.csv"), "w", newline="") as f:
        cols = ["spot_id", "latitude", "longitude", "photo_date", "our_map_says",
                "kind", "season", "step_start"]
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(final, key=lambda r: r["spot_id"]):
            w.writerow(dict(r, latitude=r["lat"], longitude=r["lon"]))
    print("spots:", len(final), used)
    from collections import Counter
    print(Counter((r["our_map_says"], r["season"]) for r in final))


if __name__ == "__main__":
    main()
