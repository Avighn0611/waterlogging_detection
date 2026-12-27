"""Sort every wet spot into a type, then compare crops on long-wet and quick-dry land.

Uses the 92 twelve-day water maps (results/ganganagar_perdate_2023_2025/steps)
and the layers from scripts/water_types_layers.py. Everything is on the 100 m grid.

Types, checked in this order (the first one that fits wins):
  1 ponds, canals,  water most of the time: JRC says water in more than 50 % of
    river bed       1984-2021, or ESA land cover says open water, or wet in more
                    than 60 % of our steps; or on a canal or river line from
                    OpenStreetMap (scripts/water_channels.py)
  2 2025 flood      first wet on or after 30 Aug 2025 (when the Ghaggar rose)
                    and never wet before that in 2023-2025 (the short, cloudy
                    last step, 28-31 Dec 2025, is left out of this test)
  3 rice fields     wet between mid June and mid August (planting time) in at
                    least 2 of the 3 years, dry again by October each time, and
                    very green (NDVI 0.6 or more) in Aug-Oct of those years
  4 waterlogging    wet for RISK_MIN_DAYS days or more in a row (default 30)
  5 short wet       everything else that was ever wet (rain puddles, a few days)

The rule for "risky land" is RISK_MIN_DAYS. Change it with an environment
variable, e.g. RISK_MIN_DAYS=60 to count only land wet 2 months in a row.

Crop check: for each year, farmland that stayed wet RISK_MIN_DAYS or more after
the monsoon is compared with farmland in the same 2 km square that was wet for
only one step (it dried quickly). Greenness (NDVI) is compared for that summer
crop (Aug-Oct) and the next winter crop (mid Jan-Mar).

Output: results/water_types/
  water_types.tif        1-5 as above, 0 never wet, 255 outside
  water_types.png        the map
  water_types_km2.csv    area of each type
  flood_2025_by_step.csv how much of the 2025 flood water was there in each step
  crop_compare.csv       greenness on long-wet vs quick-dry farmland, by year

Run:  .venv-ee/bin/python scripts/water_types.py
"""
import csv
import glob
import math
import os
from datetime import date

import numpy as np
import rasterio

from water_channels import channel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STEPS = os.path.join(ROOT, "results", "ganganagar_perdate_2023_2025", "steps")
OUT = os.path.join(ROOT, "results", "water_types")
LAYERS = os.path.join(OUT, "layers")
STEP_DAYS = 12
RISK_MIN_DAYS = int(os.environ.get("RISK_MIN_DAYS", "30"))
RISK_STEPS = math.ceil(RISK_MIN_DAYS / STEP_DAYS)       # 30 days -> 3 steps
FLOOD_START = date(2025, 8, 30)
PERMANENT_JRC = 50
PERMANENT_SHARE = 0.6
RICE_GREEN = 600            # NDVI x 1000
SQUARE = 20                 # 20 pixels of 100 m = 2 km
NAMES = {1: "ponds, canals, river bed", 2: "2025 flood", 3: "rice fields",
         4: "waterlogging", 5: "short wet (rain puddles)"}
COLOURS = {0: "#e8e6df", 1: "#1f4e9c", 2: "#d9480f", 3: "#2f9e44", 4: "#7b2cbf",
           5: "#a5c8e4"}


def layer(name):
    with rasterio.open(os.path.join(LAYERS, name + ".tif")) as src:
        return src.read(1)


def longest_run(wet):
    run = np.zeros(wet.shape[1:], np.int16)
    best = np.zeros_like(run)
    for w in wet:
        run = (run + 1) * w
        best = np.maximum(best, run)
    return best


def main():
    files = sorted(glob.glob(os.path.join(STEPS, "water_*.tif")))
    dates = [date.fromisoformat(os.path.basename(f)[6:16]) for f in files]
    with rasterio.open(files[0]) as src:
        prof = src.profile
    stack = np.stack([rasterio.open(f).read(1) for f in files])
    wet, seen = stack == 1, stack != 255
    inside = seen.any(0)
    ever = wet.any(0)
    share = wet.sum(0) / np.maximum(seen.sum(0), 1)
    longest = longest_run(wet)
    jrc, cover = layer("jrc_occurrence"), layer("worldcover")
    years = (2023, 2024, 2025)
    kharif = {y: layer(f"ndvi_kharif_{y}") for y in years}
    rabi = {y: layer(f"ndvi_rabi_{y}") for y in (2024, 2025, 2026)}
    d = np.array(dates)

    # 1 ponds / canals
    permanent = ever & ((jrc > PERMANENT_JRC) | (cover == 80) | (share > PERMANENT_SHARE)
                        | channel(prof["transform"], cover.shape))
    # 2 2025 flood
    i_flood = dates.index(FLOOD_START)
    # the last step (28-31 Dec 2025) is only 4 days and half cloudy: not used here
    flood = wet[i_flood:-1].any(0) & ~wet[:i_flood].any(0)
    # 3 rice: wet at planting time, dry by October, green crop after
    rice_years = np.zeros(wet.shape[1:], np.int8)
    for y in years:
        plant = (d >= date(y, 6, 10)) & (d < date(y, 8, 20))
        autumn = (d >= date(y, 10, 1)) & (d < date(y, 12, 1))
        ok = (wet[plant].any(0) & ~wet[autumn].any(0) & (kharif[y] >= RICE_GREEN))
        rice_years += ok
    rice = rice_years >= 2
    # 4 waterlogging
    logged = longest >= RISK_STEPS

    types = np.where(ever, 5, 0).astype(np.uint8)
    for code, mask in [(4, logged), (3, rice), (2, flood), (1, permanent)]:
        types[ever & mask & (types >= code)] = code
    types[~inside] = 255

    os.makedirs(OUT, exist_ok=True)
    prof.update(dtype="uint8", nodata=255, count=1, compress="deflate")
    with rasterio.open(os.path.join(OUT, "water_types.tif"), "w", **prof) as dst:
        dst.write(types, 1)

    # Areas (100 m pixel = 0.01 km2)
    rows = []
    for code, name in NAMES.items():
        m = types == code
        rows.append({"type": name, "km2": round(m.sum() / 100, 1),
                     "on_farmland_km2": round((m & (cover == 40)).sum() / 100, 1),
                     "wet_30_days_or_more_km2": round((m & (longest >= 3)).sum() / 100, 1)})
    with open(os.path.join(OUT, "water_types_km2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"rule for waterlogging: wet {RISK_MIN_DAYS}+ days in a row ({RISK_STEPS} steps)")
    logged_but_rice = (rice & logged & ever & ~permanent & ~flood).sum() / 100
    print("rice fields that also stayed wet long enough to count as waterlogging:",
          logged_but_rice, "km2")
    old_wet = ((types == 4) & (jrc > 10)).sum() / 100
    print("waterlogging land that JRC also saw wet in 1984-2021:", old_wet, "km2")

    # 2025 flood check, step by step
    with open(os.path.join(OUT, "flood_2025_by_step.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step_start", "flood_water_km2", "all_water_km2"])
        for i in range(i_flood - 4, len(dates)):
            w.writerow([dates[i], round((wet[i] & (types == 2)).sum() / 100, 1),
                        round(wet[i].sum() / 100, 1)])
    fl_long = ((types == 2) & (longest >= RISK_STEPS)).sum() / 100
    print("2025 flood land that then stayed wet", RISK_MIN_DAYS, "+ days:", fl_long, "km2")
    ys, xs = np.nonzero(types == 2)
    print("2025 flood centre (UTM 43N):", prof["transform"] * (xs.mean(), ys.mean()))

    # Crop check
    farm = cover == 40
    out = []
    for y in years:
        season = (d >= date(y, 7, 1)) & (d < date(y + 1, 1, 1))
        w_y = wet[season]
        long_y = longest_run(w_y) >= RISK_STEPS
        quick_y = (w_y.sum(0) == 1)
        long_y &= farm & ~permanent & ~rice
        quick_y &= farm & ~permanent & ~rice
        for crop_name, ndvi in [(f"summer crop {y} (Aug-Oct)", kharif[y]),
                                (f"winter crop {y + 1} (Jan-Mar)", rabi[y + 1])]:
            diffs, n_long, n_quick, lv, qv = [], 0, 0, [], []
            H, W = ndvi.shape
            for r0 in range(0, H, SQUARE):
                for c0 in range(0, W, SQUARE):
                    sl = (slice(r0, r0 + SQUARE), slice(c0, c0 + SQUARE))
                    good = ndvi[sl] > -32768
                    a = ndvi[sl][long_y[sl] & good]
                    b = ndvi[sl][quick_y[sl] & good]
                    if len(a) >= 3 and len(b) >= 3:
                        diffs.append(np.median(a) - np.median(b))
                        n_long += len(a)
                        n_quick += len(b)
                        lv.append(np.median(a))
                        qv.append(np.median(b))
            if not diffs:
                continue
            diffs = np.array(diffs) / 1000
            out.append({
                "crop": crop_name,
                "squares_compared": len(diffs),
                "long_wet_km2": n_long / 100, "quick_dry_km2": n_quick / 100,
                "ndvi_long_wet": round(np.median(lv) / 1000, 3),
                "ndvi_quick_dry": round(np.median(qv) / 1000, 3),
                "difference": round(float(np.median(diffs)), 3),
                "share_of_squares_long_wet_worse": round(float((diffs < 0).mean()), 2),
            })
    with open(os.path.join(OUT, "crop_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, out[0].keys())
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)

    # Map
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    show = np.where(types == 255, np.nan, types.astype(float))
    cmap = ListedColormap([COLOURS[k] for k in range(6)])
    fig, ax = plt.subplots(figsize=(9, 9), dpi=150)
    ax.imshow(show, cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title("Sri Ganganagar: what kind of water, 2023-2025\n"
                 f"(waterlogging = wet {RISK_MIN_DAYS}+ days in a row)", fontsize=12)
    km = {r["type"]: r["km2"] for r in rows}
    ax.legend(handles=[Patch(color=COLOURS[k], label=f"{NAMES[k]}  {km[NAMES[k]]} km²")
                       for k in (4, 3, 2, 1, 5)] + [Patch(color=COLOURS[0], label="never wet")],
              loc="lower left", fontsize=9, frameon=True)
    fig.savefig(os.path.join(OUT, "water_types.png"), bbox_inches="tight")


if __name__ == "__main__":
    main()
