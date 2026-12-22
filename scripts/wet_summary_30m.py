"""Wet share and wet spells at full 30 m detail (the 100 m maps miss small water).

Needs the Earth Engine asset ganganagar/wet_summary_30m (bands wet_steps,
seen_steps, spells, longest_steps, counted over the 92 twelve-day steps), made
once with Export.image.toAsset from the same rules as water_perdate_ganganagar.py.

Output (results/ganganagar_perdate_2023_2025/30m/):
  wet_share_30m.png     picture for the paper (Figure 4)
  wet_share_30m.tif     wet share in percent (0-100), 255 = outside district
  wet_summary_30m.csv   same table as wet_summary.csv, at 30 m
"""
import csv
import os
import urllib.request

import ee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from rasterio.merge import merge

from water_perdate_ganganagar import ASSETS, OUT, STEP_DAYS, connect

D = os.path.join(OUT, "30m")


def main():
    os.makedirs(D, exist_ok=True)
    connect()
    region = (ee.FeatureCollection("FAO/GAUL/2015/level2")
              .filter(ee.Filter.eq("ADM1_NAME", "Rajasthan"))
              .filter(ee.Filter.eq("ADM2_NAME", "Ganganagar")).geometry())
    a = ee.Image(f"{ASSETS}/wet_summary_30m")
    wet, seen = a.select("wet_steps"), a.select("seen_steps")
    spells, longest = a.select("spells"), a.select("longest_steps")
    share = wet.divide(seen.max(1))
    spell_days = wet.multiply(STEP_DAYS).divide(spells.max(1))
    longest_days = longest.multiply(STEP_DAYS)

    area = ee.Image.pixelArea().divide(1e6)
    classes = {
        "how often wet|never wet": wet.eq(0),
        "how often wet|wet in under 5% of steps": wet.gt(0).And(share.lt(0.05)),
        "how often wet|wet in 5-10% of steps": share.gte(0.05).And(share.lt(0.10)),
        "how often wet|wet in 10-25% of steps": share.gte(0.10).And(share.lt(0.25)),
        "how often wet|wet in over 25% of steps": share.gte(0.25),
        "usual stay once wet|dries within ~12 days": wet.gt(0).And(spell_days.lt(24)),
        "usual stay once wet|stays ~24-35 days": spell_days.gte(24).And(spell_days.lt(36)),
        "usual stay once wet|stays ~36-59 days": spell_days.gte(36).And(spell_days.lt(60)),
        "usual stay once wet|stays 60+ days": spell_days.gte(60),
        "longest stay|wet 1 month or more in a row": longest_days.gte(36),
        "longest stay|wet 2 months or more": longest_days.gte(60),
        "longest stay|wet 3 months or more": longest_days.gte(90),
        "longest stay|wet 6 months or more": longest_days.gte(180),
        "district|total area": ee.Image(1),
    }
    names = list(classes)
    img = ee.Image.cat([classes[k].rename(f"c{i}") for i, k in enumerate(names)]).multiply(area)
    sums = img.reduceRegion(ee.Reducer.sum(), region, 30, maxPixels=1e10,
                            tileScale=8).getInfo()
    old = {}
    with open(os.path.join(OUT, "wet_summary.csv")) as f:
        old = {f'{r["measure"]}|{r["class"]}': r["area_km2"] for r in csv.DictReader(f)}
    with open(os.path.join(D, "wet_summary_30m.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "class", "area_km2_30m", "area_km2_100m_old"])
        for i, k in enumerate(names):
            m, c = k.split("|")
            w.writerow([m, c, round(sums[f"c{i}"], 1), old.get(k, "")])
            print(m, c, round(sums[f"c{i}"], 1), old.get(k, ""))

    # 30 m wet share file, in 4 pieces (one request may not exceed 48 MB)
    pct = share.multiply(100).round().toByte().unmask(255).clip(region).unmask(255, False)
    b = region.bounds().coordinates().get(0).getInfo()
    x0, y0 = b[0]
    x1, y1 = b[2]
    parts = []
    for i, (xa, xb) in enumerate([(x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)]):
        for j, (ya, yb) in enumerate([(y0, (y0 + y1) / 2), ((y0 + y1) / 2, y1)]):
            p = os.path.join(D, f"part_{i}{j}.tif")
            if not os.path.exists(p):
                url = pct.getDownloadURL({"region": ee.Geometry.Rectangle([xa, ya, xb, yb]),
                                          "scale": 30, "crs": "EPSG:32643",
                                          "format": "GEO_TIFF"})
                urllib.request.urlretrieve(url, p)
                # Earth Engine marks 0 as "no data" in these files, but 0 here
                # means "never wet". Only 255 is no data.
                with rasterio.open(p, "r+") as f:
                    f.nodata = 255
            parts.append(p)
    srcs = [rasterio.open(p) for p in parts]
    mosaic, tr = merge(srcs, nodata=255)
    prof = srcs[0].profile
    prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tr, nodata=255,
                compress="deflate")
    with rasterio.open(os.path.join(D, "wet_share_30m.tif"), "w", **prof) as dst:
        dst.write(mosaic)
    for s in srcs:
        s.close()
    for p in parts:
        os.remove(p)

    arr = mosaic[0].astype(float)
    inside = arr != 255
    cls = np.digitize(np.where(inside, arr, -1), [0.5, 5, 10, 25])
    colors = ["#e8e8e8", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    cmap = ListedColormap(colors)
    fig, ax = plt.subplots(figsize=(9, 8.5))
    ax.imshow(np.ma.masked_where(~inside, cls), cmap=cmap,
              norm=BoundaryNorm(np.arange(-0.5, 5), cmap.N), interpolation="nearest")
    ax.set_axis_off()
    ax.set_title("How often each spot was under water, 2023-2025\n"
                 "(92 maps, one every 12 days, 30 m detail)", fontsize=12)
    labels = ["never wet", "wet in under 5% of steps", "5-10%", "10-25%",
              "over 25% (often wet)"]
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], labels,
              loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(D, "wet_share_30m.png"), dpi=200)
    print("saved", D)


if __name__ == "__main__":
    main()
