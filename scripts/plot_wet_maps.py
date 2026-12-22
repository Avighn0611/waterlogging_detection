"""Pictures and a simple table from the per-pixel wet maps (100 m pixels).

Output (results/ganganagar_perdate_2023_2025/):
  wet_share.png       share of 12-day steps a spot was under water, 2023-2025
  wet_spell_days.png  once wet, how many days a spot usually stays wet
  wet_summary.csv     how much land falls in each class (km2)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap

D = os.path.join(os.path.dirname(__file__), "..", "results", "ganganagar_perdate_2023_2025")
PX_KM2 = 0.01


def show(arr, bounds, colors, labels, title, name):
    inside = ~np.isnan(arr)
    cls = np.digitize(np.nan_to_num(arr, nan=-1), bounds)      # 0 = below first bound
    img = np.ma.masked_where(~inside, cls)
    cmap = ListedColormap(["#e8e8e8"] + colors)
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.imshow(img, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, len(colors) + 1), cmap.N),
              interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(title, fontsize=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#e8e8e8"] + colors]
    ax.legend(handles, labels, loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(D, name), dpi=150)
    plt.close(fig)


def main():
    ws = rasterio.open(os.path.join(D, "wet_share.tif")).read(1)
    sp = rasterio.open(os.path.join(D, "wet_spell_days.tif")).read(1)
    lg = rasterio.open(os.path.join(D, "longest_spell_days.tif")).read(1)
    # outside the district is NaN in wet_share; spell maps are NaN where never wet
    inside = ~np.isnan(ws)
    sp = np.where(inside, np.nan_to_num(sp, nan=0), np.nan)
    lg = np.where(inside, np.nan_to_num(lg, nan=0), np.nan)

    blues = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    reds = ["#fdd0a2", "#f16913", "#d94801", "#7f2704"]
    show(ws, [1e-6, 0.05, 0.10, 0.25], blues,
         ["never wet", "wet in under 5% of steps", "5-10%", "10-25%", "over 25% (often wet)"],
         "How often each spot was under water, 2023-2025\n(92 maps, one every 12 days)",
         "wet_share.png")
    show(sp, [1, 24, 36, 60], reds,
         ["never wet", "dries within ~12 days", "stays ~24-35 days", "stays ~36-59 days",
          "stays 60+ days"],
         "Once wet, how long each spot usually stays wet, 2023-2025",
         "wet_spell_days.png")

    rows = []
    v = ws[inside]
    total = v.size * PX_KM2
    for label, lo, hi in [("never wet", -1, 1e-6), ("wet in under 5% of steps", 1e-6, 0.05),
                          ("wet in 5-10% of steps", 0.05, 0.10),
                          ("wet in 10-25% of steps", 0.10, 0.25),
                          ("wet in over 25% of steps", 0.25, 2)]:
        rows.append(["how often wet", label, round(((v >= lo) & (v < hi)).sum() * PX_KM2, 1)])
    s, l = sp[inside], lg[inside]
    for label, lo, hi in [("dries within ~12 days", 1, 24), ("stays ~24-35 days", 24, 36),
                          ("stays ~36-59 days", 36, 60), ("stays 60+ days", 60, 1e9)]:
        rows.append(["usual stay once wet", label, round(((s >= lo) & (s < hi)).sum() * PX_KM2, 1)])
    for label, lo in [("wet 1 month or more in a row", 36), ("wet 2 months or more", 60),
                      ("wet 3 months or more", 90), ("wet 6 months or more", 180)]:
        rows.append(["longest stay", label, round((l >= lo).sum() * PX_KM2, 1)])
    with open(os.path.join(D, "wet_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "class", "area_km2"])
        w.writerows(rows)
        w.writerow(["district", "total area", round(total, 1)])
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
