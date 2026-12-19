"""Chart: water area per month, old rule vs new rule (two panels, each with its own scale).

Run:  .venv-ee/bin/python scripts/chart_water_before_after.py --year 2025
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--year", type=int, default=2025)
year = ap.parse_args().year

root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
out_dir = os.path.join(root, "results", f"ganganagar_{year}_v2")
with open(os.path.join(out_dir, f"water_area_{year}.csv")) as f:
    rows = list(csv.DictReader(f))

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
old = [float(r["old_water_km2"] or 0) for r in rows]
new = [float(r["final_water_km2"]) for r in rows]

ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), dpi=200, sharex=True)
for ax, vals, color, title in [
    (axes[0], old, "#f47230", "Before: old rule (dry sand counted as water)"),
    (axes[1], new, "#257de0", "After: new rule"),
]:
    bars = ax.bar(months, vals, width=0.6, color=color)
    ax.set_title(title, loc="left", fontsize=11, color=ink)
    ax.set_ylabel("Water area (km²)", color=ink2, fontsize=9)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=ink2, labelsize=9, length=0)
    ax.set_ylim(0, max(vals) * 1.18 or 1)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom",
                fontsize=8, color=ink2)
fig.suptitle(f"Sri Ganganagar, water area per month, {year}", x=0.01, ha="left",
             fontsize=13, color=ink)
fig.text(0.01, 0.005, "Note: the two panels use different scales.", fontsize=8, color=ink2)
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
path = os.path.join(out_dir, f"water_area_{year}.png")
fig.savefig(path, facecolor="white")
print("Saved", path)
