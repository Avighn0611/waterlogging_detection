"""How long water stays after rain, from the 12-day water table and daily rain.

Plain words:
  - A "rain event" is a 12-day step with at least RAIN_EVENT_MM of rain
    (district average). Rainy steps right next to each other count as one event.
  - "Before" = water area in the step just before the event.
  - "Peak" = most water during the event or in the step after it.
  - "Days to half dry" = days from the peak until the extra water (peak minus
    before) has gone down by half.
  - "Days to normal" = days from the peak until the water is back to within 20%
    of the extra water above "before".
  Steps are 12 days apart, so these numbers move in 12-day jumps.

Output (results/ganganagar_perdate_2023_2025/):
  drying_after_rain.csv : one row per rain event
  rain_and_water.png    : chart, rain bars and water area over time
"""
import csv
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIN_EVENT_MM = 25
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "ganganagar_perdate_2023_2025")


def main():
    with open(os.path.join(OUT, "water_per_date.csv")) as f:
        rows = list(csv.DictReader(f))
    d = [date.fromisoformat(r["step_start"]) for r in rows]
    rain = [float(r["rain_in_step_mm"]) for r in rows]
    water = [float(r["water_km2"]) for r in rows]

    events, i = [], 0
    while i < len(rows):
        if rain[i] >= RAIN_EVENT_MM:
            j = i
            while j + 1 < len(rows) and rain[j + 1] >= RAIN_EVENT_MM:
                j += 1
            events.append((i, j))
            i = j + 1
        else:
            i += 1

    out = []
    for i, j in events:
        before = water[i - 1] if i > 0 else water[i]
        look = range(i, min(j + 2, len(rows)))
        p = max(look, key=lambda k: water[k])
        extra = water[p] - before

        def days_until(level):
            for k in range(p + 1, len(rows)):
                if water[k] <= level:
                    return (d[k] - d[p]).days
            return ""          # not dry yet by end of 2025
        out.append({
            "rain_from": rows[i]["step_start"], "rain_to": rows[j]["step_end"],
            "rain_mm": round(sum(rain[i:j + 1])),
            "water_before_km2": before, "peak_water_km2": water[p],
            "peak_on": rows[p]["step_start"],
            "extra_water_km2": round(extra, 1),
            "days_to_half_dry": days_until(before + extra / 2) if extra > 1 else "",
            "days_to_normal": days_until(before + extra * 0.2) if extra > 1 else "",
        })
    with open(os.path.join(OUT, "drying_after_rain.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax2 = ax.twinx()
    ax2.bar(d, rain, width=10, color="#9ecae1", label="rain in 12 days (mm)")
    ax.plot(d, water, color="#1f5fbf", lw=2, marker="o", ms=3, label="water area (km²)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_ylabel("water area (km²)")
    ax2.set_ylabel("rain in 12 days (mm)")
    ax.set_title("Sri Ganganagar: rain and water area, every 12 days, 2023–2025")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)
    for s in ("top",):
        ax.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "rain_and_water.png"), dpi=150)


if __name__ == "__main__":
    main()
