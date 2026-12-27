"""Read the well depths (CGWB, before the 2022 monsoon) out of the government PDF.

Source: https://cgwb.gov.in/sites/default/files/inline-files/pre-monsoon_2022_data_for_website.pdf
Output: results/risk_map/wells_pre_monsoon_2022.csv (district plus about 35 km around it)
"""
import csv
import os
import re

import pypdf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF = os.path.join(ROOT, "data", "risk_layers", "cgwb_pre_monsoon_2022.pdf")
OUT = os.path.join(ROOT, "results", "risk_map", "wells_pre_monsoon_2022.csv")
ROW = re.compile(r"^(.*?)\s*(\d\d\.\d{4,})\s+(\d\d\.\d{4,})\s+(Dug Well|Tube Well|Bore Well)\s+(-?[\d.]+)\s*$")

rows, seen = [], set()
for page in pypdf.PdfReader(PDF).pages:
    text = page.extract_text()
    if not re.search(r"Rajasthan|Punjab|Haryana", text):
        continue
    for line in text.splitlines():
        m = ROW.match(line.strip())
        if not m:
            continue
        lat, lon, depth = float(m[2]), float(m[3]), float(m[5])
        if 28.35 < lat < 30.55 and 72.3 < lon < 74.7 and (lat, lon, depth) not in seen:
            seen.add((lat, lon, depth))
            rows.append([m[1], lat, lon, m[4], depth])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["place", "lat", "lon", "well_type", "depth_to_water_m"])
    w.writerows(rows)
print(len(rows), "wells;", sum("Ganganagar" in r[0] for r in rows), "in the district")
