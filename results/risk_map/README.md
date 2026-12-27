# First waterlogging risk map, Sri Ganganagar

A first version. The labels have not been checked against hand-marked spots yet.

**Files**
- `risk_map.png`: the picture. `risk_class_30m.tif`: 1 very low, 2 low, 3 medium, 4 high, 5 very high, 255 outside.
- `risk_classes_tested.csv`: how much waterlogged land fell in each class, on squares the model never saw.
- `cause_importance.csv`: which causes mattered. `test_scores.json`, `river_check.json`: test scores.
- `wells_pre_monsoon_2022.csv`: groundwater depth at 137 wells (33 in the district).

**Method.** A Random Forest learns from causes only, with no water index and no radar. The answer
sheet is `results/water_types/30m/waterlogging_30m.tif` (wet 30+ days in a row; ponds, rice and
the 2025 flood removed). Ground within 60 m of a canal or river line is skipped, because that is
the channel itself. This leaves 71.1 km2. Testing uses 10 km squares, five rounds.

**Results**
- The 5% of land with the highest risk holds 82% of the waterlogged land (AUC 0.96, rounds 0.84-0.99).
- Of the land in that class, about 10% was waterlogged. The class means "most likely", not "is waterlogged".
- 89% of the waterlogged land is within 5 km of the Ghaggar. Distance to the river alone gives AUC 0.94.
- Over 5 km from the river the map is weaker: AUC 0.85, and the top 5% holds 43%.

**Limits**
- Risk classes are ranks (top 5%, next 10%, 15%, 30%, 40%), not chances.
- Satellites see water on the surface. Wet soil from canal seepage below the surface is missed.
- Rain (about 5 km cells), soil (250 m) and wells are coarse, so a weak score does not prove they do not matter.
- Built-up land and bare sand were ruled out when the water maps were made, so the map says little about them.
- Drains are left out: OpenStreetMap has almost none mapped here.

**Data.** Copernicus 30 m height, MERIT Hydro, CHIRPS rain 2023-2025, SoilGrids, OpenStreetMap
(© OpenStreetMap contributors, ODbL), CGWB well depths before the 2022 monsoon.

**Run again:** `scripts/risk_layers_ee.py`, `scripts/risk_wells.py`, `scripts/risk_map.py`, `scripts/risk_check_river.py`.
