# What kind of water: Sri Ganganagar, 2023-2025

Made by `scripts/water_types_layers.py` (small Earth Engine downloads), then
`scripts/water_types.py` and `scripts/water_types_30m.py` (run on this computer).

## Types (100 m map, water_types.tif / .png)

| Type | Rule | km² |
|---|---|---|
| Waterlogging | wet 30+ days in a row, and none of the types below | 63.3 |
| Rice fields | wet at planting time (mid Jun to mid Aug) in 2 of 3 years, dry by October, very green in Aug-Oct | 37.4 |
| 2025 flood | first wet on or after 30 Aug 2025, never before | 16.4 |
| Ponds, canals, river bed | JRC water in over 50% of 1984-2021, or ESA open water, or wet in over 60% of steps, or on an OpenStreetMap canal or river line | 21.8 |
| Short wet | everything else (rain puddles) | 221.3 |

At 30 m (`30m/waterlogging_30m.tif`, same grid as wet_share_30m.tif):
97.2 km² wet 30+ days in a row, of which **70.4 km² is waterlogging**
(was 84.2 km² before canal and river bed water was taken out, 27 Dec 2026).

The 30-day rule is a suggestion, not settled. Change it with
`RISK_MIN_DAYS=60 python scripts/water_types.py` (then re-run water_types_30m.py).

## What is not certain
- Rice and waterlogging can look the same in July: both are fields with water.
  We split them by whether the field turned very green afterwards and whether
  the same thing happened in 2 of 3 years. About 2.5 km² fits both.
- The oval patches east of Suratgarh are counted as waterlogging, but they may be
  low spots where Ghaggar flood water is held on purpose. The satellite alone
  cannot tell. About 20 km² of the waterlogging land was also often wet in 1984-2021.
- Canal and river bed water (scripts/water_channels.py): anything within 60 m of an
  OpenStreetMap canal line, or of a Ghaggar / river line, is counted as channel,
  not waterlogging. That took out about 14 km² at 30 m (about 3 km² on canals,
  mostly the Indira Gandhi Canal, and about 10 km² in the Ghaggar bed).
  Land cover could not be used to keep fields inside the river bed: ESA calls
  87% of that ground farmland, because the bed is farmed in dry years. So the
  60 m band is a fixed choice. Wet fields further than 60 m from the line are kept.
  Small ditches and drains are not removed: they are too thin to be seen, and
  wet fields beside them are real waterlogging.

## 2025 Ghaggar flood (flood_2025_by_step.csv)
Water jumped from about 32 to 70 km² in the step starting 30 Aug 2025, which fits
the news of the Ghaggar rising and breaking banks upstream in Sirsa (Haryana)
in early September. Only about 8 km² of that was land never wet before, and only
3 km² of it stayed 30+ days. Most of the late 2025 water (Oct to Dec) sat on the
usual waterlogging land along the Ghaggar, which simply stayed wet longer that year.

## Crops (crop_compare.csv)
Long-wet farmland vs farmland in the same 2 km square that dried within 12 days.
- Winter crop (wheat, mustard, Jan-Mar) after a long-wet monsoon is a little
  less green: NDVI about 0.04-0.05 lower in 2024 and 2026, lower in 61-69% of squares.
  2025 had too little long-wet land to say (20 squares, no clear difference).
  Taking out canal and river bed water barely changed this.
- The summer numbers (NDVI 0.2 vs 0.5) mostly show the water itself, not crop
  damage, because a field under water looks not green. Do not use them as crop loss.
