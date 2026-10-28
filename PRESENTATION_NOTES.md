# Tomorrow's demonstration: five-minute speaking notes

## 0:00–0:45 — What we built
"We completed phase 1: surface-water detection from satellite images. The model produces a georeferenced water mask without seeing the answer labels. Temporal waterlogging is our next phase, not a result we claim today."

## 0:45–1:30 — Why this area and data
"Our study is a fixed Brahmaputra floodplain corridor in central Assam, bounded by 92.50–93.70 E and 26.50–26.95 N. There are 15 fully contained labelled tiles from 12 August 2016. We use only the supplied tile footprints, not the whole rectangle. The two sensors were acquired on the same date."

Show `results/demo.html`, then the coverage figure.

## 1:30–2:30 — How the model works
"We turn each pixel into radar measurements, optical reflectances and water/vegetation indices. Random Forest learns how those measurements distinguish water and non-water. We compared radar, optical and fusion models with two threshold baselines."

"We trained on 310 tiles from eight events, tuned on 68 tiles from Bolivia and Ghana, and tested on all 68 India tiles. No India image trained the classifier or selected its threshold."

## 2:30–3:30 — Actual results
"The validation-selected model is Optical RF. In our fixed study coverage it achieved water F1 94.23%, IoU 89.09%, precision 91.89% and recall 96.70%. The broader India test F1 is 92.11%. These measure agreement with benchmark labels, not field-survey accuracy."

Show the median core tile, then the weakest core tile. Explain blue water, orange false detections and magenta missed water. Every tile is available; do not show only the best example.

## 3:30–4:15 — Show it runs
Run the label-free inference command from README, or double-click `Run_Live_Example.command` on this Mac. The output folder contains water and score GeoTIFFs, a viewable PNG and a metadata file. The offline viewer shows already computed predictions; this command performs fresh inference.

## 4:15–5:00 — Limits and next phase
"Our output includes rivers and permanent water. It does not say how long water persisted or whether crops were damaged. Labels were derived from satellite interpretation, with optical information contributing, which may favour optical methods. We now have a tested detection module to extend with time series, crop masks and independent event evidence."

## Likely questions

- **Why not use a CNN immediately?** A Random Forest gives a fast, reproducible baseline and tests whether the features work. A larger model needs a controlled comparison; complexity alone is not evidence.
- **Why did optical win validation?** We report what the experiment found. Clear optical scenes have useful water signatures, and the reference construction used optical information. Radar remains valuable when optical input is unavailable; this benchmark does not settle all-weather performance.
- **Is this state of the art?** No such claim is made. This is a working first-phase experimental system with a documented independent event test.
- **Are these independent pixels?** No. Spatial dependence is addressed partially by event separation and spatial-block uncertainty estimates; only one test event has been studied.
- **Why does the map have gaps?** The dataset supplies sampled tiles, not a complete regional mosaic.
- **Can it detect only agricultural waterlogging?** That requires crop masks, temporal persistence and additional reference evidence. The current class is surface water.

## Before leaving

Open the HTML and PDF once, keep the project folder and environment together, and run the README prediction command. No internet is needed to present the saved results. Do not retrain during the presentation.
