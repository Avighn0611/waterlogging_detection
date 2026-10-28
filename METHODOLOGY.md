# Phase 1 methodology and measured results

Prepared 12 October 2026. **Completed experiment using the uploaded hand-labelled Sen1Floods11 subset.**

## 1. Objective and research question

Detect surface water in georeferenced satellite images and assess transfer to an unseen flood event. Compare simple water thresholds with radar-only, optical-only and sensor-fusion Random Forest classifiers. The hypothesis is that sensor fusion may improve detection; the experiment must retain contrary results.

The prediction target is binary **water / non-water**. Reference-invalid pixels are excluded from evaluation. Water includes permanent water and inundation; no duration, crop condition or root-zone saturation is inferred. This is the detection component for a later temporal-waterlogging study.

## 2. Locked research geography

**Brahmaputra floodplain corridor, central Assam, India**, defined by the rectangle **92.50–93.70 E, 26.50–26.95 N**. The supplied raster footprints, rather than a district name, define the actual analysed coverage. There are **15 complete image tiles** within the rectangle, with a combined footprint of **349.82 km²**. Gaps between tiles remain unmapped. Both sensors' dataset acquisition date is **12 August 2016**; same-day does not mean simultaneous.

Reasons for selecting this area before training: substantial paired labelled coverage; same-day sensors; a river/floodplain setting with diverse surfaces; a geographically fixed Indian case study and useful future temporal-extension potential. No tile was selected on model accuracy. The rectangle is an analytical boundary, not an administrative or agricultural mask.

The **entire India event (68 tiles)** is held out. This provides a wider regional test beyond the core rectangle. `results/study_area.geojson` contains the selection rectangle and the union of actual study tiles; `test_tile_footprints.geojson` locates every test chip.

## 3. Dataset and audit

The local audit found **446 matched S1/S2/reference triplets** across 11 event labels. Each pair was checked for geometry, band count and label alignment. Chip footprints within events were checked for overlap. Membership and label checksums are recorded in `results/manifest.json`.

Sentinel-1 has two channels, VV/VH, already in decibels. Sentinel-2 has 13 L1C top-of-atmosphere bands scaled by 10,000. Reference codes are -1 invalid, 0 non-water, 1 water. Preserve the supplied processing: do not calibrate or apply the dB logarithm again. This implementation uses the benchmark's provided grid; it does not claim every optical band has native 10 m detail.

Original hand labels are analyst-corrected satellite interpretations, with Sentinel-2 contributing to the reference creation. They are not independent field surveys. This matters when interpreting the strength of optical results. Sources: [dataset](https://github.com/cloudtostreet/Sen1Floods11), [original paper](https://www.grss-ieee.org/wp-content/uploads/earthvision2020/july_stuff/webpage/papers/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.pdf).

## 4. Experimental separation

| Partition | Tiles | Events | Permitted use |
|---|---:|---|---|
| Training | 310 | Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka, USA | Fit model parameters |
| Validation | 68 | Bolivia, Ghana | Choose thresholds and principal model |
| Test | 68 | India | Final accuracy and case-study maps |

These custom, event-disjoint partitions replace the supplied split for this experiment. No coordinates, chip identifiers, event identifiers or dates enter the classifier. Do not compare these numbers directly to published results on a different split. The initial audit checks all label files for validity and counts; test labels do not influence fitting, thresholds or model selection. Test accuracy is computed only after those choices are fixed.

## 5. Preprocessing and feature extraction

Read inputs using rasterio, verify matching shape/CRS/transforms, and remove source nodata or non-finite observations. For a fair model comparison, score all methods on the same set of valid radar, optical and reference pixels. This excludes unknown reference areas; it does not guarantee cloud-free operational predictions. The benchmark optical TIFFs do not contain a QA mask, and no validated cloud/shadow mask is claimed.

Construct 13 features per pixel:

- Radar: VV dB, VH dB and VV minus VH in dB.
- Optical reflectance: Blue B2, Green B3, Red B4, NIR B8, SWIR1 B11 and SWIR2 B12, each divided by 10,000.
- NDWI = (B3 - B8)/(B3 + B8).
- MNDWI = (B3 - B11)/(B3 + B11).
- NDVI = (B8 - B4)/(B8 + B4).
- NDMI = (B8 - B11)/(B8 + B11).

Here B11/B12 are raster bands 12/13 because the 13-band stack includes B8A. Band positions are tested explicitly. Safe division handles zero denominators. NDMI and LSWI are not duplicated. Tree models do not need standard scaling; no global normalisation uses test data. No spatial smoothing is added, so fine water features are not removed by an unvalidated cleanup rule.

## 6. Model fitting and validation-only choices

Sample up to 800 valid pixels per class per training tile with seed 42. This gave **455,085 training pixels**. Retain inverse sampling-probability weights so sampling rare water does not silently turn the natural class distribution into 50/50. Train three Random Forests using 3 radar features, 10 optical features, or all 13 features.

Fixed settings: 80 trees, maximum depth 16, minimum leaf size 12, square-root feature selection, bootstrap fraction 0.7, seed 42, four workers. These settings were chosen for a CPU-based phase-1 implementation, not optimised against India. Random Forest is used because it handles nonlinear feature combinations with a modest compute budget and supports a reproducible baseline.

Validation uses up to 1,200 pixels per class per tile, yielding **118,315 pixels**, with the same inverse-probability weighting. Select a water-score threshold from 0.10–0.90 in 0.05 steps by maximum weighted validation F1. The optical baseline scans MNDWI thresholds -0.5–0.5; the radar baseline scans VH thresholds -35 to -5 dB. Both are selected on validation events only; this is not per-test-image threshold fitting.

**Selected principal model: Optical RF, threshold 0.25.** It has the highest weighted validation F1 among the three Random Forests. All three trained models and both baselines remain in the comparison. Random Forest scores are not calibrated probabilities.

## 7. Inference and exported outputs

A trained model receives compatible satellite files, extracts the same features and assigns water scores in memory-bounded chunks. Threshold scores to obtain a binary raster. **Reference masks are not required for prediction.** Export a georeferenced water raster (0/1; 255=input nodata) and score raster (-9999=input nodata). Predictions may extend beyond reference-labelled pixels, but accuracy is computed only where reference evidence exists.

`waterdetect.predict` is the stand-alone inference entry point. The saved radar-only branch can run without optical imagery. Optical/fusion inputs must match the training band layout and L1C scaling; transfer to L2A or arbitrary satellite products requires separate preprocessing and validation.

## 8. Accuracy results

Scores below are pixel-pooled water-class metrics on full held-out rasters, not sampled test pixels. Core scoring covers **3,048,077 pixels**, out of **3,059,142 reference-valid pixels**. The broader India evaluation scores **14,916,921 pixels**. Unknown labels are not converted to non-water.

| Method | Core precision | Core recall | Core F1 | Core IoU | All-India F1 |
|---|---:|---:|---:|---:|---:|
| VH threshold | 81.30% | 82.46% | 81.87% | 69.31% | 66.02% |
| MNDWI threshold | 84.72% | 91.71% | 88.07% | 78.69% | 76.67% |
| Radar RF | 83.41% | 82.36% | 82.88% | 70.77% | 67.31% |
| Optical RF | 91.89% | 96.70% | 94.23% | 89.09% | 92.11% |
| Radar + optical RF | 94.15% | 95.77% | 94.95% | 90.39% | 92.79% |

For the selected model, core F1 is **94.23%**, IoU **89.09%**, precision **91.89%** and recall **96.70%**. Across all held-out India tiles, F1 is **92.11%**. The full table, confusion counts and every tile's result are in `results/metrics.csv`, `summary.json` and `per_chip_metrics.json`.

F1 = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN); precision = TP/(TP+FP); recall = TP/(TP+FN). False-positive rate = FP/(FP+TN), which differs from the fraction of alerts that are false. Overall accuracy is supplementary because non-water dominates.

Confidence intervals use 1,000 bootstrap resamples of 0.25-degree spatial blocks. The core selected-model F1 interval is **85.01%–96.46%**, across 9 blocks. These approximate intervals are conditional on one event and may still understate spatial dependence. They do not establish global reliability or independent evidence from millions of pixels.

## 9. Water area and map interpretation

Core evaluated support is **271.18 km²**. Within that same support, predicted water is **83.42 km²** and reference water is **79.26 km²**. These are water-covered areas, not newly flooded areas or crop loss.

Areas are calculated from WGS84 geodesic pixel footprints. The rasters are in degrees, so multiplying each pixel by 100 m² would be inappropriate at this latitude. An overlap audit prevents double counting. The dataset is sampled, with gaps; never extrapolate tile water area to the entire selection rectangle.

## 10. What this establishes, and phase 2

Phase 1 establishes a running surface-water model with an event-held-out test and a fixed geographic application. It does not establish crop-specific accuracy, underground saturation, persistence, flood onset, year-to-year transfer, or all-weather fusion performance. Optical reference-source bias, mixed pixels, uncertain labels and missing cloud QA remain material limitations.

In phase 2 retain the study geometry, obtain repeated same-orbit S1 and quality-controlled S2 observations, distinguish permanent water and intentional irrigation, add cropland/parcel context, and define repeated-observation persistence with independent reference dates. For this 2016 case, do not assume modern L2A products are interchangeable with supplied L1C inputs. New seasons can be added with a deliberately validated processing choice. That extension needs its own validation set and cannot be claimed from these single-event results.
