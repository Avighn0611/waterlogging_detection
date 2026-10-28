# Proposed Phase 1: Detecting Water in Satellite Images

## What are we going to do?

We will build a model that marks each satellite-image pixel as **water or non-water**, producing a water map. This phase will detect surface water, including rivers and floodwater. Studying how long water remains will come later.

## Which dataset will we use?

We will use the **hand-labelled part of [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)**: 446 image tiles from 11 flood events around the world. Each tile is 512 × 512 pixels and has three matching files covering the same location:

| Folder | What it contains | What we will use it for |
|---|---|---|
| `S1Hand` | Sentinel-1 radar image, with two measurement bands: VV and VH | Input to the model |
| `S2Hand` | Sentinel-2 optical image, with 13 bands covering visible and infrared light | Input to the model |
| `LabelHand` | A human-interpreted water map: `1` = water, `0` = non-water, `-1` = unknown | Teach the model and check its predictions |

The three matching filenames share a tile ID, such as `India_1017769`. The GeoTIFF files include geographic locations. We will ignore unknown label pixels. Metadata provides event dates and locations.

## Why are we choosing Assam instead of Sri Ganganagar?

We will choose a **Brahmaputra floodplain corridor in central Assam** because the dataset already provides matching images and labels there. Sri Ganganagar would require additional imagery and reliable reference labels.

Our boundary will be **92.50–93.70° E, 26.50–26.95° N**, containing 15 complete tiles from **12 August 2016**. We will study those tiles; gaps between them remain uncovered.

## How will we split the data?

We will use our own event-based split instead of the supplied split files:

| Set | Tiles | Purpose |
|---|---:|---|
| Training | 310 from the remaining eight events | Teach the model what water looks like |
| Validation | 68 from Bolivia and Ghana | Choose the model and its water/non-water decision threshold |
| Testing | All 68 India-event tiles | Check performance on an event the model has not trained on |

The 15 Assam tiles will be part of the test set. Keeping events separate will test whether the model works on an unseen event.

## What will we literally do?

1. Match the three files for each tile and check that their pixels line up.
2. Extract radar and optical measurements and calculate water indices, such as NDWI and MNDWI, which help distinguish water from land.
3. Train a **Random Forest**, a collection of decision trees, using images and their water labels. Compare radar-only, optical-only and combined inputs with a simple water-index rule.
4. Use validation data to choose the model and decision threshold.
5. Predict water from test images **without supplying their labels**. Then compare predictions with the labels using F1 and IoU, which measure detection quality and overlap.

We will deliver **code, a trained model, water maps and an accuracy comparison**. Detecting persistent agricultural waterlogging will require repeated observations and crop information in phase 2.
