# Phase 1: satellite surface-water detection

## Detection report and cross-validation extension

The October 17 report is available at
`output/docx/Sen1Floods11_Detection_Pipeline_and_Validation.docx`.
It documents the original running model, five-method comparison, measured maps,
and a new nested event-grouped cross-validation experiment. The intended next
site for temporal analysis is **Shri Ganganagar**, after independent local
detection validation. The earlier data-source document's Assam temporal plan
must be updated before that acquisition stage.

Run the additional validation from this project directory:

```bash
.venv/bin/python -m waterdetect.cross_validate
```

This uses the 378 non-India tiles in five outer event-grouped folds and two
inner event-grouped folds for threshold selection. Tree hyperparameters remain
fixed. Original saved models and India results are preserved. Outputs in
`results/cross_validation/` include the fold protocol, sampled counts, per-event
and per-fold confusion counts, pooled metrics and equal-event summaries.
The `nested_selected` result evaluates the forest variant selected only by
inner validation in each outer fold. Cross-validation does not establish
accuracy or persistence in Shri Ganganagar.

A working, reproducible Sen1Floods11 project. Inputs are the uploaded **hand-labelled subset only**. The model predicts surface water, including permanent water; it does not identify duration, root-zone saturation, crop damage or agricultural waterlogging.

The fixed research area is the **Brahmaputra floodplain corridor in central Assam, India**, selected geographically before modelling: **92.50–93.70 E, 26.50–26.95 N**. Actual coverage is the union of supplied complete tiles inside this rectangle, saved in `results/study_area.geojson`. The rectangle is not an administrative boundary and gaps between tiles are not mapped. All 68 India-event tiles are excluded from training and tuning, including tiles outside the core rectangle.

## Show the professor

1. Open `results/demo.html` in a browser. It works offline and displays computed results. All held-out tiles are available; it is a results viewer, not a live inference interface.
2. Read `METHODOLOGY.md` and `PRESENTATION_NOTES.md`.
3. Show the brief in `output/pdf/phase1_methodology_results.pdf`.
4. Demonstrate fresh label-free inference using the command below. It loads a trained model and calculates the prediction from satellite files; it does not read a reference mask.

On this Mac, double-click `Open_Demo.command` to open the viewer, or `Run_Live_Example.command` to calculate a fresh prediction and open its image. Keep the existing project folder and `.venv` together.

## The method in plain language

Each pixel has measurements of radar reflection and the light reflected in different colours and infrared bands. Water often has a distinct combination of these measurements. During training, the human water masks provide examples of the correct class. Eighty decision trees learn rules from those examples, and their combined scores decide whether a new pixel is water. The saved model can then predict from satellite images without receiving their answer masks.

We compare radar measurements alone, optical measurements alone, and both together. Separate flood events choose the score threshold. The India event is reserved for checking the final predictions, so neighbouring India pixels do not appear in the training set. F1 balances missed water and false water detections; IoU measures the overlap between predicted and reference water.

## Run on this computer

Open a terminal in this folder. The `.venv` environment is already installed.

```bash
.venv/bin/python -m waterdetect.predict \
  --model results/models/optical_rf.joblib \
  --s1 data/sen1floods11/handlabeled/S1Hand/India_1017769_S1Hand.tif \
  --s2 data/sen1floods11/handlabeled/S2Hand/India_1017769_S2Hand.tif \
  --output results/live_example/India_1017769
```

The optical model was selected using validation. The fusion model is also available as `fusion_rf.joblib`; inspect `results/model_selection.json`. Output is a georeferenced binary GeoTIFF, a water-score GeoTIFF, a viewable PNG and a small metadata JSON. A score is not a calibrated confidence estimate. A known benchmark-compatible S1/S2 pair is needed; arbitrary TIFFs or L2A imagery are not interchangeable with these inputs.

For radar-only inference, choose `results/models/sar_rf.joblib` and omit `--s2`.

## Reproduce the experiment

```bash
.venv/bin/python -m waterdetect.pipeline --stage all
.venv/bin/python -m waterdetect.report
.venv/bin/python -m pytest -q
```

The `all` stage re-audits, retrains, tunes on validation events, evaluates India, and overwrites generated results. Do not tune configuration repeatedly against India results: it is the held-out test event. A development change informed by its errors needs another independent event for a fresh final test.

For a fresh machine with Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m waterdetect.pipeline --stage all
python -m waterdetect.report
```

On Windows activate with `.venv\Scripts\activate`, and use `python` rather than `.venv/bin/python`. A GPU, an API key and Earth Engine access are unnecessary for this phase. Preserve the data layout below. Trained joblib artifacts require compatible scikit-learn dependencies and should only be loaded from trusted sources.

## Data layout

```text
data/sen1floods11/
  Sen1Floods11_Metadata.geojson
  handlabeled/
    S1Hand/*_S1Hand.tif
    S2Hand/*_S2Hand.tif
    LabelHand/*_LabelHand.tif
  splits/flood_handlabeled/...
```

Original source files are read without alteration. The supplied split files are preserved but **not used**: our question is transfer to a whole unseen India event. The custom split is train = remaining eight events, validation = Bolivia/Ghana, test = India. Report these as custom experimental results, not a reproduction of the paper's official split scores.

## Code and results

| File | Role |
|---|---|
| `configs/phase1.json` | Fixed study bounds, event partitions, sample budget and model settings |
| `waterdetect/core.py` | Input validation, features, metrics, geodesic area and GeoTIFF export |
| `waterdetect/pipeline.py` | Audit, training, validation-only selection, held-out evaluation and visual examples |
| `waterdetect/predict.py` | Independent inference without reference labels |
| `waterdetect/report.py` | Build figures, offline demo, methodology, PDF and presentation notes from actual results |
| `tests/test_core.py` | Scientific contract and inference tests |
| `results/manifest.json` | Exact membership, footprints, image dates and label checksums |
| `results/summary.json` | Aggregated results and spatial-block uncertainty estimates |
| `results/per_chip_metrics.json` | All held-out tile results, including failures |
| `results/metrics.csv` | Machine-readable comparison table |
| `results/models/` | Three trained Random Forest models |
| `results/predictions/` | Selected-model predictions for all India tiles |

## Research limits

- Dataset labels were interpreted using satellite imagery, including Sentinel-2 information. Optical evaluation is not independent field verification; report possible reference-source bias.
- Sentinel-2 here is Level-1C TOA reflectance. Source TIFFs have no optical QA band. The pipeline screens nodata and non-finite measurements but does not claim a validated cloud mask. Scoring excludes invalid reference labels. Valid optical results do not establish cloudy-scene performance.
- Sensor timestamps differ for some training/validation events; India is same-day. Even same-day acquisitions need not be simultaneous.
- All models are compared on a common valid-input/reference support. The SAR model can predict without optical data, but the principal comparison uses the same support for fairness.
- One held-out event does not establish global or future-season reliability. Millions of pixels are spatially dependent; block-bootstrap intervals remain conditional on this event.
- Land use, field boundaries and groundwater are absent. Area values represent surface water, not crop damage or total flood extent.

## Sources

- [Sen1Floods11 repository and input format](https://github.com/cloudtostreet/Sen1Floods11)
- [Hand-labelled subset documentation](https://raw.githubusercontent.com/cloudtostreet/Sen1Floods11/master/docs/README.md)
- [Original paper, Bonafilia et al., CVPR Workshops 2020](https://www.grss-ieee.org/wp-content/uploads/earthvision2020/july_stuff/webpage/papers/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.pdf)
- [Random Forest implementation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

The code is an original phase-1 implementation. It does not reproduce the paper's neural network. Retain the dataset authors' attribution and original terms when sharing data; the dataset is not bundled into a new license by this project.
