"""Build a portable results viewer and professor brief from the measured outputs."""
import html
import json
from pathlib import Path
from textwrap import dedent

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import rasterio
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

LABELS={"sar_rf":"Radar RF","optical_rf":"Optical RF","fusion_rf":"Radar + optical RF",
        "mndwi_threshold":"MNDWI threshold","vh_threshold":"VH threshold"}
ORDER=["vh_threshold","mndwi_threshold","sar_rf","optical_rf","fusion_rf"]
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"


def read(name):
    return json.loads((OUT/name).read_text())


def percent(value):
    return "n/a" if value is None else f"{value*100:.2f}%"


def figures(summary, rows, manifest, config):
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
    fig, axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    for ax,(scope,title) in zip(axes,[("core","Fixed Assam study coverage"),("all_india","All held-out India tiles")]):
        m=summary["scopes"][scope]["models"]
        x=np.arange(len(ORDER))
        a=ax.barh(x-.18,[m[n]["f1"] for n in ORDER],.34,color="#1879a2",label="Water F1")
        ax.barh(x+.18,[m[n]["iou"] for n in ORDER],.34,color="#4cc9ac",label="Water IoU")
        ax.set_yticks(x,[LABELS[n] for n in ORDER]);ax.set_xlim(0,1.07)
        ax.set_title(title,fontweight="bold");ax.set_xlabel("Score (0-1)")
        for bar,n in zip(a,ORDER):
            ax.text(bar.get_width()+.015,bar.get_y()+bar.get_height()/2,f'{m[n]["f1"]:.3f}',va="center",fontsize=9)
        ax.legend(loc="lower right",fontsize=9);ax.grid(axis="x",alpha=.12)
    fig.savefig(OUT/"figures/comparison.png",dpi=160,facecolor="white");plt.close(fig)

    test=[r for r in manifest if r["split"]=="test"]
    fig,ax=plt.subplots(figsize=(10,6.0),layout="constrained")
    fig.get_layout_engine().set(rect=(0,.05,1,.95))
    for r in test:
        with rasterio.open(ROOT/r["label"]) as d:
            y=d.read(1,out_shape=(128,128));b=d.bounds
        pic=np.ones((*y.shape,4))
        pic[y==0]=[.87,.91,.86,1];pic[y==1]=[.08,.48,.72,1];pic[y==-1]=[.78,.80,.83,1]
        ax.imshow(pic,extent=[b.left,b.right,b.bottom,b.top],origin="upper",interpolation="nearest")
        ax.add_patch(Rectangle((b.left,b.bottom),b.right-b.left,b.top-b.bottom,fill=False,
                              edgecolor="#16374c" if r["core_study"] else "#8da1ab",lw=.8))
    w,s,e,n=config["study_bbox_wgs84"]
    ax.add_patch(Rectangle((w,s),e-w,n-s,fill=False,edgecolor="#d95639",lw=2))
    ax.text(w+.015,n+.025,"Fixed study rectangle",color="#bb4028",fontsize=10)
    ax.set_xlim(92.3,94.05);ax.set_ylim(25.64,27.39)
    ax.set_aspect(1/np.cos(np.deg2rad(26.6)))
    ax.set_xlabel("Longitude (degrees east)");ax.set_ylabel("Latitude (degrees north)")
    ax.set_title("Actual Sen1Floods11 coverage in northeastern India",fontweight="bold")
    ax.grid(alpha=.14)
    fig.text(.5,.005,"Reference water shown in blue; grey = unknown reference; white gaps = no supplied tile. No basemap or district boundary implied.",ha="center",fontsize=8)
    fig.savefig(OUT/"figures/study_map.png",dpi=155,facecolor="white");plt.close(fig)


def markdown(summary,audit,sampling,config,selections):
    selected=summary["selected_model"];core=summary["scopes"]["core"];regional=summary["scopes"]["all_india"]
    m=core["models"][selected];mr=regional["models"][selected]
    lines=["| Method | Core precision | Core recall | Core F1 | Core IoU | All-India F1 |",
           "|---|---:|---:|---:|---:|---:|"]
    for n in ORDER:
        a=core["models"][n];b=regional["models"][n]
        lines.append(f"| {LABELS[n]} | {percent(a['precision'])} | {percent(a['recall'])} | {percent(a['f1'])} | {percent(a['iou'])} | {percent(b['f1'])} |")
    table="\n".join(lines)
    text=dedent(f"""\
    # Phase 1 methodology and measured results

    Prepared 12 October 2026. **Completed experiment using the uploaded hand-labelled Sen1Floods11 subset.**

    ## 1. Objective and research question

    Detect surface water in georeferenced satellite images and assess transfer to an unseen flood event. Compare simple water thresholds with radar-only, optical-only and sensor-fusion Random Forest classifiers. The hypothesis is that sensor fusion may improve detection; the experiment must retain contrary results.

    The prediction target is binary **water / non-water**. Reference-invalid pixels are excluded from evaluation. Water includes permanent water and inundation; no duration, crop condition or root-zone saturation is inferred. This is the detection component for a later temporal-waterlogging study.

    ## 2. Locked research geography

    **{config['study_name']}**, defined by the rectangle **92.50–93.70 E, 26.50–26.95 N**. The supplied raster footprints, rather than a district name, define the actual analysed coverage. There are **{audit['core_tiles']} complete image tiles** within the rectangle, with a combined footprint of **{core['area_km2']['footprint']:.2f} km²**. Gaps between tiles remain unmapped. Both sensors' dataset acquisition date is **12 August 2016**; same-day does not mean simultaneous.

    Reasons for selecting this area before training: substantial paired labelled coverage; same-day sensors; a river/floodplain setting with diverse surfaces; a geographically fixed Indian case study and useful future temporal-extension potential. No tile was selected on model accuracy. The rectangle is an analytical boundary, not an administrative or agricultural mask.

    The **entire India event ({regional['tiles']} tiles)** is held out. This provides a wider regional test beyond the core rectangle. `results/study_area.geojson` contains the selection rectangle and the union of actual study tiles; `test_tile_footprints.geojson` locates every test chip.

    ## 3. Dataset and audit

    The local audit found **{audit['triplets']} matched S1/S2/reference triplets** across 11 event labels. Each pair was checked for geometry, band count and label alignment. Chip footprints within events were checked for overlap. Membership and label checksums are recorded in `results/manifest.json`.

    Sentinel-1 has two channels, VV/VH, already in decibels. Sentinel-2 has 13 L1C top-of-atmosphere bands scaled by 10,000. Reference codes are -1 invalid, 0 non-water, 1 water. Preserve the supplied processing: do not calibrate or apply the dB logarithm again. This implementation uses the benchmark's provided grid; it does not claim every optical band has native 10 m detail.

    Original hand labels are analyst-corrected satellite interpretations, with Sentinel-2 contributing to the reference creation. They are not independent field surveys. This matters when interpreting the strength of optical results. Sources: [dataset](https://github.com/cloudtostreet/Sen1Floods11), [original paper](https://www.grss-ieee.org/wp-content/uploads/earthvision2020/july_stuff/webpage/papers/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.pdf).

    ## 4. Experimental separation

    | Partition | Tiles | Events | Permitted use |
    |---|---:|---|---|
    | Training | {audit['splits']['train']} | Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka, USA | Fit model parameters |
    | Validation | {audit['splits']['validation']} | Bolivia, Ghana | Choose thresholds and principal model |
    | Test | {audit['splits']['test']} | India | Final accuracy and case-study maps |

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

    Sample up to 800 valid pixels per class per training tile with seed 42. This gave **{sampling['training_rows']:,} training pixels**. Retain inverse sampling-probability weights so sampling rare water does not silently turn the natural class distribution into 50/50. Train three Random Forests using 3 radar features, 10 optical features, or all 13 features.

    Fixed settings: 80 trees, maximum depth 16, minimum leaf size 12, square-root feature selection, bootstrap fraction 0.7, seed 42, four workers. These settings were chosen for a CPU-based phase-1 implementation, not optimised against India. Random Forest is used because it handles nonlinear feature combinations with a modest compute budget and supports a reproducible baseline.

    Validation uses up to 1,200 pixels per class per tile, yielding **{sampling['validation_rows']:,} pixels**, with the same inverse-probability weighting. Select a water-score threshold from 0.10–0.90 in 0.05 steps by maximum weighted validation F1. The optical baseline scans MNDWI thresholds -0.5–0.5; the radar baseline scans VH thresholds -35 to -5 dB. Both are selected on validation events only; this is not per-test-image threshold fitting.

    **Selected principal model: {LABELS[selected]}, threshold {selections[selected]['threshold']:.2f}.** It has the highest weighted validation F1 among the three Random Forests. All three trained models and both baselines remain in the comparison. Random Forest scores are not calibrated probabilities.

    ## 7. Inference and exported outputs

    A trained model receives compatible satellite files, extracts the same features and assigns water scores in memory-bounded chunks. Threshold scores to obtain a binary raster. **Reference masks are not required for prediction.** Export a georeferenced water raster (0/1; 255=input nodata) and score raster (-9999=input nodata). Predictions may extend beyond reference-labelled pixels, but accuracy is computed only where reference evidence exists.

    `waterdetect.predict` is the stand-alone inference entry point. The saved radar-only branch can run without optical imagery. Optical/fusion inputs must match the training band layout and L1C scaling; transfer to L2A or arbitrary satellite products requires separate preprocessing and validation.

    ## 8. Accuracy results

    Scores below are pixel-pooled water-class metrics on full held-out rasters, not sampled test pixels. Core scoring covers **{core['scored_pixels']:,} pixels**, out of **{core['reference_valid_pixels']:,} reference-valid pixels**. The broader India evaluation scores **{regional['scored_pixels']:,} pixels**. Unknown labels are not converted to non-water.

    {table}

    For the selected model, core F1 is **{percent(m['f1'])}**, IoU **{percent(m['iou'])}**, precision **{percent(m['precision'])}** and recall **{percent(m['recall'])}**. Across all held-out India tiles, F1 is **{percent(mr['f1'])}**. The full table, confusion counts and every tile's result are in `results/metrics.csv`, `summary.json` and `per_chip_metrics.json`.

    F1 = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN); precision = TP/(TP+FP); recall = TP/(TP+FN). False-positive rate = FP/(FP+TN), which differs from the fraction of alerts that are false. Overall accuracy is supplementary because non-water dominates.

    Confidence intervals use 1,000 bootstrap resamples of 0.25-degree spatial blocks. The core selected-model F1 interval is **{percent(core['selected_model_uncertainty']['f1_95_interval'][0])}–{percent(core['selected_model_uncertainty']['f1_95_interval'][1])}**, across {core['selected_model_uncertainty']['blocks']} blocks. These approximate intervals are conditional on one event and may still understate spatial dependence. They do not establish global reliability or independent evidence from millions of pixels.

    ## 9. Water area and map interpretation

    Core evaluated support is **{core['area_km2']['scored']:.2f} km²**. Within that same support, predicted water is **{core['area_km2']['predicted_water_scored']:.2f} km²** and reference water is **{core['area_km2']['reference_water_scored']:.2f} km²**. These are water-covered areas, not newly flooded areas or crop loss.

    Areas are calculated from WGS84 geodesic pixel footprints. The rasters are in degrees, so multiplying each pixel by 100 m² would be inappropriate at this latitude. An overlap audit prevents double counting. The dataset is sampled, with gaps; never extrapolate tile water area to the entire selection rectangle.

    ## 10. What this establishes, and phase 2

    Phase 1 establishes a running surface-water model with an event-held-out test and a fixed geographic application. It does not establish crop-specific accuracy, underground saturation, persistence, flood onset, year-to-year transfer, or all-weather fusion performance. Optical reference-source bias, mixed pixels, uncertain labels and missing cloud QA remain material limitations.

    In phase 2 retain the study geometry, obtain repeated same-orbit S1 and quality-controlled S2 observations, distinguish permanent water and intentional irrigation, add cropland/parcel context, and define repeated-observation persistence with independent reference dates. For this 2016 case, do not assume modern L2A products are interchangeable with supplied L1C inputs. New seasons can be added with a deliberately validated processing choice. That extension needs its own validation set and cannot be claimed from these single-event results.
    """)
    # Dedent cannot strip interpolated table lines consistently; remove only the template's four-space indent.
    text="\n".join(line[4:] if line.startswith("    ") else line for line in text.splitlines())+"\n"
    (ROOT/"METHODOLOGY.md").write_text(text)
    notes=dedent(f"""\
    # Tomorrow's demonstration: five-minute speaking notes

    ## 0:00–0:45 — What we built
    "We completed phase 1: surface-water detection from satellite images. The model produces a georeferenced water mask without seeing the answer labels. Temporal waterlogging is our next phase, not a result we claim today."

    ## 0:45–1:30 — Why this area and data
    "Our study is a fixed Brahmaputra floodplain corridor in central Assam, bounded by 92.50–93.70 E and 26.50–26.95 N. There are {audit['core_tiles']} fully contained labelled tiles from 12 August 2016. We use only the supplied tile footprints, not the whole rectangle. The two sensors were acquired on the same date."

    Show `results/demo.html`, then the coverage figure.

    ## 1:30–2:30 — How the model works
    "We turn each pixel into radar measurements, optical reflectances and water/vegetation indices. Random Forest learns how those measurements distinguish water and non-water. We compared radar, optical and fusion models with two threshold baselines."

    "We trained on 310 tiles from eight events, tuned on 68 tiles from Bolivia and Ghana, and tested on all 68 India tiles. No India image trained the classifier or selected its threshold."

    ## 2:30–3:30 — Actual results
    "The validation-selected model is {LABELS[selected]}. In our fixed study coverage it achieved water F1 {percent(m['f1'])}, IoU {percent(m['iou'])}, precision {percent(m['precision'])} and recall {percent(m['recall'])}. The broader India test F1 is {percent(mr['f1'])}. These measure agreement with benchmark labels, not field-survey accuracy."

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
    """)
    (ROOT/"PRESENTATION_NOTES.md").write_text(notes)


def website(summary,audit,rows,config):
    selected=summary["selected_model"];core=summary["scopes"]["core"];m=core["models"][selected]
    def table(scope):
        return "".join("<tr><td>"+LABELS[n]+(" <span class='tag'>validation choice</span>" if n==selected else "")+"</td>"+
                       "".join("<td>"+percent(scope['models'][n][k])+"</td>" for k in ["precision","recall","f1","iou"])+"</tr>" for n in ORDER)
    payload={"rows":rows,"selected":selected,"examples":summary["illustrations"]}
    template='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Water | Phase 1 research demonstration</title>
<style>
:root{--ink:#143244;--muted:#617580;--blue:#087cab;--green:#22aa8c;--line:#dce5e8;--paper:#f4f8f9}*{box-sizing:border-box}body{margin:0;font:16px/1.6 system-ui,-apple-system,sans-serif;background:var(--paper);color:var(--ink)}header{background:#112d40;color:white;padding:42px max(5vw,20px) 36px}.eyebrow{font-size:12px;letter-spacing:3px;color:#85d8d0;font-weight:700}h1{font-size:clamp(30px,4vw,49px);line-height:1.15;max-width:950px;margin:16px 0}header p{color:#c5d9e2;max-width:850px}.status{display:inline-block;border:1px solid #567281;border-radius:99px;padding:5px 13px;font-size:12px}nav{display:flex;gap:22px;margin-top:22px}nav a{color:#b5e9e5;text-decoration:none;font-size:14px}main{max-width:1240px;margin:auto;padding:28px 24px 60px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}.stat{background:white;border:1px solid var(--line);padding:24px;border-radius:12px}.stat b{display:block;font-size:32px;line-height:1.1}.stat span{font-size:13px;color:var(--muted)}section{margin-top:36px;background:white;padding:28px;border:1px solid var(--line);border-radius:14px}h2{font-size:25px;margin:0 0 12px}h3{font-size:16px}p{margin:10px 0}small,.muted{color:var(--muted)}.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:30px}.map{width:100%;border-radius:8px}.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.step{background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:18px}.step b{color:var(--blue);display:block}.step p{font-size:14px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:12px 8px;border-bottom:1px solid var(--line)}th{font-size:12px;text-transform:uppercase;color:var(--muted)}.tag{font-size:10px;display:inline-block;border-radius:5px;padding:1px 6px;background:#dff4ed;color:#137960}.controls{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}select,button{padding:9px 12px;background:white;border:1px solid #b9ced7;border-radius:7px;color:var(--ink);font:inherit;font-size:14px}button{cursor:pointer}button:hover{background:#edf5f6}.case{width:100%;border:1px solid var(--line);border-radius:10px}.chips{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;padding:14px;background:var(--paper);border-radius:8px;margin-bottom:16px}.note{border-left:3px solid var(--green);padding:4px 16px;background:#f2faf7}.download{color:var(--blue)}code{font:13px ui-monospace,monospace;background:#eff4f6;padding:2px 5px}footer{margin-top:30px;color:var(--muted);font-size:13px}.scroll{overflow:auto}@media(max-width:800px){.stats,.steps{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}section{padding:20px}.stat b{font-size:25px}}@media(max-width:480px){.stats,.steps{grid-template-columns:1fr}main{padding:20px 12px}nav{gap:12px}}
</style></head><body><header><div class="eyebrow">EARTH OBSERVATION / PHASE 01</div><h1>Surface water, detected.<br>A held-out study in Assam.</h1><p>A working satellite classification model, evaluated on an India event excluded from training and tuning. This viewer displays measured outputs from the uploaded Sen1Floods11 hand-labelled data.</p><span class="status">Completed local experiment · 12 August 2016 imagery · Offline results viewer</span><nav><a href="#area">Study area</a><a href="#method">Method</a><a href="#results">Results</a><a href="#explore">Explore every tile</a></nav></header>
<main><div class="stats"><div class="stat"><b>@@F1@@</b><span>water F1 · fixed study coverage</span></div><div class="stat"><b>@@IOU@@</b><span>water intersection-over-union</span></div><div class="stat"><b>@@CORE@@ / 68</b><span>core study / regional test tiles</span></div><div class="stat"><b>310 → 68 → 68</b><span>train → validation → test tiles</span></div></div>
<section id="area"><div class="grid"><div><h2>A geography chosen before modelling</h2><p><strong>Brahmaputra floodplain corridor, central Assam, India.</strong></p><p>The fixed selection rectangle is 92.50–93.70° E and 26.50–26.95° N. @@CORE@@ supplied tiles lie fully inside it, covering @@AREA@@ km². Both sensors are dated 12 August 2016.</p><p>The footprint is sampled and discontinuous. White gaps have no supplied image tile; the rectangle is not a district boundary or complete regional map.</p><p><a class="download" href="study_area.geojson" download>Download the exact study geometry</a> · <a class="download" href="test_tile_footprints.geojson" download>All test footprints</a></p><div class="note">All India tiles were held out. Bolivia and Ghana selected thresholds; eight other events trained the models.</div></div><img class="map" src="figures/study_map.png" alt="Geographic tile coverage and the fixed study rectangle"></div></section>
<section id="method"><h2>From measurements to a water mask</h2><div class="steps"><div class="step"><b>01 / Pair and audit</b><p>446 radar, optical and reference triplets. Check bands, georeferencing, nodata and tile overlap.</p></div><div class="step"><b>02 / Separate events</b><p>Keep every India image away from fitting and tuning. No pixel coordinates or country IDs enter the model.</p></div><div class="step"><b>03 / Describe each pixel</b><p>Radar VV/VH, six reflectance bands and four spectral indices. Use source units consistently.</p></div><div class="step"><b>04 / Fit and compare</b><p>Three Random Forests and two threshold baselines. Sampling weights restore natural class prevalence.</p></div><div class="step"><b>05 / Choose on validation</b><p>@@SELECTED@@ was selected before test evaluation. Its score threshold is stored with the model.</p></div><div class="step"><b>06 / Predict and verify</b><p>Predict without labels. Then score against valid reference pixels and export georeferenced results.</p></div></div></section>
<section id="results"><h2>Measured performance</h2><p class="muted">Pixel-pooled water metrics on common valid-input/reference support. Core and broader regional results are reported separately.</p><h3>Fixed study coverage · @@CORE@@ tiles</h3><div class="scroll"><table><thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>IoU</th></tr></thead><tbody>@@TABLE_CORE@@</tbody></table></div><h3>All held-out India coverage · 68 tiles</h3><div class="scroll"><table><thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>IoU</th></tr></thead><tbody>@@TABLE_ALL@@</tbody></table></div><p>@@SCORED@@ core pixels were scored. On the same support, predicted water covers @@PRED_AREA@@ km²; reference water covers @@REF_AREA@@ km². These are surface-water areas, including permanent water.</p><p><a class="download" href="metrics.csv" download>Download metrics</a> · <a class="download" href="summary.json" download>Counts, support and uncertainty</a></p></section>
<section id="explore"><h2>Inspect predictions, including failures</h2><p>All 68 test tiles are available. The initial example is the median-scoring core tile; this selection does not determine reported aggregate scores.</p><div class="controls"><select id="scope" aria-label="Choose coverage"><option value="core">Core study tiles</option><option value="all">All India test tiles</option></select><select id="tile" aria-label="Choose image tile"></select><button id="median">Median core example</button><button id="worst">Weakest core example</button></div><div id="tile-stats" class="chips"></div><img id="case" class="case" alt="Satellite image, reference mask, predicted water and error comparison"><p id="coords" class="muted"></p><p><a id="raster" class="download" download>Download this tile's predicted GeoTIFF</a></p><small>Blue: water / correctly detected water. Orange: false detection. Magenta: missed water. Dark reference/error areas are unscored. Prediction overlays can extend into unlabelled areas and are not validated there.</small></section>
<section><h2>What this experiment establishes</h2><p>A trained surface-water detector can transfer to an unseen India event with the measured accuracy above. The selection of an optical model is an experimental result; fusion was tested, not assumed superior.</p><div class="note"><strong>Scope of the evidence.</strong> Water labels were interpreted using satellite imagery, including optical information. Results are agreement with those labels, not field-survey verification. A single event does not establish global reliability. Unknown-reference pixels are excluded, and the optical branch has no validated cloud mask.</div><p>Phase 2 will add repeated observations, cropland context and independent timing evidence. The current model does not establish persistent waterlogging, groundwater depth or crop damage.</p><p><a class="download" href="../METHODOLOGY.md">Full methodology</a> · <a class="download" href="../output/pdf/phase1_methodology_results.pdf">Professor brief PDF</a> · <a class="download" href="../README.md">Run the model</a></p></section>
<footer>Sen1Floods11 · Bonafilia et al., CVPR Workshops 2020. Custom event-held-out experiment; not the paper's original split. No network request or live model training is needed for this viewer.</footer></main>
<script id="data" type="application/json">@@DATA@@</script><script>
const D=JSON.parse(document.getElementById('data').textContent),scope=document.getElementById('scope'),sel=document.getElementById('tile');
const pct=x=>x===null?'n/a':(100*x).toFixed(2)+'%';
function show(){const r=D.rows.find(x=>x.chip_id===sel.value);if(!r)return;const m=r.models[D.selected];document.getElementById('case').src=r.figure;document.getElementById('tile-stats').innerHTML=`<strong>${r.chip_id}</strong><span>F1 ${pct(m.f1)}</span><span>IoU ${pct(m.iou)}</span><span>Precision ${pct(m.precision)}</span><span>Recall ${pct(m.recall)}</span>`;document.getElementById('coords').textContent=`W/S/E/N: ${r.bounds.map(x=>x.toFixed(5)).join(', ')} · Scored pixels: ${r.scored_pixels.toLocaleString()} · Prediction: ${D.selected}`;document.getElementById('raster').href='predictions/'+r.chip_id+'_water.tif';}
function fill(id){sel.innerHTML='';D.rows.filter(r=>scope.value==='all'||r.core_study).forEach(r=>{let o=document.createElement('option');o.value=r.chip_id;o.textContent=r.chip_id;sel.append(o);});if(id&&[...sel.options].some(o=>o.value===id))sel.value=id;show();}
scope.onchange=()=>fill();sel.onchange=show;document.getElementById('median').onclick=()=>{scope.value='core';fill(D.examples.median_core);};document.getElementById('worst').onclick=()=>{scope.value='core';fill(D.examples.worst_core);};fill(D.examples.median_core);
</script></body></html>'''
    replacements={"@@F1@@":percent(m['f1']),"@@IOU@@":percent(m['iou']),"@@CORE@@":str(audit['core_tiles']),
                  "@@AREA@@":f"{core['area_km2']['footprint']:.2f}","@@SELECTED@@":LABELS[selected],
                  "@@TABLE_CORE@@":table(core),"@@TABLE_ALL@@":table(summary['scopes']['all_india']),
                  "@@SCORED@@":f"{core['scored_pixels']:,}","@@PRED_AREA@@":f"{core['area_km2']['predicted_water_scored']:.2f}",
                  "@@REF_AREA@@":f"{core['area_km2']['reference_water_scored']:.2f}","@@DATA@@":json.dumps(payload).replace('</','<\\/')}
    for k,v in replacements.items():template=template.replace(k,v)
    (OUT/"demo.html").write_text(template)


def pdf(summary,audit,sampling,config,selections):
    target=ROOT/"output/pdf/phase1_methodology_results.pdf";target.parent.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(target),pagesize=A4);W,H=A4;left=42;right=W-42;width=W-84
    ink=colors.HexColor('#153449');muted=colors.HexColor('#5b737f');blue=colors.HexColor('#087cab');pale=colors.HexColor('#eff6f8')
    style=ParagraphStyle('body',fontName='Helvetica',fontSize=10.2,leading=14.5,textColor=ink)
    small=ParagraphStyle('small',parent=style,fontSize=8.5,leading=11.5)
    title_style=ParagraphStyle('title',parent=style,fontName='Helvetica-Bold',fontSize=25,leading=29)
    page=0;y=0
    def para(text,st=style,space=9):
        nonlocal y
        p=Paragraph(text,st);_,h=p.wrap(width,y-42)
        if y-h<45:raise ValueError('PDF page overflow; shorten content')
        p.drawOn(c,left,y-h);y-=h+space
    def start(title,kicker):
        nonlocal page,y
        if page:c.showPage()
        page+=1;c.setFillColor(ink);c.rect(0,H-18,W,18,fill=1,stroke=0)
        c.setFont('Helvetica-Bold',8);c.setFillColor(blue);c.drawString(left,H-47,'PHASE 01  /  SATELLITE SURFACE-WATER DETECTION')
        c.setFont('Helvetica',8);c.setFillColor(muted);c.drawString(left,25,'Sen1Floods11 | Hand-labelled subset | Prepared 12 October 2026')
        c.drawRightString(right,25,str(page));y=H-70
        para(title,title_style,11);para(kicker,small,16)
    def sub(text):
        nonlocal y
        y-=4;c.setFillColor(ink);c.setFont('Helvetica-Bold',12);c.drawString(left,y,text);y-=18
    def pic(path,maxh):
        nonlocal y
        with Image.open(path) as im:iw,ih=im.size
        h=min(maxh,width*ih/iw);w=h*iw/ih
        c.drawImage(ImageReader(str(path)),left+(width-w)/2,y-h,width=w,height=h,mask='auto');y-=h+10
    def metric_table(scope):
        nonlocal y
        xs=[left,left+185,left+267,left+343,left+425]
        c.setFillColor(pale);c.rect(left,y-24,width,24,fill=1,stroke=0)
        c.setFont('Helvetica-Bold',8.5);c.setFillColor(ink)
        for x,t in zip(xs,['Method','Precision','Recall','F1','IoU']):c.drawString(x+5,y-16,t)
        y-=25
        for n in ORDER:
            c.setFont('Helvetica-Bold' if n==summary['selected_model'] else 'Helvetica',9)
            for x,t in zip(xs,[LABELS[n]]+[percent(scope['models'][n][k]) for k in ['precision','recall','f1','iou']]):c.drawString(x+5,y-15,t)
            c.setStrokeColor(colors.HexColor('#dae5e9'));c.line(left,y-23,right,y-23);y-=25
        y-=10
    selected=summary['selected_model'];core=summary['scopes']['core'];allindia=summary['scopes']['all_india'];m=core['models'][selected]
    start('A working water detector','Research question: how well do radar, optical and combined features detect surface water in an unseen geographic event?')
    para(f"<b>Completed:</b> three trained Random Forest models, two threshold baselines, full held-out evaluation, georeferenced water maps and an offline demo. <b>Principal model:</b> {LABELS[selected]}, chosen on validation events only.")
    para(f"<b>Core study result:</b> water F1 <b>{percent(m['f1'])}</b>, IoU <b>{percent(m['iou'])}</b>, precision {percent(m['precision'])}, recall {percent(m['recall'])}. These measure agreement with satellite-interpreted benchmark labels.")
    sub('A fixed, reproducible study footprint')
    para(f"Brahmaputra floodplain corridor, central Assam, India. Selection bounds: 92.50-93.70 E, 26.50-26.95 N. <b>{audit['core_tiles']} complete supplied tiles</b>; combined footprint <b>{core['area_km2']['footprint']:.2f} km2</b>. S1 and S2 dates: 12 August 2016. Area chosen before model fitting, not by achieved accuracy.")
    pic(OUT/'figures/study_map.png',280)
    para('The red rectangle selects the study. Its white gaps have no supplied tiles. The actual research coverage is the saved union of tile footprints, not the entire rectangle. All 68 India tiles, including those outside the rectangle, were held out.',small)
    para('<b>Phase boundary:</b> surface-water presence only. Permanent water is included. Duration, agricultural damage and root-zone waterlogging are not established.',small)

    start('Methodology','A reproducible CPU workflow with event separation and label-independent inference.')
    for title,text in [
        ('1. Audit the data',f"{audit['triplets']} matched radar/optical/reference triplets. Check CRS, transform, shape, band order, label codes and footprint overlap. Preserve original source rasters."),
        ('2. Separate geographic events','Train: 310 tiles from eight events. Validation: 68 tiles from Bolivia and Ghana. Test: 68 India tiles. These are custom event-disjoint splits; supplied split files are preserved but not used.'),
        ('3. Construct physical features','Radar: VV, VH and VV-VH in dB. Optical: B2, B3, B4, B8, B11 and B12 divided by 10,000, plus NDWI, MNDWI, NDVI and NDMI. Thirteen features total; no location or label enters the model.'),
        ('4. Fit three models',f"Radar-only, optical-only and fusion Random Forests. Up to 800 pixels/class/tile produced {sampling['training_rows']:,} training samples. Inverse sampling weights restore natural prevalence. 80 trees; depth 16; minimum leaf 12; seed 42."),
        ('5. Tune on validation only',f"Choose score thresholds using weighted validation F1. Also tune MNDWI and VH thresholds. The selected model is {LABELS[selected]}, threshold {selections[selected]['threshold']:.2f}. No India labels select the model or threshold."),
        ('6. Predict before scoring','Read satellite inputs, construct features, predict scores and export water masks. The stand-alone prediction command has no reference-label argument. Then compare against valid reference pixels for evaluation.'),
    ]:
        sub(title);para(text)
    para('<b>Quality support:</b> models are compared on common valid radar, optical and reference pixels. Source nodata is excluded. The supplied optical TIFFs have no QA mask; this implementation does not claim validated cloud/shadow removal.',small)
    para('<b>Units:</b> radar is already dB. Optical is L1C, not L2A. B11/B12 occupy raster bands 12/13 because B8A is included. Native coarse optical bands do not gain physical detail from the supplied grid.',small)

    start('Measured results','Full test rasters; pixel-pooled water-class metrics. Bold row was selected using validation, not these test scores.')
    sub(f"Core study: {core['tiles']} tiles, {core['scored_pixels']:,} scored pixels")
    metric_table(core)
    sub(f"Wider test: {allindia['tiles']} India tiles, {allindia['scored_pixels']:,} scored pixels")
    metric_table(allindia)
    pic(OUT/'figures/comparison.png',205)
    para(f"<b>Spatial uncertainty:</b> core F1 interval {percent(core['selected_model_uncertainty']['f1_95_interval'][0])}-{percent(core['selected_model_uncertainty']['f1_95_interval'][1])}, from 1,000 resamples of {core['selected_model_uncertainty']['blocks']} spatial blocks (0.25 degrees). Conditional on this event; not evidence of global accuracy.",small)
    para(f"<b>Area on matched scoring support:</b> {core['area_km2']['scored']:.2f} km2 evaluated; {core['area_km2']['predicted_water_scored']:.2f} km2 predicted water; {core['area_km2']['reference_water_scored']:.2f} km2 reference water. Areas use WGS84 geodesic pixel footprints, not a flat 100 m2/pixel assumption.",small)

    start('Inspect the predictions','The full offline viewer includes every held-out tile. Examples below are explicitly selected by median and lowest core-tile F1, not used to define the study area.')
    for label,key in [('Typical example: median core F1','median_core'),('Failure analysis: lowest core F1','worst_core')]:
        sub(label);pic(OUT/'figures'/(summary['illustrations'][key]+'.png'),180)
    para('Blue: detected/reference water. Orange: predicted water where reference is non-water. Magenta: reference water missed by the model. Dark reference/error regions are unknown or excluded. Predictions in unknown-reference areas are not validated.',small)
    sub('Interpretation')
    para('A visually convincing overlay is insufficient: report missed water and false detections as well as aggregate metrics. Low-water tiles can have low F1 from a small number of mistakes; their full confusion counts are retained. No test-driven smoothing or tile exclusion was applied.')
    para('Optical information contributed to the original hand-label construction, so strong optical agreement is not independent field verification. Fusion must be judged by measured comparisons, not assumed to outperform every simpler method.')

    start('Reproduce and explain','Everything needed for the first-phase presentation is saved locally. No new dataset download or GPU is required.')
    sub('Presentation sequence')
    para('1. Open <b>results/demo.html</b>: study map, methods, comparison table and every tile.<br/>2. Show the median and weakest examples.<br/>3. Run label-free inference from the README.<br/>4. Explain the split, reference limitations and phase-2 plan.')
    sub('Fresh inference')
    para('Use <b>python -m waterdetect.predict</b> with a trusted saved model, an S1 TIFF, the matching S2 TIFF when required, and an output prefix. The command exports water and score GeoTIFFs. Select <b>optical_rf.joblib</b> for the validation-selected demonstration; <b>sar_rf.joblib</b> runs without optical imagery.',small)
    sub('Files to retain')
    para('<b>METHODOLOGY.md</b>: full method, formulae and results.<br/><b>PRESENTATION_NOTES.md</b>: five-minute explanation and likely questions.<br/><b>results/models/</b>: fitted models.<br/><b>results/manifest.json</b>: exact split and footprints.<br/><b>results/summary.json</b>: scores, counts, area and uncertainty.<br/><b>results/study_area.geojson</b>: locked geography.')
    sub('Limits and next phase')
    para('This is one held-out event and surface-water classification. It does not establish persistence, crop damage, groundwater or worldwide operational reliability. Optical QA and independent references need strengthening for deployment. In phase 2, retain the study geometry and add repeated observations, crop context, permanent-water separation and independent timing evidence.')
    sub('Sources and reproducibility')
    para('Bonafilia et al. (2020), Sen1Floods11, CVPR Workshops. Input schema and dataset: <link href="https://github.com/cloudtostreet/Sen1Floods11" color="#087cab">github.com/cloudtostreet/Sen1Floods11</link>. The original paper describes analyst-corrected satellite labels. Random Forest implementation: scikit-learn 1.9.1. Exact package versions and tested commands are in requirements.txt and README.md.',small)
    para('These results use a custom event-disjoint split, sampled weighted training and full-raster testing. They are not directly comparable with the original paper\'s official-split neural-network scores. The code and generated JSON files are the reproducible record.',small)
    c.setTitle('Phase 1 - Surface-water detection: methodology and results');c.setAuthor('Waterlogging Research Project');c.save()


def main():
    summary=read('summary.json');audit=read('audit.json');rows=read('per_chip_metrics.json')
    config=read('run_config.json');sampling=read('sampling.json');selections=read('threshold_selection.json');manifest=read('manifest.json')
    figures(summary,rows,manifest,config)
    markdown(summary,audit,sampling,config,selections)
    website(summary,audit,rows,config)
    pdf(summary,audit,sampling,config,selections)
    print('Created results/demo.html, METHODOLOGY.md, PRESENTATION_NOTES.md and output/pdf/phase1_methodology_results.pdf')


if __name__=='__main__':
    main()
