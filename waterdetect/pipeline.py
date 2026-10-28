"""Audit, train, select thresholds on separate events, then evaluate India once."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from shapely.geometry import box, mapping
from shapely.ops import unary_union
from sklearn.ensemble import RandomForestClassifier

from .core import (FEATURE_NAMES, MODEL_COLUMNS, aligned, load_inputs, load_reference,
                   confusion, metrics, select_threshold, predict_scores,
                   write_outputs, pixel_area_grid)


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False))


def log(message):
    print(message, flush=True)


def audit(config, out):
    root = Path(config["data_root"])
    hand = root / "handlabeled"
    event_metadata = json.loads((root/"Sen1Floods11_Metadata.geojson").read_text())
    metadata = {f["properties"]["location"]: f["properties"] for f in event_metadata["features"]}
    metadata["Mekong"] = metadata["Cambodia"]
    records, footprints = [], []
    study = box(*config["study_bbox_wgs84"])
    label_paths = sorted((hand/"LabelHand").glob("*_LabelHand.tif"))
    if not label_paths:
        raise ValueError("No hand-labelled files found under " + str(hand))
    for i, label_path in enumerate(label_paths):
        chip = label_path.name.removesuffix("_LabelHand.tif")
        event = chip.split("_")[0]
        paths = {"s1":hand/"S1Hand"/(chip+"_S1Hand.tif"),
                 "s2":hand/"S2Hand"/(chip+"_S2Hand.tif"), "label":label_path}
        for p in paths.values():
            if not p.exists():
                raise ValueError("Missing paired input: " + str(p))
        with rasterio.open(paths["s1"]) as a, rasterio.open(paths["s2"]) as b, rasterio.open(label_path) as c:
            if not aligned(a,b) or not aligned(a,c) or a.count != 2 or b.count != 13:
                raise ValueError("Pair geometry/band mismatch: " + chip)
            y = c.read(1)
            if not np.isin(y, [-1,0,1]).all():
                raise ValueError("Unknown label in " + chip)
            bounds = list(a.bounds)
        split = ("test" if event in config["test_events"] else
                 "validation" if event in config["validation_events"] else "train")
        core = event == "India" and study.covers(box(*bounds))
        record = dict(chip_id=chip, event=event, split=split, core_study=core,
                      **{k:str(v) for k,v in paths.items()}, bounds=bounds,
                      s1_date=metadata[event]["s1_date"], s2_date=metadata[event]["s2_date"],
                      reference_invalid=int((y==-1).sum()), reference_nonwater=int((y==0).sum()),
                      reference_water=int((y==1).sum()), label_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest(),
                      input_bytes={k:p.stat().st_size for k,p in paths.items()})
        records.append(record)
        if split == "test":
            footprints.append(dict(type="Feature", geometry=mapping(box(*bounds)),
                                   properties={k:record[k] for k in ["chip_id","core_study","s1_date","s2_date"]}))
        if (i+1)%100==0:
            log(f"Audited {i+1}/{len(label_paths)} image/label triplets")
    # Spatial overlap would invalidate pooled area and could create duplicated evidence.
    for i,a in enumerate(records):
        for b in records[i+1:]:
            if a["event"] != b["event"]:
                continue
            inter = box(*a["bounds"]).intersection(box(*b["bounds"])).area
            if inter > 1e-10:
                raise ValueError("Overlapping chip footprints: " + a["chip_id"] + ", " + b["chip_id"])
    core_boxes = [box(*r["bounds"]) for r in records if r["core_study"]]
    if not core_boxes:
        raise ValueError("Study rectangle contains no complete test tiles")
    save_json(out/"manifest.json", records)
    save_json(out/"test_tile_footprints.geojson", {"type":"FeatureCollection", "features":footprints})
    save_json(out/"study_area.geojson", {"type":"FeatureCollection", "features":[
        {"type":"Feature", "geometry":mapping(study), "properties":{"name":config["study_name"], "role":"geographic selection rectangle; not full raster coverage"}},
        {"type":"Feature", "geometry":mapping(unary_union(core_boxes)), "properties":{"name":"Actual evaluated study coverage", "tile_count":len(core_boxes), "role":"union of supplied tiles"}}
    ]})
    summary = {"triplets":len(records), "events":dict(Counter(r["event"] for r in records)),
               "splits":dict(Counter(r["split"] for r in records)), "core_tiles":len(core_boxes),
               "study_bbox_wgs84":config["study_bbox_wgs84"], "overlap_check":"passed",
               "manifest_sha256":hashlib.sha256((out/"manifest.json").read_bytes()).hexdigest()}
    save_json(out/"audit.json", summary)
    log("Dataset audit: " + json.dumps(summary))
    return records


def sample(records, config, split):
    rng = np.random.default_rng(config["seed"] + (0 if split=="train" else 1))
    cap = config[("training" if split=="train" else "validation")+"_pixels_per_class_per_chip"]
    xs, ys, ws = [], [], []
    selected = [r for r in records if r["split"]==split]
    for i,r in enumerate(selected):
        f, valid, profile, _ = load_inputs(r["s1"],r["s2"])
        y = load_reference(r["label"],profile)
        flat = f.reshape(-1, f.shape[-1])
        for cls in [0,1]:
            loc = np.flatnonzero((valid & (y==cls)).ravel())
            if not len(loc):
                continue
            n = min(cap,len(loc)); ids = rng.choice(loc,n,replace=False)
            xs.append(flat[ids]); ys.append(np.full(n,cls,np.uint8))
            # Recover the natural pixel prevalence after class-stratified sampling.
            ws.append(np.full(n,len(loc)/n,np.float64))
        if (i+1)%40==0 or i+1==len(selected):
            log(f"{split}: sampled {i+1}/{len(selected)} tiles")
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)


def train(records, config, out):
    x,y,w = sample(records,config,"train")
    vx,vy,vw = sample(records,config,"validation")
    save_json(out/"sampling.json", {"training_rows":len(y), "training_sample_water":int(y.sum()),
                                   "validation_rows":len(vy), "training_represented_pixels":float(w.sum()),
                                   "validation_represented_pixels":float(vw.sum()),
                                   "weights":"inverse class sampling probability within each tile"})
    models, selections = {}, {}
    for name,cols in MODEL_COLUMNS.items():
        start = time.time()
        log(f"Training {name}: {len(y):,} sampled pixels; {len(cols)} features")
        rf = RandomForestClassifier(**config["random_forest"])
        rf.fit(x[:,cols],y,sample_weight=w/w.mean())
        score = rf.predict_proba(vx[:,cols])[:,1]
        threshold, grid = select_threshold(score,vy,vw,config["probability_threshold_grid"])
        bundle = {"model":rf, "columns":cols, "feature_names":[FEATURE_NAMES[c] for c in cols],
                  "threshold":threshold, "name":name, "input_contract":"Sen1Floods11 S1 dB / 13-band S2 L1C scaled 10000",
                  "train_events":sorted(set(r["event"] for r in records if r["split"]=="train")),
                  "validation_events":config["validation_events"], "excluded_test_events":config["test_events"]}
        joblib.dump(bundle,out/"models"/(name+".joblib"),compress=3)
        models[name] = bundle
        selections[name] = {"threshold":threshold, "selection":"max F1 on inverse-weighted validation samples",
                            "grid":grid, "fit_and_tune_seconds":time.time()-start,
                            "impurity_importance":dict(zip(bundle["feature_names"],rf.feature_importances_.tolist()))}
        log(f"Saved {name}, threshold={threshold:.2f}, time={time.time()-start:.1f}s")
    t,grid = select_threshold(vx[:,10],vy,vw,np.linspace(-0.5,0.5,101))
    selections["mndwi_threshold"] = {"threshold":t,"direction":"greater","grid":grid}
    t,grid = select_threshold(vx[:,1],vy,vw,np.linspace(-35,-5,121),direction="less")
    selections["vh_threshold"] = {"threshold":t,"direction":"less","grid":grid}
    # Choose the deployable model using only validation, before test scoring.
    chosen = max(models, key=lambda n:max(row["f1"] or 0 for row in selections[n]["grid"]))
    save_json(out/"threshold_selection.json", selections)
    save_json(out/"model_selection.json", {"selected_model":chosen,"criterion":"highest weighted validation F1 among the three RF models", "test_used_for_selection":False})
    log("Model selected on validation only: " + chosen)
    return models,selections


def preview(r, rgb, f, y, valid, scores, bundles, selected, out):
    p = scores[selected]>=bundles[selected]["threshold"]
    eval_valid = valid & np.isin(y,[0,1])
    rgb = np.clip(rgb/0.30,0,1)**(1/1.2)
    rgb = np.nan_to_num(rgb)
    grey = np.array([0.14,0.18,0.24])
    reference = np.zeros((*y.shape,3))+grey
    reference[y==0] = [0.88,0.91,0.89]; reference[y==1]=[0.04,0.48,0.92]
    overlay = rgb.copy(); overlay[p & valid] = .4*overlay[p & valid]+.6*np.array([0.0,0.55,1.0])
    overlay[~valid]=grey
    error = np.zeros((*y.shape,3))+grey
    error[eval_valid & (y==0) & ~p]=[0.88,0.91,0.89]
    error[eval_valid & (y==1) & p]=[0.05,0.58,0.90]
    error[eval_valid & (y==0) & p]=[0.98,0.43,0.16]
    error[eval_valid & (y==1) & ~p]=[0.82,0.12,0.39]
    fig, axes = plt.subplots(1,4,figsize=(15,4.3),layout="constrained")
    for ax,im,title in zip(axes,[rgb,reference,overlay,error],
                          ["Sentinel-2 true colour","Human reference","Predicted water overlay","Errors on scored pixels"]):
        ax.imshow(im); ax.set_title(title,fontsize=10); ax.axis("off")
    fig.suptitle(r["chip_id"]+" | 12 August 2016 | "+selected+" | "+("core study tile" if r["core_study"] else "regional test tile"),fontsize=12)
    fig.text(.5,.012,"Blue: water / correct water   Orange: false water   Magenta: missed water   Dark: unscored or unavailable",ha="center",fontsize=9)
    fig.savefig(out/"figures"/(r["chip_id"]+".png"),dpi=120,facecolor="white")
    plt.close(fig)


def block_bootstrap(rows, name, scope, seed=42):
    # Approx. 0.25-degree geographic blocks, not millions of independent pixels.
    groups = {}
    for r in rows:
        if scope=="core" and not r["core_study"]:
            continue
        b=r["bounds"]; key=(int(np.floor(((b[0]+b[2])/2)/.25)),int(np.floor(((b[1]+b[3])/2)/.25)))
        groups.setdefault(key,np.zeros(4,dtype=np.float64))
        groups[key]+=np.array([r["models"][name][k] for k in ["tn","fp","fn","tp"]])
    arr=np.array(list(groups.values())); rng=np.random.default_rng(seed)
    draws=[]
    for _ in range(1000):
        m=metrics(arr[rng.integers(0,len(arr),len(arr))].sum(axis=0))
        if m["f1"] is not None:
            draws.append([m["f1"],m["iou"]])
    q=np.quantile(np.array(draws),[.025,.975],axis=0)
    return {"blocks":len(arr),"f1_95_interval":q[:,0].tolist(),"iou_95_interval":q[:,1].tolist(),
            "method":"1000 resamples of 0.25-degree spatial blocks, conditional on this one event; not cross-event uncertainty"}


def evaluate(records, models, selections, config, out):
    names=list(models)+["mndwi_threshold","vh_threshold"]
    selected=json.loads((out/"model_selection.json").read_text())["selected_model"]
    aggregates={scope:{n:np.zeros(4,np.int64) for n in names} for scope in ["all_india","core"]}
    rows=[]
    tests=[r for r in records if r["split"]=="test"]
    for i,r in enumerate(tests):
        f,valid,profile,rgb=load_inputs(r["s1"],r["s2"])
        # Prediction and exported footprint depend only on satellite data.
        scores={n:predict_scores(b,f,valid,config["prediction_chunk_pixels"]) for n,b in models.items()}
        write_outputs(out/"predictions"/r["chip_id"],scores[selected],valid,profile,models[selected]["threshold"])
        y=load_reference(r["label"],profile)
        score_valid=valid & np.isin(y,[0,1])
        areas=pixel_area_grid(profile)
        row={k:r[k] for k in ["chip_id","event","core_study","bounds","s1_date","s2_date"]}
        row.update(reference_valid_pixels=int(np.isin(y,[0,1]).sum()), scored_pixels=int(score_valid.sum()),
                   input_valid_pixels=int(valid.sum()),total_pixels=int(valid.size),
                   models={},figure="figures/"+r["chip_id"]+".png")
        for n in names:
            if n=="mndwi_threshold":
                pred=f[:,:,10]>=selections[n]["threshold"]
            elif n=="vh_threshold":
                pred=f[:,:,1]<=selections[n]["threshold"]
            else:
                pred=scores[n]>=models[n]["threshold"]
            c=confusion(y[score_valid],pred[score_valid]).astype(np.int64)
            row["models"][n]=metrics(c)
            aggregates["all_india"][n]+=c
            if r["core_study"]:
                aggregates["core"][n]+=c
            if n==selected:
                row["area_km2"]={"footprint":float(areas.sum()/1e6),
                                  "input_valid":float(areas[valid].sum()/1e6),
                                  "scored":float(areas[score_valid].sum()/1e6),
                                  "predicted_water_all_inputs":float(areas[valid & pred].sum()/1e6),
                                  "predicted_water_scored":float(areas[score_valid & pred].sum()/1e6),
                                  "reference_water_scored":float(areas[score_valid & (y==1)].sum()/1e6)}
        preview(r,rgb,f,y,valid,scores,models,selected,out)
        rows.append(row)
        log(f"Test {i+1}/{len(tests)} {r['chip_id']}: F1={row['models'][selected]['f1']}; scored={row['scored_pixels']:,}")
    summary={"selected_model":selected,"selection_used_test":False,"scopes":{}}
    for scope,by_model in aggregates.items():
        relevant=[r for r in rows if scope=="all_india" or r["core_study"]]
        summary["scopes"][scope]={"tiles":len(relevant), "models":{n:metrics(c) for n,c in by_model.items()},
              "reference_valid_pixels":sum(r["reference_valid_pixels"] for r in relevant),
              "scored_pixels":sum(r["scored_pixels"] for r in relevant),
              "total_pixels":sum(r["total_pixels"] for r in relevant),
              "area_km2":{k:sum(r["area_km2"][k] for r in relevant) for k in relevant[0]["area_km2"]},
              "selected_model_uncertainty":block_bootstrap(rows,selected,scope)}
    core=[r for r in rows if r["core_study"] and r["models"][selected]["f1"] is not None]
    core.sort(key=lambda r:r["models"][selected]["f1"])
    summary["illustrations"]={"median_core":core[len(core)//2]["chip_id"],"worst_core":core[0]["chip_id"],
                             "best_core":core[-1]["chip_id"],"selection":"All tiles shown in demo; median/worst/best explicitly labelled, not used to define study area"}
    save_json(out/"per_chip_metrics.json",rows)
    save_json(out/"summary.json",summary)
    with (out/"metrics.csv").open("w",newline="") as file:
        fields=["scope","model","tn","fp","fn","tp","pixels","precision","recall","f1","iou","false_positive_rate","accuracy"]
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        for scope,v in summary["scopes"].items():
            for n,m in v["models"].items():writer.writerow({"scope":scope,"model":n,**m})
    log("Evaluation complete: " + json.dumps(summary))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",default="configs/phase1.json")
    ap.add_argument("--stage",choices=["all","audit","train","evaluate"],default="all")
    args=ap.parse_args()
    config=json.loads(Path(args.config).read_text());out=Path(config["output_root"])
    for d in [out,out/"models",out/"figures",out/"predictions"]:d.mkdir(parents=True,exist_ok=True)
    start=time.time()
    save_json(out/"run_config.json",config)
    if args.stage in ["all","audit"]:
        records=audit(config,out)
    else:
        records=json.loads((out/"manifest.json").read_text())
    if args.stage in ["all","train"]:
        models,selections=train(records,config,out)
    if args.stage in ["all","evaluate"]:
        if args.stage=="evaluate":
            models={n:joblib.load(out/"models"/(n+".joblib")) for n in MODEL_COLUMNS}
            selections=json.loads((out/"threshold_selection.json").read_text())
        evaluate(records,models,selections,config,out)
    save_json(out/"last_run.json",{"stage":args.stage,"elapsed_seconds":time.time()-start})
    log(f"Finished {args.stage} in {time.time()-start:.1f}s")


if __name__=="__main__":
    main()
