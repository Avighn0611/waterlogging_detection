"""Run a trained model on satellite inputs without supplying any reference mask."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .core import load_inputs, predict_scores, write_outputs, pixel_area_grid


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True,help="Trusted, locally trained .joblib model")
    ap.add_argument("--s1",required=True)
    ap.add_argument("--s2",help="Required for optical/fusion models; aligned 13-band L1C TIFF")
    ap.add_argument("--output",required=True,help="Output prefix")
    a=ap.parse_args()
    b=joblib.load(a.model)
    if b["name"]!="sar_rf" and not a.s2:
        ap.error("The selected model requires --s2")
    f,valid,profile,rgb=load_inputs(a.s1,a.s2 if b["name"]!="sar_rf" else None)
    scores=predict_scores(b,f,valid)
    write_outputs(a.output,scores,valid,profile,b["threshold"])
    area=pixel_area_grid(profile)
    result={"model":b["name"],"threshold":b["threshold"],"input_valid_pixels":int(valid.sum()),
            "predicted_water_km2":float(area[valid & (scores>=b["threshold"])].sum()/1e6),
            "reference_labels_used":False,"product":"surface-water estimate; no persistence or crop-damage claim"}
    Path(str(a.output)+"_metadata.json").write_text(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if rgb is None:
        base=np.clip((f[:,:,0]+30)/30,0,1)
        base=np.repeat(base[:,:,None],3,axis=2)
        source_title="Sentinel-1 VV backscatter"
    else:
        base=np.clip(rgb/.30,0,1)**(1/1.2)
        source_title="Sentinel-2 true colour"
    base=np.nan_to_num(base)
    overlay=base.copy();water=valid & (scores>=b['threshold'])
    overlay[water]=.4*base[water]+.6*np.array([0,.55,1])
    overlay[~valid]=[.14,.18,.24]
    fig,axes=plt.subplots(1,2,figsize=(10,5.4))
    fig.subplots_adjust(left=.01,right=.99,bottom=.08,top=.88,wspace=.02)
    for ax,im,title in zip(axes,[base,overlay],[source_title,"Predicted surface water (blue)"]):
        ax.imshow(im);ax.set_title(title);ax.axis('off')
    fig.suptitle(f"Fresh inference | {b['name']} | {result['predicted_water_km2']:.2f} km2 predicted water")
    fig.text(.5,.01,'Satellite inputs only. No reference labels read; this image does not establish accuracy or waterlogging.',ha='center',fontsize=9)
    fig.savefig(str(a.output)+'_preview.png',dpi=150);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
