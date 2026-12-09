"""Fit normal configuration distances and localize their supporting mask differences."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from five_array_preflight import DATA, ROOT
OUT = ROOT / "saved_results/five_shape_calibration"


def representation(path, roles, lengths=False):
    labels = np.asarray(Image.open(path))
    descriptors, masks = [], []
    for r in range(roles-1):
        mask = (labels==r).astype("uint8")
        _,ids,stats,_ = cv2.connectedComponentsWithStats(mask)
        areas = stats[1:,-1]
        areas = areas[areas>=mask.size*.001]
        grid = cv2.resize(mask.astype("float32"),(4,4),interpolation=cv2.INTER_AREA)
        area = areas.sum()/mask.size
        descriptors.append([np.log1p(len(areas)),np.sqrt(area),
                            np.sqrt(areas.max(initial=0)/mask.size),*grid.ravel()])
        if lengths:
            axes = []
            for i in np.flatnonzero(stats[1:,-1]>=mask.size*.001)+1:
                x,y,w,h,_ = stats[i]
                yy,xx = np.nonzero(ids[y:y+h,x:x+w]==i)
                axes.append(4*np.sqrt(np.linalg.eigvalsh(np.cov([xx,yy]))[-1])/max(labels.shape))
            descriptors[-1].extend(np.quantile(axes,[0,.25,.5,.75,1]) if axes else np.zeros(5))
        masks.append(cv2.resize(mask.astype("float32"),(64,64),interpolation=cv2.INTER_AREA))
    return np.asarray(descriptors), np.stack(masks)


def configuration_heat_builder(cat, lengths=False):
    roles=len(yaml.safe_load((ROOT/f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"])
    bank=[representation(p,roles,lengths) for p in sorted((DATA/cat/"train/good").glob("*.png"))]
    features=np.stack([b[0] for b in bank])
    masks=np.stack([b[1] for b in bank])
    scale=np.maximum(features.std(0),.03)
    def evidence(path):
        f,m=representation(path,roles,lengths)
        delta=np.abs(features-f)/scale
        dist=(delta[:,:,:3].mean(2)+delta[:,:,3:19].mean(2))/2
        if lengths:
            dist=(2*dist+delta[:,:,19:].mean(2))/3
        amplitudes,fields=[],[]
        for r in range(roles-1):
            others=np.arange(roles-1)!=r
            contextual=np.argsort(dist[:,others].mean(1),kind="stable")[:32]
            best=contextual[np.argsort(dist[contextual,r],kind="stable")[:3]]
            amplitudes.append(dist[best,r].mean())
            field=np.abs(m[r]-masks[best,r].mean(0))
            field=cv2.GaussianBlur(field,(0,0),1.25)
            fields.append(field/max(.05,field.max()))
        return np.array(amplitudes),np.stack(fields)
    cal=np.stack([evidence(p)[0] for p in sorted((DATA/cat/"validation/good").glob("*.png"))])
    center=np.median(cal,axis=0)
    spread=np.maximum(np.quantile(cal,.95,axis=0)-center,.10)
    def heat_map(path):
        a, fields = evidence(path)
        heat = (np.maximum(0, (a-center)/spread)[:, None, None]*fields).max(0)
        return cv2.resize(heat.astype('float32'), (256, 256))
    return heat_map


def run(cat, lengths=False):
    from five_shape_calibration import score, compute_imagewise_log_metrics
    variant="configuration_lengths" if lengths else "configuration"
    out=OUT/cat/variant
    out.mkdir(exist_ok=True,parents=True)
    heat_map = configuration_heat_builder(cat, lengths)
    base=ROOT/"saved_results"/("breakfast_ab" if cat=="breakfast_box" else "ab_"+cat)
    with (base/"scores.csv").open(encoding="utf-8-sig") as file:
        rows=list(csv.DictReader(file))
    scores=[]
    for row in rows:
        p=Path(row["image_path"])
        heat = heat_map(DATA/cat/"test"/p.parent.name/p.name)
        with np.load(row["map_path"]) as z:
            merged=np.maximum(z["B"],heat)
        k=int(merged.size*.005)
        scores.append(np.partition(merged.ravel(),-k)[-k:].mean(dtype=np.float64))
        dest=out/"maps"/p.parent.name
        dest.mkdir(exist_ok=True,parents=True)
        np.savez(dest/(p.stem+".npz"),**{variant:merged})
    m=compute_imagewise_log_metrics(scores,[int(r["label"]) for r in rows],[r["image_path"] for r in rows])
    m.update(score(cat,rows,out,variant))
    (out/"result.json").write_text(json.dumps(m,indent=2))
    print(cat,m["mean-iAUC"],m["logical_auc"],flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--lengths",action="store_true")
    args=parser.parse_args()
    variant="configuration_lengths" if args.lengths else "configuration"
    for d in sorted(DATA.iterdir()):
        if d.is_dir() and not (OUT/d.name/variant/"result.json").exists():
            run(d.name,args.lengths)

