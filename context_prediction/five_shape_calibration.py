"""Frozen five-class factorial ablation. Run from the LogiCo environment."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import yaml

from five_component_replacement import ROOT, DATA, describe, score, compute_imagewise_log_metrics

OUT = ROOT / "saved_results/five_shape_calibration"
VARIANTS = ("shape", "role", "both")


def read(path, roles):
    a = np.asarray(Image.open(path))
    parts = []
    for role in range(roles):
        _, labels, stats, centers = cv2.connectedComponentsWithStats((a==role).astype("uint8"))
        rows = []
        for i in np.flatnonzero(stats[1:,-1]>=a.size*.001)+1:
            x,y,w,h,area = stats[i]
            yy,xx = np.nonzero(labels[y:y+h,x:x+w]==i)
            axes = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov([xx,yy])),.25))
            rows.append([*(centers[i]/[a.shape[1],a.shape[0]]), *np.log([area,*axes])])
        parts.append(np.asarray(rows).reshape(-1,5))
    return parts


def context(parts):
    return describe([r[:,:2] for r in parts])


def fields(query, bank, features, scales, kernel):
    out = np.zeros((2,len(query)-1,256,256),np.float32)
    descriptor = context(query)
    for r, pts in enumerate(query[:-1]):
        others = np.arange(len(query))!=r
        refs = np.argsort(((features[:,others]-descriptor[others])**2).sum((1,2)),kind="stable")[:7]
        for j in refs:
            ref = bank[j][r]
            pos = cdist(ref[:,:2],pts[:,:2])/.15
            shape = cdist(ref[:,2:]/scales[r],pts[:,2:]/scales[r],metric="cityblock")/9
            for mode,cost in enumerate((pos,np.hypot(pos,shape))):
                ii,jj = linear_sum_assignment(cost)
                rc,pc = np.ones(len(ref)),np.ones(len(pts))
                rc[ii]=pc[jj]=np.minimum(cost[ii,jj],1)
                impulses = np.zeros((256,256),np.float32)
                for xy,values in ((ref,rc),(pts,pc)):
                    x,y=np.rint(xy[:,:2]*255).astype(int).T
                    np.maximum.at(impulses,(y,x),values)
                out[mode,r]+=cv2.sepFilter2D(impulses,-1,kernel,kernel,borderType=cv2.BORDER_CONSTANT)
    return out/7


def evaluate(cat):
    dest = OUT/cat
    dest.mkdir(parents=True,exist_ok=True)
    n = len(yaml.safe_load((ROOT/f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"])
    bank = [read(p,n) for p in sorted((DATA/cat/"train/good").glob("*.png"))]
    scales=[]
    for r in range(n-1):
        x=np.concatenate([b[r][:,2:] for b in bank])
        scales.append(np.maximum(np.std(x,axis=0),.1) if len(x) else np.ones(3))
    features=np.stack([context(b) for b in bank])
    kernel=cv2.getGaussianKernel(31,5,cv2.CV_32F)
    kernel/=kernel.max()
    def field(p):
        return fields(read(p,n),bank,features,scales,kernel)
    normals=np.stack([field(p) for p in sorted((DATA/cat/"validation/good").glob("*.png"))])
    raw=normals[:,1].max(1)
    tail=raw[raw>=np.quantile(raw,.8)]
    mean,std=tail.mean(),tail.std()
    # Role-specific validation peak distribution calibrates ordinary matching deviations.
    peaks=normals.max((-1,-2))
    center=np.median(peaks,axis=0)[:,:,None,None]
    scale=np.maximum(np.quantile(peaks,.95,axis=0)[:,:,None,None]-center,.05)
    del normals,raw,tail
    base=ROOT/"saved_results"/("breakfast_ab" if cat=="breakfast_box" else "ab_"+cat)
    with (base/"scores.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    image_scores={v:[] for v in VARIANTS}
    for row in rows:
        p=Path(row["image_path"])
        x=field(DATA/cat/"test"/p.parent.name/p.name)
        role_fields=((x-center)/scale).max(1).astype(np.float32)
        with np.load(row["map_path"]) as z:
            b=z["B"]
        for v,h in zip(VARIANTS,((x[1].max(0)-mean)/std,role_fields[0],role_fields[1])):
            merged=np.maximum(b,h)
            flat=merged.ravel()
            k=int(.005*flat.size)
            image_scores[v].append(float(np.partition(flat,-k)[-k:].mean(dtype=np.float64)))
            path=dest/v/"maps"/p.parent.name
            path.mkdir(parents=True,exist_ok=True)
            np.savez(path/(p.stem+".npz"),**{v:merged})
    for v in VARIANTS:
        out=dest/v
        if (out/"result.json").exists():
            continue
        m=compute_imagewise_log_metrics(image_scores[v],[int(r["label"]) for r in rows],[r["image_path"] for r in rows])
        m.update(score(cat,rows,out,v))
        (out/"result.json").write_text(json.dumps(m,indent=2))
        print(cat,v,m["mean-iAUC"],m["logical_auc"],flush=True)


if __name__=="__main__":
    for d in sorted(DATA.iterdir()):
        if d.is_dir() and not all((OUT/d.name/v/"result.json").exists() for v in VARIANTS):
            evaluate(d.name)
