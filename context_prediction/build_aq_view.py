"""Export offline A/Q comparisons from the original test maps; no model fitting."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "saved_results/aq_view"
WORK = (.01,.03,.05)
LOW, STEP = -64., .001


def bins(values):
    return np.floor((values.astype(np.float64)-LOW)/STEP).astype(np.int32)


def write(path, arr):
    if not cv2.imwrite(str(path), arr):
        raise IOError(path)


def build(cat):
    saved = ROOT/"saved_results"
    old = saved/("breakfast_ab" if cat=="breakfast_box" else "ab_"+cat)
    cfg = saved/"five_shape_calibration"/cat/"configuration"
    data = ROOT/"data/mvtec_loco"/cat
    spec = {x["pixel_value"]:x for x in json.loads((data/"defects_config.json").read_text())}
    with (old/"scores.csv").open(encoding="utf-8-sig") as f:
        paths = [Path(x["image_path"]) for x in csv.DictReader(f)]
    def qmap(p):
        with np.load(cfg/"maps"/p.parent.name/(p.stem+".npz")) as z:
            return z["configuration"]
    def masks(p):
        return [np.array(Image.open(g)) for g in sorted((data/"ground_truth"/p.parent.name/p.stem).glob("*.png"))]
    hist = np.zeros(1,np.int64)
    for p in paths:
        if p.parent.name=="structural_anomalies":
            continue
        with Image.open(p) as im:
            arr=cv2.resize(qmap(p),im.size)
        for mask in masks(p):
            arr[mask>0]=np.nan
        counts=np.bincount(bins(arr[np.isfinite(arr)]))
        if len(hist)<len(counts):
            hist=np.pad(hist,(0,len(counts)-len(hist)))
        hist[:len(counts)]+=counts
    tail=np.r_[np.cumsum(hist[::-1])[::-1],0]/hist.sum()
    cuts=[int(np.flatnonzero(tail<=w)[0]) for w in WORK]
    official=json.loads((cfg/"result.json").read_text())
    assert abs(LOW+cuts[0]*STEP-official["threshold"])<1e-6
    ap=json.loads((old/"diagnosis/diagnosis.json").read_text(encoding="utf-8"))["variants"]["A"]["points"]
    meta={"a":[[ap[str(w)]["threshold"],ap[str(w)]["actual_fpr"]] for w in WORK],
          "q":[[LOW+k*STEP,tail[k]] for k in cuts],"images":[]}
    for p in paths:
        group=p.parent.name
        dest=OUT/cat/group/p.stem
        dest.mkdir(parents=True,exist_ok=True)
        gt=masks(p)
        with Image.open(p) as im:
            size=im.size
        assert gt or group=="good"
        union=np.maximum.reduce(gt)>0 if gt else np.zeros(size[::-1],bool)
        names=[]
        width,height=size
        preview=(round(width*600/max(size)),round(height*600/max(size)))
        for i,g in enumerate(gt):
            names.append(spec[int(g.max())]["defect_name"])
            write(dest/f"gt{i}.png",cv2.resize((g>0).astype("uint8")*255,preview,interpolation=cv2.INTER_NEAREST))
        write(dest/"gt.png",cv2.resize(union.astype("uint8")*255,preview,interpolation=cv2.INTER_NEAREST))
        with np.load(old/"maps"/group/(p.stem+".npz")) as z:
            a=z["A"]
        q=qmap(p)
        upper=float(max(a.max(),q.max(),1e-6))
        row=dict(group=group,id=p.stem,names=names,ratio=width/height,upper=upper)
        for key,raw in (("a",a),("q",q)):
            img=cv2.resize(raw,size)
            idx=bins(img) if key=="q" else None
            flat=raw.ravel()
            n=int(flat.size*.005)
            row[key]=dict(score=float(np.partition(flat,-n)[-n:].mean(dtype=np.float64)),coverage=[])
            for j,w in enumerate(WORK):
                binary=(idx>=cuts[j]) if key=="q" else (img>meta[key][j][0])
                write(dest/f"{key}{j}.png",cv2.resize(binary.astype("uint8")*255,preview,interpolation=cv2.INTER_NEAREST))
                cov=[]
                for g in gt:
                    s=spec[int(g.max())]; area=np.count_nonzero(g)
                    sat=s["saturation_threshold"]
                    denom=int(sat*area) if s["relative_saturation"] else min(area,sat)
                    cov.append(min(1.,float(binary[g>0].sum())/denom) if denom else None)
                row[key]["coverage"].append(cov)
            for suffix,hi in (("shared",upper),("local",max(float(raw.max()),1e-6))):
                small=cv2.resize(raw,preview)
                write(dest/f"{key}_{suffix}.png",cv2.applyColorMap(np.uint8(np.clip(small/hi,0,1)*255),cv2.COLORMAP_INFERNO))
            row[key]["max"]=float(raw.max())
        meta["images"].append(row)
    print(cat,len(paths),flush=True)
    return meta


if __name__=="__main__":
    cats=["breakfast_box","juice_bottle","pushpins","screw_bag","splicing_connectors"]
    meta={c:build(c) for c in cats}
    (OUT/"data.js").write_text("const DATA="+json.dumps(meta,ensure_ascii=False)+";",encoding="utf-8")
    (OUT/"index.html").write_bytes(Path(__file__).with_name("aq_view.html").read_bytes())
