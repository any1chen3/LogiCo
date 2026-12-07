"""Trace paired ranking changes and logical-region coverage on saved predictions."""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "saved_results/five_component_replacement"


def run(cat):
    folder = OUT / cat
    base = ROOT / "saved_results" / ("ab_"+cat)
    data = ROOT/"data/mvtec_loco"/cat
    config = {r["pixel_value"]:r for r in json.loads((data/"defects_config.json").read_text())}
    working = json.loads((base/"diagnosis/diagnosis.json").read_text(encoding="utf-8"))["variants"]
    cuts = [working[v]["points"]["0.01"]["threshold"] for v in ("B","A")]
    cuts.append(json.loads((folder/"results.json").read_text())["component"]["threshold"])
    scores, regions, roles = [], [], Counter()
    for p in (folder/"maps").glob("*/*.npz"):
        group = p.parent.name
        with np.load(base/"maps"/group/p.name) as z, np.load(p) as q:
            maps=[z["B"], z["A"], q["component"]]
        rec=dict(group=group,image=p.stem)
        for k,m in zip(("B","A","C"),maps):
            n=int(m.size*.005)
            rec[k]=np.partition(m.ravel(),-n)[-n:].mean(dtype=np.float64)
        scores.append(rec)
        if group=="good":
            idx=np.argpartition(maps[2].ravel(),-n)[-n:]
            up=maps[2].ravel()[idx]>maps[0].ravel()[idx]
            seg=np.array(Image.open(ROOT/"data/mvtec_loco_segmentations"/cat/"test"/group/(p.stem+".png")))
            labels=cv2.resize(seg,m.shape[::-1],interpolation=cv2.INTER_NEAREST).ravel()
            roles.update(labels[idx[up]].tolist())
        if group=="logical_anomalies":
            for g in sorted((data/"ground_truth"/group/p.stem).glob("*.png")):
                mask=np.array(Image.open(g))
                spec=config[int(mask.max())]
                pixels=mask>0
                area=pixels.sum()
                sat=spec["saturation_threshold"]
                limit=int(sat*area) if spec["relative_saturation"] else min(sat,area)
                if limit==0: continue
                values=[min(1,np.count_nonzero(cv2.resize(m,mask.shape[::-1])[pixels]>cut)/limit)
                        for m,cut in zip(maps,cuts)]
                regions.append(dict(image=p.stem,channel=g.stem,defect=spec["defect_name"],
                                    B=values[0],A=values[1],C=values[2]))
    s=pd.DataFrame(scores)
    good=s[s.group=="good"]
    for k in ("A","C"):
        s[k+"_lift"]=s[k]-s.B
        for group, block in s[s.group!="good"].groupby("group"):
            def win(a,b):
                d=a.to_numpy()[:,None]-b.to_numpy()[None,:]
                return (d>0)+.5*(d==0)
            orig=win(block.B,good.B)
            an=win(block[k],good.B)
            end=win(block[k],good[k])
            s.loc[block.index,k+"_rank_delta"]=(end-orig).sum(1)
            print(cat,k,group,"auc B/new, anomaly-only, normal-only",*[round(x.mean()*100,2) for x in (orig,end,an,win(block.B,good[k]))])
    print("median score lift",s.groupby("group")[["A_lift","C_lift"]].median().round(2))
    print("roles among raised normal top pixels",roles)
    s.to_csv(folder/"rank_trace.csv",index=False)
    r=pd.DataFrame(regions)
    r.to_csv(folder/"region_trace.csv",index=False)
    for k in ("A","C"):
        delta=r.assign(delta=r[k]-r.B).groupby("defect").delta.agg(["mean","size"]).sort_values("mean")
        print(k,delta.to_string())
    print(s[s.group=="logical_anomalies"].nlargest(4,"A_rank_delta")[["image","A_rank_delta"]])


if __name__=="__main__":
    for category in ("splicing_connectors","screw_bag"):
        run(category)
