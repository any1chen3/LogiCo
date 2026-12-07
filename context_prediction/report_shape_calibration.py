"""Rebuild the local ablation ledger from all completed five-class runs."""
import json
from pathlib import Path

import pandas as pd
import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "saved_results/five_component_replacement"
OUT = ROOT / "saved_results/five_shape_calibration"


def main():
    rows = []
    for previous in sorted(OLD.glob("*/results.json")):
        cat = previous.parent.name
        old = json.loads(previous.read_text())
        variants = {k:old[k] for k in ("A","B","component")}
        for p in (OUT/cat).glob("*/result.json"):
            variants[p.parent.name] = json.loads(p.read_text())
        for k,m in variants.items():
            rows.append(dict(category=cat,variant=k,mean_iauroc=100*m["mean-iAUC"],
                             logical_spro=100*m["logical_auc"],structural_spro=100*m["structural_auc"]))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"by_category.csv",index=False)
    complete = table.groupby("variant").filter(lambda group:len(group)==5)
    avg = complete.groupby("variant")[["mean_iauroc","logical_spro","structural_spro"]].mean()
    avg["detection_gap_pp"]=avg.mean_iauroc-avg.loc["A","mean_iauroc"]
    avg["logical_gap_pp"]=avg.logical_spro-avg.loc["B","logical_spro"]
    avg.to_csv(OUT/"ledger.csv")
    print(avg.round(3))


def trace():
    rows = []
    for run in sorted(OUT.glob("*/*/result.json")):
        cat, variant = run.parent.parent.name, run.parent.name
        base = ROOT/"saved_results"/("breakfast_ab" if cat=="breakfast_box" else "ab_"+cat)
        for p in (run.parent/"maps").glob("*/*.npz"):
            group = p.parent.name
            with np.load(p) as new, np.load(base/"maps"/group/p.name) as old:
                m, b = new[variant].ravel(), old["B"].ravel()
                k = int(.005*m.size)
                top = np.argpartition(m,-k)[-k:]
                old_score = np.partition(b,-k)[-k:].mean(dtype=np.float64)
                rows.append(dict(category=cat,variant=variant,group=group,image=p.stem,
                                 top_raised=np.mean(m[top]>b[top]),
                                 lift=m[top].mean(dtype=np.float64)-old_score))
    data = pd.DataFrame(rows)
    data.to_csv(OUT/"image_trace.csv",index=False)
    data.groupby(["category","variant","group"])[["top_raised","lift"]].median().to_csv(OUT/"median_trace.csv")


def defect_trace():
    regions = []
    for cat in ("screw_bag","splicing_connectors"):
        source = ROOT/"data/mvtec_loco"/cat
        specs = {r["pixel_value"]:r for r in json.loads((source/"defects_config.json").read_text())}
        for result in (OUT/cat).glob("*/result.json"):
            variant = result.parent.name
            threshold = json.loads(result.read_text())["threshold"]
            for p in (result.parent/"maps/logical_anomalies").glob("*.npz"):
                with np.load(p) as z:
                    heat = z[variant]
                for g in (source/"ground_truth/logical_anomalies"/p.stem).glob("*.png"):
                    labels = np.asarray(Image.open(g))
                    spec = specs[int(labels.max())]
                    mask = labels>0
                    area = mask.sum()
                    limit = spec["saturation_threshold"]
                    denom = int(limit*area) if spec["relative_saturation"] else min(area,limit)
                    if denom:
                        hits = np.count_nonzero(cv2.resize(heat,labels.shape[::-1])[mask]>=threshold)
                        regions.append(dict(category=cat,variant=variant,image=p.stem,
                                            defect=spec["defect_name"],spro=min(hits/denom,1)))
    pd.DataFrame(regions).to_csv(OUT/"defect_trace.csv",index=False)


if __name__=="__main__":
    main()
    trace()
    defect_trace()
