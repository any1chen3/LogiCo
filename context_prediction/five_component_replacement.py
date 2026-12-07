"""Real-test output-map fusion of frozen CRN/SRN with context-selected component matches."""
import csv
import json
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import yaml

from five_array_preflight import ROOT, DATA, extract, describe

sys.path.insert(0, str(ROOT / "saved_results/component_50ep_20261201"))
from run import score, compute_imagewise_log_metrics

OUT = ROOT / "saved_results/five_component_replacement"


def component_map(query, bank, descriptions, kernel):
    features = describe(query)
    heat = np.zeros((256, 256), np.float32)
    for role, pts in enumerate(query[:-1]):
        other = np.arange(len(query)) != role
        distances = ((descriptions[:, other]-features[other])**2).sum((1, 2))
        refs = np.argsort(distances, kind="stable")[:7]
        field = np.zeros_like(heat)
        for i in refs:
            ref = bank[i][role]
            dist = cdist(ref, pts)
            rows, cols = linear_sum_assignment(dist)
            ref_cost = np.full(len(ref), 1.)
            obs_cost = np.full(len(pts), 1.)
            ref_cost[rows] = obs_cost[cols] = np.minimum(dist[rows, cols]/.15, 1)
            impulses = np.zeros_like(heat)
            for xy, costs in ((ref, ref_cost), (pts, obs_cost)):
                x,y = np.clip(np.rint(xy*255).astype(int),0,255).T
                np.maximum.at(impulses,(y,x),costs)
            field += cv2.sepFilter2D(impulses,-1,kernel,kernel,borderType=cv2.BORDER_CONSTANT)
        np.maximum(heat,field/len(refs),out=heat)
    return heat


def evaluate(cat):
    folder = OUT / cat
    folder.mkdir(exist_ok=True, parents=True)
    roles = len(yaml.safe_load((ROOT/f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"])
    def arrays(path):
        return extract(path, roles)
    bank = [arrays(p) for p in sorted((DATA/cat/"train/good").glob("*.png"))]
    desc = np.stack([describe(a) for a in bank])
    kernel = cv2.getGaussianKernel(31,5,cv2.CV_32F)
    kernel /= kernel.max()
    def heat(path):
        return component_map(arrays(path),bank,desc,kernel)
    # Same raw units as a normal-tail z-score, using validation images only.
    normal = np.stack([heat(p) for p in sorted((DATA/cat/"validation/good").glob("*.png"))])
    tail = normal[normal>=np.quantile(normal,.8)]
    mean, std = float(tail.mean()), float(tail.std())
    assert std > 0
    peak_cut = np.quantile(normal.max((1,2)),.95)
    base = ROOT/"saved_results"/("breakfast_ab" if cat=="breakfast_box" else "ab_"+cat)
    with (base/"scores.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    scores = {k:[] for k in ("A","B","component")}
    alarms = []
    for r in rows:
        path = ROOT / r["image_path"]
        field = heat(DATA/cat/"test"/path.parent.name/path.name)
        if path.parent.name=="good":
            alarms.append(field.max()>peak_cut)
        with np.load(r["map_path"]) as maps:
            merged = np.maximum(maps["B"],(field-mean)/std)
            for key, values in (("A",maps["A"]),("B",maps["B"]),("component",merged)):
                flat = values.ravel()
                n = int(flat.size*.005)
                scores[key].append(float(np.partition(flat,-n)[-n:].mean(dtype=np.float64)))
        dest = folder/"maps"/path.parent.name
        dest.mkdir(exist_ok=True,parents=True)
        np.savez(dest/(path.stem+".npz"),component=merged)
    results = {}
    old = json.loads((base/"spro_results.json").read_text())["variants"]
    for k, vals in scores.items():
        metrics = compute_imagewise_log_metrics(vals,[int(r["label"]) for r in rows],[r["image_path"] for r in rows])
        if k=="component":
            metrics.update(score(cat,rows,folder,k))
        else:
            metrics.update(logical_auc=old[k]["logical_au_spro"],structural_auc=old[k]["structural_au_spro"])
        results[k]=metrics
    results["normal_component_alarm_fraction"]=float(np.mean(alarms))
    (folder/"results.json").write_text(json.dumps(results,indent=2))
    print(cat,results["component"],flush=True)


if __name__=="__main__":
    for path in sorted(DATA.iterdir()):
        if path.is_dir() and not (OUT/path.name/"results.json").exists():
            evaluate(path.name)
