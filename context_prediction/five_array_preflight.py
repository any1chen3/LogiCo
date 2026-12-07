"""Five-class normal-validation probe for count and conditional location evidence."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mvtec_loco_segmentations"
OUT = ROOT / "saved_results/five_array_preflight"


def extract(path, roles):
    labels = np.asarray(Image.open(path))
    arrays = []
    for role in range(roles):
        _, _, stats, centers = cv2.connectedComponentsWithStats((labels == role).astype("uint8"))
        keep = stats[1:, -1] >= labels.size * .001
        arrays.append(centers[1:][keep] / [labels.shape[1], labels.shape[0]])
    return arrays


def describe(arrays):
    return np.array([[np.log1p(len(x)), *(x.mean(0) if len(x) else [0., 0.])] for x in arrays])


def run(category):
    roles = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{category}.yaml").read_text())["prompts"]
    paths = sorted((DATA/category/"train/good").glob("*.png"))
    val = sorted((DATA/category/"validation/good").glob("*.png"))
    bank = [extract(p, len(roles)) for p in paths]
    features = np.stack([describe(x) for x in bank])
    # Equal bank size for a reference selector independent of query context.
    control = np.random.default_rng(17).choice(len(bank), 7, replace=False)
    rng = np.random.default_rng(42)
    records = []
    for p in val:
        arrays = extract(p, len(roles))
        for role, points in enumerate(arrays[:-1]):
            if not len(points):
                continue
            context = np.arange(len(roles)) != role
            distances = np.square(features[:, context] - describe(arrays)[context]).sum((1, 2))
            refs = np.argsort(distances, kind="stable")[:7]
            expected = np.array([len(bank[i][role]) for i in refs])
            counts = np.array([len(points), len(points)-1])
            losses = np.abs(expected[:, None] - counts).mean(0)
            i = rng.integers(len(points))
            original = points[i]
            # Swap one coordinate towards the opposite half without changing count.
            axis = rng.integers(2)
            moved = original.copy()
            moved[axis] = (moved[axis] + .5) % 1
            positions = np.concatenate([bank[j][role] for j in refs])
            loc = None
            if len(positions):
                old, new = [np.linalg.norm(positions-q, axis=1).min() for q in (original, moved)]
                loc = float(new > old) + .5 * (new == old)
            pooled = np.concatenate([bank[j][role] for j in control])
            baseline = None
            if len(pooled):
                raw = [np.linalg.norm(pooled-q, axis=1).min() for q in (original, moved)]
                baseline = float(raw[1] > raw[0]) + .5*(raw[1] == raw[0])
            records.append(dict(image=p.name, role=roles[role], count=len(points), control_win=baseline,
                                delete_win=float(losses[1]>losses[0])+.5*(losses[1]==losses[0]),
                                position_win=loc))
    with (OUT/f"{category}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    folder = ROOT/"saved_results"/("breakfast_ab" if category=="breakfast_box" else "ab_"+category)
    checkpoint = Path(json.loads((folder/"inference.json").read_text())["checkpoint"])
    assert checkpoint.exists() and (folder/"spro_results.json").exists()
    loc = [r["position_win"] for r in records if r["position_win"] is not None]
    return dict(category=category, train=len(paths), validation=len(val), pairs=len(records),
                delete_win=np.mean([r["delete_win"] for r in records]), position_pairs=len(loc),
                position_win=np.mean(loc), control_win=np.mean([r["control_win"] for r in records
                                                               if r["control_win"] is not None]),
                checkpoint=str(checkpoint))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    results = []
    for folder in sorted(DATA.iterdir()):
        if folder.is_dir():
            result = run(folder.name)
            results.append(result)
            print(result, flush=True)
    (OUT/"summary.json").write_text(json.dumps(results,indent=2))
