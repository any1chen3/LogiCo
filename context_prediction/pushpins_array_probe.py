"""Geometry-only missing-instance probe on held-out normal segmentations."""
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mvtec_loco_segmentations/pushpins"
OUT = ROOT / "saved_results/pushpins_array_probe"


def extract(path):
    labels = np.array(Image.open(path))
    _, ids, stats, centers = cv2.connectedComponentsWithStats((labels == 0).astype("uint8"))
    keep = np.where(stats[1:, -1] >= labels.size * .001)[0] + 1
    contours, _ = cv2.findContours((labels == 1).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
    box = np.array(sorted(box, key=lambda p: p[0]))
    corners = np.vstack([box[:2][box[:2, 1].argsort()], box[2:][box[2:, 1].argsort()]])
    return centers[keep], corners, ids, keep


def transform(points, source, target):
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    rot = u @ vt
    return (points - source.mean(0)) @ rot * (s.sum() / (a*a).sum()) + target.mean(0)


def unmatched(points, visible, radius):
    distances = cdist(points, visible)
    cost = np.column_stack([distances, np.full((len(points), len(points)), radius)])
    rows, cols = linear_sum_assignment(cost)
    return points[rows[cols >= len(visible)]]


def candidates(references, visible, radius):
    clusters = []
    for points in references:
        missing = unmatched(points, visible, radius)
        centers = [np.mean(c, axis=0) for c in clusters]
        used = set()
        if centers and len(missing):
            distances = cdist(missing, centers)
            rows, cols = linear_sum_assignment(distances)
            for i, j in zip(rows, cols):
                if distances[i, j] < radius:
                    clusters[j].append(missing[i])
                    used.add(i)
        clusters.extend([[p] for i, p in enumerate(missing) if i not in used])
    hypotheses = []
    for cluster in clusters:
        center = np.mean(cluster, axis=0)
        clearance = np.linalg.norm(visible - center, axis=1).min() / radius
        dispersion = np.linalg.norm(cluster - center, axis=1).mean() / radius
        score = len(cluster) / len(references) * clearance / (1 + dispersion)
        hypotheses.append((center, score))
    return hypotheses


def main():
    rng = np.random.default_rng(42)
    train = sorted((DATA / "train/good").glob("*.png"))
    rng.shuffle(train)
    bank, calibration = train[60:], train[:60]
    tests = sorted((DATA / "validation/good").glob("*.png"))
    assert bank and len(calibration) == 60 and tests
    refs = [extract(p)[:2] for p in bank]
    modal = Counter(len(x) for x, _ in refs).most_common(1)[0][0]
    shapes = [x for x, _ in refs if len(x) == modal]
    aligned = [x[linear_sum_assignment(cdist(shapes[0], x))[1]] for x in shapes]
    template = np.median(aligned, axis=0)
    mutual = cdist(template, template)
    np.fill_diagonal(mutual, np.inf)
    radius = np.median(mutual.min(1)) * .55
    boxes = np.stack([box for _, box in refs])
    methods = ("template", "unaligned", "aligned")
    cuts = {}
    OUT.mkdir(exist_ok=True)
    rows = []
    for phase, paths in (("calibration", calibration), ("heldout", tests)):
        clean = {m: [] for m in methods}
        for path in paths:
            points, box, ids, component_ids = extract(path)
            ref_indices = np.argsort(((boxes-box)**2).sum((1, 2)))[:7]
            options = ([template], [refs[i][0] for i in ref_indices],
                       [transform(*refs[i], box) for i in ref_indices])
            order = rng.permutation(len(points))
            for k in ([0] if phase == "calibration" else [0, 1, 2]):
                visible = points[order[k:]]
                target_ids = set(component_ids[order[:k]])
                for method, references in zip(methods, options):
                    hypotheses = candidates(references, visible, radius)
                    if phase == "calibration":
                        clean[method].append(max((s for _, s in hypotheses), default=0))
                        continue
                    predictions = [p for p, s in hypotheses if s > cuts[method]]
                    hits = set()
                    for x, y in np.rint(predictions).astype(int).reshape(-1, 2):
                        if 0 <= y < ids.shape[0] and 0 <= x < ids.shape[1]:
                            hits.add(ids[y, x])
                    matched = len(hits & target_ids)
                    error = ""
                    if k and len(predictions) == k:
                        distances = cdist(predictions, points[order[:k]])
                        error = distances[linear_sum_assignment(distances)].mean()
                    rows.append(dict(image=path.name, method=method, deleted=k, predicted=len(predictions),
                                     hits=matched, joint=int(len(predictions)==k==matched), error_px=error))
        if phase == "calibration":
            cuts = {m: float(np.quantile(v, .95, method="higher")) for m, v in clean.items()}
    with (OUT / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("bank/cal/test", len(bank), len(calibration), len(tests), "radius", radius, "cuts", cuts)
    for method in methods:
        for k in (0, 1, 2):
            subset = [r for r in rows if r["method"] == method and r["deleted"] == k]
            print(method, k, "count/joint/hits", sum(r["predicted"]==k for r in subset),
                  sum(r["joint"] for r in subset), sum(r["hits"] for r in subset))


if __name__ == "__main__":
    main()
