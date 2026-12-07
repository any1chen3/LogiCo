"""Compare learned compartment occupancy with and without local registration."""
import csv
from collections import Counter

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from pushpins_array_probe import DATA, OUT, extract


def compartments(path):
    # Pin and exposed interior are both free space. Deleting a pin row does
    # not change this binary box-wall observation.
    labels = np.asarray(Image.open(path))
    _, _, stats, centers = cv2.connectedComponentsWithStats((labels != 1).astype("uint8"))
    h, w = labels.shape
    return np.array([c for (x, y, bw, bh, area), c in zip(stats[1:], centers[1:])
                     if 1000 < area < 20000 and x > 0 and y > 0 and x+bw < w and y+bh < h]).reshape(-1, 2)


def register(template, holes, radius):
    slots = template.copy()
    dist = cdist(slots, holes)
    a, b = linear_sum_assignment(dist)
    good = dist[a, b] < radius
    slots[a[good]] = holes[b[good]]
    return slots, int(good.sum())


def main():
    rng = np.random.default_rng(42)
    train = sorted((DATA / "train/good").glob("*.png"))
    rng.shuffle(train)
    cal, bank = train[:60], train[60:]
    test = sorted((DATA / "validation/good").glob("*.png"))
    holes = [compartments(p) for p in bank]
    n = Counter(map(len, holes)).most_common(1)[0][0]
    regular = [h for h in holes if len(h) == n]
    template = np.median([h[linear_sum_assignment(cdist(regular[0], h))[1]] for h in regular], axis=0)
    d = cdist(template, template)
    np.fill_diagonal(d, np.inf)
    radius = .5 * np.median(d.min(1))
    models = {}
    for name in ("fixed_slots", "registered_slots"):
        counts, offsets = [], [[] for _ in template]
        for p, h in zip(bank, holes):
            slots = template if name == "fixed_slots" else register(template, h, radius)[0]
            points = extract(p)[0]
            assignment = cdist(points, slots).argmin(1)
            counts.append(np.bincount(assignment, minlength=n))
            for xy, j in zip(points, assignment):
                offsets[j].append(xy-slots[j])
        models[name] = np.asarray(counts), np.array([np.median(o, axis=0) for o in offsets])
    # A third control estimates the total deficit before assigning it to slots.
    models["count_then_slot"] = models["fixed_slots"]
    rows, cuts = [], {}
    for phase, paths in (("cal", cal), ("test", test)):
        clean = {name: [] for name in models}
        for p in paths:
            pts, _, ids, keep = extract(p)
            order = rng.permutation(len(pts))
            local, found = register(template, compartments(p), radius)
            truth_slots = cdist(pts, local).argmin(1)
            for k in ([0] if phase == "cal" else [0, 1, 2]):
                visible = pts[order[k:]]
                for name, (counts, offsets) in models.items():
                    slots = local if name == "registered_slots" else template
                    assigned = cdist(visible, slots).argmin(1)
                    observed = np.bincount(assigned, minlength=n)
                    hypotheses = [(j, np.mean(counts[:, j] >= level))
                                  for j in range(n) for level in range(observed[j]+1, counts[:, j].max()+1)]
                    if phase == "cal":
                        if name == "count_then_slot":
                            clean[name].append(np.median(counts.sum(1))-len(visible))
                        else:
                            clean[name].append(max((v for _, v in hypotheses), default=0))
                        continue
                    pred = [j for j, score in hypotheses if score > cuts[name]]
                    if name == "count_then_slot":
                        deficit = int(np.median(counts.sum(1))-len(visible))
                        ranked = sorted(hypotheses, key=lambda item: -item[1])
                        pred = [j for j, _ in ranked[:deficit]] if deficit > max(0,cuts[name]) else []
                    xy = (slots+offsets)[pred]
                    x, y = np.rint(xy).astype(int).T
                    targets = order[:k]
                    hits = len(set(ids[y, x]) & set(keep[targets]))
                    correct_slots = Counter(cdist(xy, local).argmin(1)) == Counter(truth_slots[targets])
                    rows.append(dict(image=p.name, method=name, deleted=k, predicted=len(pred),
                                     count=int(len(pred)==k), cell=int(correct_slots),
                                     mask=int(len(pred)==hits==k), registered=found))
        if phase == "cal":
            cuts = {name:np.quantile(scores,.95,method="higher") for name,scores in clean.items()}
    OUT.mkdir(exist_ok=True)
    with (OUT / "compartment_cases.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("slots", n, "regular bank", len(regular), "thresholds", cuts)
    for name in models:
        for k in (0,1,2):
            group = [r for r in rows if r["method"]==name and r["deleted"]==k]
            print(name,k,len(group),[sum(r[key] for r in group) for key in ("count","cell","mask")],
                  "fully registered",sum(r["registered"]==n for r in group))


if __name__ == "__main__":
    main()
