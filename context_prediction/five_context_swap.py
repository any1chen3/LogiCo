"""Symmetric natural-coordinate swaps on disjoint pairs of normal images."""
import csv
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import yaml

from five_array_preflight import DATA, ROOT, describe, extract

OUT = ROOT / "saved_results/five_context_swap"


def reference_positions(query, role, bank, features):
    summary = describe(query)
    other = np.arange(len(query)) != role
    order = np.argsort(((features[:, other] - summary[other])**2).sum((1, 2)), kind="stable")
    refs = [i for i in order if len(bank[i][role])][:7]
    raw, shifted = [], []
    for i in refs:
        positions = bank[i][role]
        shared = other & (summary[:, 0] > 0) & (features[i, :, 0] > 0)
        delta = np.median(summary[shared, 1:] - features[i, shared, 1:], axis=0) if shared.any() else 0
        raw.append(positions)
        shifted.append(positions + delta)
    return np.concatenate(raw), np.concatenate(shifted)


def evaluate(category):
    names = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{category}.yaml").read_text())["prompts"]
    def load(split):
        paths = sorted((DATA/category/split/"good").glob("*.png"))
        return paths, [extract(p, len(names)) for p in paths]
    _, bank = load("train")
    paths, queries = load("validation")
    features = np.stack([describe(x) for x in bank])
    rng = np.random.default_rng(42)
    order = rng.permutation(len(paths))
    records = []
    for a, b in zip(order[::2], order[1::2]):
        for role, name in enumerate(names[:-1]):
            left, right = queries[a][role], queries[b][role]
            if not len(left) or len(left) != len(right):
                continue
            # Exchange corresponding instances, avoiding easy jumps between unrelated slots.
            ii, jj = linear_sum_assignment(cdist(left, right))
            idx = rng.integers(len(ii))
            coords = np.stack([left[ii[idx]], right[jj[idx]]])
            if np.array_equal(coords[0], coords[1]):
                continue
            refs_a = reference_positions(queries[a], role, bank, features)
            refs_b = reference_positions(queries[b], role, bank, features)
            row = dict(a=paths[a].name, b=paths[b].name, role=name,
                       displacement=float(np.linalg.norm(coords[0]-coords[1])))
            for method, pa, pb in zip(("context", "translated"), refs_a, refs_b):
                da = cdist(coords, pa).min(1)
                db = cdist(coords, pb).min(1)
                # Sum of swapped distances minus sum of observed distances.
                margin = (da[1]-da[0]) + (db[0]-db[1])
                row[method] = .5 if abs(margin)<1e-10 else float(margin>0)
            records.append(row)
    with (OUT/f"{category}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    pairs = sorted({r["a"] for r in records})
    result = dict(pairs=len(pairs), swaps=len(records))
    for method in ("context","translated"):
        rates = np.array([np.mean([r[method] for r in records if r["a"]==p]) for p in pairs])
        boots = np.random.default_rng(7).choice(rates, (5000,len(rates))).mean(axis=1)
        result[method] = [rates.mean(), *np.quantile(boots,[.025,.975])]
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    results = {p.name:evaluate(p.name) for p in sorted(DATA.iterdir()) if p.is_dir()}
    (OUT/"summary.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results))
