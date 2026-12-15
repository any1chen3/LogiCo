"""Build disjoint normal-only recovery examples with the phase-one retriever."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from experiments.sias_probe import (
    CATEGORIES, DATA, GRID, K, ROOT, SEED, agreement, candidates, components,
    labels, metrics, predict, scene, stable_component,
)


def descriptors(stack, budget):
    votes = stack.sum(0)
    area = stack.sum((1, 2))
    nonzero = votes[votes > 0].astype(float)
    probs = nonzero / max(1, nonzero.sum())
    return dict(agreement=agreement(stack), peak=votes.max()/len(stack),
                concentration=np.log(budget) + (probs*np.log(probs)).sum() if len(probs) else -20.,
                support=len(nonzero)/budget, majority=(votes >= len(stack)/2).sum()/budget,
                area_ratio=area.mean()/budget, area_std=area.std()/budget,
                top_mass=np.partition(votes.ravel(), -budget)[-budget:].mean()/len(stack))


def examples(path, lab, names, cable, bank, features, scale, budgets):
    for role, name in enumerate(names):
        ids, kept, _ = components(lab == role)
        for instance in kept:
            row = dict(image=path.stem, role=name, case=f"{path.stem}_{role}_{instance}")
            target = ids == instance
            post = lab.copy()
            post[target] = len(names) + int(cable)
            query = scene(path.stem, post, len(names), cable)
            if query is None:
                yield dict(row, status="missing_anchor")
                continue
            pool = candidates(query, role, bank, features, scale)
            if len(pool) < K:
                yield dict(row, status="insufficient_references")
                continue
            selected = pool[:K]
            budget = budgets[role]
            stack, raw, quality = predict(query, role, bank, selected)
            costs = np.array([cost for cost, _, _ in selected])
            visible = query.ids[role] > 0
            row.update(status="ok", references=" ".join(bank[i].name for _, i, _ in selected),
                       alignment=quality, available=len(pool), visible_count=len(query.points[role]),
                       visible_area=visible.sum()/budget, budget=budget, nearest=costs.min(),
                       mean_cost=costs.mean(), spread=costs.std(),
                       collision=stack[:, visible].sum()/max(1, stack.sum()),
                       warp_shift=np.abs(raw.astype(float)-stack.sum(0)).sum()/(budget*K))
            row.update(descriptors(stack, budget))
            for label, half in (("a", stack[::2]), ("b", stack[1::2])):
                row.update({label+"_"+k: v for k,v in descriptors(half, budget).items()})
            # Only scoring and post-hoc quality checks below this line use the deleted region.
            truth = cv2.resize(target.astype("uint8"), GRID, interpolation=cv2.INTER_NEAREST).astype(bool)
            if not truth.any():
                yield dict(row, status="empty_target")
                continue
            scores = metrics(stack.sum(0), truth, budget)
            row.update(iou=scores["iou"], recall=scores["recall"],
                       stable=int(stable_component(lab == role, target)),
                       iou_a=metrics(stack[::2].sum(0), truth, budget)["iou"],
                       iou_b=metrics(stack[1::2].sum(0), truth, budget)["iou"])
            yield row


def build(category, out):
    cv2.setNumThreads(1)
    folder = DATA / category
    names = yaml.safe_load((ROOT/f"configs/segmentations/mvtec_loco/{category}.yaml").read_text())["prompts"][:-2]
    cable = category == "splicing_connectors"
    paths = sorted((folder/"train/good").glob("*.png"))
    rng = np.random.default_rng(SEED)
    rng.shuffle(paths)
    left, right = round(.60*len(paths)), round(.85*len(paths))
    groups = dict(bank=paths[:left], fit=paths[left:right], confirm=paths[right:],
                  validation=sorted((folder/"validation/good").glob("*.png")))
    bank, manifest, records = [], [], []
    hashes = {}
    for split, group in groups.items():
        for path in sorted(group):
            lab = labels(path)
            digest = hashlib.sha256(lab).hexdigest()
            if hashes.setdefault(digest, split) != split:
                raise ValueError(f"Identical masks across splits: {path}")
            manifest.append(dict(category=category, split=split, image=path.stem, sha256=digest))
            if split == "bank":
                ref = scene(path.stem, lab, len(names), cable)
                if ref is not None:
                    bank.append(ref)
                continue
            for row in examples(path, lab, names, cable, bank, features, scale, budgets):
                records.append(dict(category=category, split=split, **row))
        if split == "bank":
            features = np.stack([ref.features for ref in bank])
            scale = np.maximum(features.std(0), .03)
            budgets = []
            for role in range(len(names)):
                areas = np.concatenate([np.bincount(ref.ids[role].ravel())[1:] for ref in bank])
                budgets.append(max(1, round(np.median(areas))))
        print(category, split, len(group), "images", len(records), "edits so far", flush=True)
    pd.DataFrame(manifest).to_csv(out/f"{category}_split.csv", index=False)
    pd.DataFrame(records).to_csv(out/f"{category}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(build, CATEGORIES, [args.output]*len(CATEGORIES)))
