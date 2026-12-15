"""Normal-only, leave-one-component-out spatial recovery. No model or test data."""
import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import yaml

from context_prediction.e4_normal_alignment_probe import connector_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mvtec_loco_segmentations"
CATEGORIES = ("breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors")
SIDE = 128
K = 16
SEED = 42
GRID = (SIDE, SIDE)


@dataclass
class Scene:
    name: str
    frame: np.ndarray
    outline: np.ndarray
    ids: list
    points: list
    features: np.ndarray


def labels(path):
    with Image.open(path) as image:
        return np.array(image)


def components(mask):
    _, ids, stats, centers = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    keep = np.flatnonzero(stats[1:, 4] >= mask.size * .001) + 1
    return ids, keep, centers[keep] + .5


def anchors(mask, connector):
    # A carrier's outer hull omits interior silhouette holes. Never feed the
    # removed component's original contour or its bounding box to retrieval.
    _, _, centers = components(mask)
    outline = np.zeros(mask.shape, np.uint8)
    contours = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:2 if connector else 1]:
        cv2.fillConvexPoly(outline, cv2.convexHull(contour), 1)
    if connector and len(centers) == 2:
        pair = [{"center": p} for p in sorted(centers, key=lambda v: v[0])]
        canonical = [{"center": np.array([x, 256.])} for x in (100., 412.)]
        transform = connector_transform(pair, canonical)
        if transform is None:
            raise ValueError("Degenerate connector pair")
        frame = transform[0]
    else:
        if connector:
            return None, None
        x, y, w, h = cv2.boundingRect(outline)
        if min(w, h) < 1:
            return None, None
        frame = np.array([[512/w, 0, -512*x/w], [0, 512/h, -512*y/h]])
    frame[:, 2] *= SIDE / 512
    return np.vstack([frame, [0., 0., 1.]]), cv2.resize(outline, GRID, interpolation=cv2.INTER_NEAREST)


def scene(name, lab, roles, connector):
    if lab.shape != (512, 512):
        raise ValueError(f"Unexpected grid in {name}")
    frame, outline = anchors(lab == roles, connector)
    if frame is None:
        return None
    rasters, points, features = [], [], []
    for role in range(roles):
        mask = lab == role
        ids, keep, centers = components(mask)
        lookup = np.zeros(ids.max()+1, np.int32)
        lookup[keep] = np.arange(1, len(keep)+1)
        compact = lookup[ids]
        raster = cv2.resize(compact.astype("uint16"), GRID, interpolation=cv2.INTER_NEAREST)
        rasters.append(raster)
        points.append((centers * SIDE/512) @ frame[:2, :2].T + frame[:2, 2])
        grid = cv2.resize(mask.astype("float32"), (4, 4), interpolation=cv2.INTER_AREA)
        features.append([np.log1p(len(keep)), np.sqrt(mask.mean()), *grid.ravel()])
    return Scene(name, frame, outline, rasters, points, np.array(features))


def candidates(query, role, bank, features, scale):
    # Known training intervention: one connected component of a known role
    # was removed. No original coordinate, size or image identity is supplied.
    observed = query.points[role]
    others = np.arange(len(query.ids)) != role
    if others.any():
        delta = np.abs(features[:, others] - query.features[others]) / scale[others]
        context = .5 * (delta[:, :, :2].mean((1, 2)) + delta[:, :, 2:].mean((1, 2)))
    else:
        context = np.zeros(len(bank))
    costs = []
    for i, ref in enumerate(bank):
        points = ref.points[role]
        if len(points) != len(observed) + 1:
            continue
        match = 0.
        remaining = 0
        if len(observed):
            distances = cdist(observed, points)
            rows, cols = linear_sum_assignment(distances)
            match = distances[rows, cols].mean() / SIDE
            remaining = len(points) * (len(points)-1) // 2 - cols.sum()
        frame_gap = np.abs(ref.frame[:2] - query.frame[:2]) / [1., 1., SIDE]
        cost = context[i] + match + frame_gap.mean()
        costs.append((float(cost), i, int(remaining + 1)))
    return sorted(costs)


def warp(mask, matrix):
    return cv2.warpAffine(mask.astype("uint8"), matrix, GRID, flags=cv2.INTER_NEAREST)


def iou(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def predict(query, role, bank, selected):
    aligned, raw, quality = [], [], []
    inverse = np.linalg.inv(query.frame)
    for _, idx, instance in selected:
        ref = bank[idx]
        matrix = (inverse @ ref.frame)[:2]
        original = ref.ids[role] == instance
        raw.append(original)
        aligned.append(warp(original, matrix))
        quality.append(iou(warp(ref.outline, matrix), query.outline))
    return np.stack(aligned).astype(bool), np.sum(raw, axis=0), np.mean(quality)


def agreement(stack):
    # Pairwise intersection by bit packing keeps memory bounded on CPU.
    packed = np.packbits(stack.reshape(len(stack), -1), axis=1)
    counts = stack.sum(axis=(1, 2))
    a, b = np.triu_indices(len(stack), k=1)
    overlap = BITCOUNT[packed[a] & packed[b]].sum(axis=1)
    return (overlap / np.maximum(1, counts[a] + counts[b] - overlap)).mean()


BITCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def metrics(votes, truth, budget):
    # Exact expected intersection at a tied boundary; no raster-order advantage.
    cutoff = np.partition(votes.ravel(), -budget)[-budget]
    higher = votes > cutoff
    tied = votes == cutoff
    share = (budget - higher.sum()) / tied.sum()
    hit = (truth & higher).sum() + share * (truth & tied).sum()
    return dict(iou=hit / (budget + truth.sum() - hit), recall=hit / truth.sum(),
                support=(votes > 0).mean(), covered=(truth & (votes > 0)).sum()/truth.sum())


def stable_component(binary, target):
    # Quality proxy only: is the component stable to a two-pixel change of boundary?
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    if target[0].any() or target[-1].any() or target[:, 0].any() or target[:, -1].any():
        return False
    eroded = cv2.erode(target.astype("uint8"), kernel)
    _, keep, _ = components(eroded)
    if len(keep) != 1:
        return False
    expanded = cv2.dilate(target.astype("uint8"), kernel, iterations=2)
    return not np.any(expanded & (binary & ~target))


def run_category(cat, out):
    folder = DATA / cat
    names = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"][:-2]
    roles = len(names)
    cable = cat == "splicing_connectors"
    train = sorted((folder / "train/good").glob("*.png"))
    validation = sorted((folder / "validation/good").glob("*.png"))
    bank, rows = [], []
    hashes = set()
    frequencies = np.zeros((roles, SIDE, SIDE), np.int32)
    areas = [[] for _ in names]
    for path in train:
        lab = labels(path)
        hashes.add(hashlib.sha256(lab).digest())
        ref = scene(path.stem, lab, roles, cable)
        if ref is None:
            continue
        bank.append(ref)
        for role, ids in enumerate(ref.ids):
            frequencies[role] += ids != 0
            areas[role].extend(np.bincount(ids.ravel())[1:].tolist())
    budgets = [max(1, round(np.median(values))) for values in areas]
    features = np.stack([ref.features for ref in bank])
    scale = np.maximum(features.std(0), .03)
    rng = np.random.default_rng(SEED)
    examples = out / cat
    examples.mkdir()
    for path in validation:
        lab = labels(path)
        if hashlib.sha256(lab).digest() in hashes:
            raise ValueError(f"Duplicate train/validation map: {path}")
        for role, name in enumerate(names):
            ids, kept, _ = components(lab == role)
            for instance in kept:
                target = ids == instance
                post = lab.copy()
                post[target] = roles + int(cable)
                query = scene(path.stem, post, roles, cable)
                key = f"{path.stem}_{role}_{instance}"
                row = dict(category=cat, image=path.stem, role=name, case=key,
                           train=len(train), bank=len(bank), budget=budgets[role])
                rows.append(row)
                if query is None:
                    row["status"] = "missing_anchor"
                    continue
                pool = candidates(query, role, bank, features, scale)
                row["available"] = len(pool)
                if len(pool) < K:
                    row["status"] = "insufficient_references"
                    continue
                selected = pool[:K]
                random_set = [pool[i] for i in rng.choice(len(pool), K, replace=False)]
                stack, raw, alignment = predict(query, role, bank, selected)
                votes = stack.sum(0)
                confidence = agreement(stack)
                random_votes = predict(query, role, bank, random_set)[0].sum(0)
                # Disjoint-reference sensitivity check: interleave by retrieval
                # rank so the two halves have similar reference quality.
                half_a, half_b = stack[::2], stack[1::2]
                freq = frequencies[role]
                # The deleted mask enters scoring only after prediction.
                truth = cv2.resize(target.astype("uint8"), GRID, interpolation=cv2.INTER_NEAREST).astype(bool)
                if not truth.any():
                    row["status"] = "empty_target"
                    continue
                positive = votes[votes > 0].astype(float)
                probs = positive / max(1, positive.sum())
                row.update(status="ok", agreement=confidence, alignment=alignment,
                           agreement_a=agreement(half_a), agreement_b=agreement(half_b),
                           iou_a=metrics(half_a.sum(0), truth, budgets[role])["iou"],
                           iou_b=metrics(half_b.sum(0), truth, budgets[role])["iou"],
                           concentration=np.log(budgets[role]) + (probs*np.log(probs)).sum() if len(probs) else -20.,
                           stable=int(stable_component(lab == role, target)), area=int(truth.sum()),
                           references=" ".join(bank[i].name for _, i, _ in selected),
                           random_references=" ".join(bank[i].name for _, i, _ in random_set))
                for method, field in (("conditional", votes), ("random", random_votes),
                                      ("frequency", freq), ("union", freq > 0), ("unaligned", raw)):
                    scores = metrics(field, truth, budgets[role])
                    row.update({f"{method}_{k}": v for k, v in scores.items()})
                row["majority_iou"] = iou(votes >= K/2, truth)
                row["union_full_iou"] = iou(freq > 0, truth)
                np.savez_compressed(examples / (key+".npz"), target=truth, votes=votes.astype("uint8"),
                                    post=cv2.resize(post, GRID, interpolation=cv2.INTER_NEAREST))
    table = pd.DataFrame(rows)
    table.to_csv(out / (cat+".csv"), index=False)
    print(cat, len(bank), len(validation), table.status.value_counts().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    for cat in CATEGORIES:
        run_category(cat, args.output)


if __name__ == "__main__":
    main()
