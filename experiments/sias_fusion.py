"""Read-only attribution on archived SIAS maps, with GT only for diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.evaluate import CATEGORIES, ROOT, source
from utils.spro.spro import DefectsConfig, read_maps

RUN = ROOT / "saved_results/sias_paired_20261215"
ARMS = ("Q", "S3_Q")
GROUPS = ("logical_anomalies", "structural_anomalies")
N = 1000
FPRS = np.r_[(np.arange(N) + 0.5) * 0.05 / N, 0.001, 0.01, 0.05]


def thresholds(good, outside):
    # Empirical thresholds for the pooled negative pixels. At most floor(n*fpr)
    # scores strictly above the threshold, including when scores tie.
    size = sum(len(x) for x in good + outside)
    ranks = np.floor(size * FPRS).astype(int)
    pool = np.concatenate(good + outside)
    k = ranks.max() + 1
    pool.partition(-k)
    tail = np.sort(pool[-k:])[::-1]
    return tail[ranks]


def above(sorted_values, t):
    return len(sorted_values) - np.searchsorted(sorted_values, t, side="right")


def decompose(v):
    # Scores in order: Q, changed positive pixels only, then changing only
    # good-image or anomaly-image negatives as well, then the actual S3+Q.
    q, pos, g, a, full = v
    good = ((g - pos) + (full - a)) / 2
    outside = ((a - pos) + (full - g)) / 2
    return np.array([q, full, pos - q, good, outside, full - q])


def channel_auc(pair, saturation, t):
    q, full = pair
    y = np.stack([above(q, t[0]), *(above(full, z) for z in t)])
    return np.minimum(1.0, y / saturation) * 100


def load(cat, scores, official):
    data = ROOT / "data/mvtec_loco" / cat
    config = DefectsConfig.create_from_list(json.loads((data / "defects_config.json").read_text()))
    src, key = source("epoch200", "Q", cat)[1:]
    digests = [hashlib.sha256(), hashlib.sha256()]
    images = []
    for p in sorted((data / "test").glob("*/*.png")):
        group = p.parent.name
        rel = Path(group) / (p.stem + ".npz")
        fix = RUN / cat / "corrections" / rel
        with np.load(fix if fix.exists() else src / "maps" / rel) as z:
            q = z["Q" if fix.exists() else key]
        with np.load(RUN / cat / "S3_Q/maps" / rel) as z:
            full = z["final"]
        if not np.all(full >= q):
            raise ValueError(rel)
        item = dict(category=cat, group=group, image=p.name)
        for arm, h, d in zip(ARMS, (q, full), digests):
            d.update(f"{group}/{p.name}:{h.dtype}".encode())
            d.update(h.tobytes())
            k = int(h.size * 0.005)
            item[arm] = np.partition(h.ravel(), -k)[-k:].mean(dtype=np.float64)
            np.testing.assert_allclose(
                item[arm], scores.loc[(cat, group, p.name), arm], rtol=0, atol=1e-10
            )
        gt, pred = read_maps([str(p)], [q], cat, config)
        maps = (pred[0].np_array, cv2.resize(full, pred[0].np_array.shape[::-1]))
        channels = []
        if gt[0] is not None:
            mask = ~gt[0].get_or_over_channels()
            neg = [np.sort(m[mask]) for m in maps]
            for channel in gt[0].channels:
                pos = [np.sort(m[channel.bool_array]) for m in maps]
                channels.append((channel.defect_config.defect_name, channel.get_saturation_area(), pos))
        else:
            neg = [np.sort(m.ravel()) for m in maps]
        item["defects"] = "|".join(sorted(set(c[0] for c in channels)))
        images.append((item, neg, channels))
    for arm, d in zip(ARMS, digests):
        if d.hexdigest() != official.loc[(cat, arm), "maps_sha256"]:
            raise ValueError((cat, arm, "map hash"))
    return images


def summarize(cat, images, group, official, tables):
    good = [r for r in images if r[0]["group"] == "good"]
    anomalies = [r for r in images if r[0]["group"] == group]
    t = np.stack(
        [
            thresholds([r[1][i] for r in good], [r[1][j] for r in anomalies])
            for i, j in [(0, 0), (1, 0), (0, 1), (1, 1)]
        ]
    )
    key = dict(category=cat, kind=group.split("_")[0])
    names = ("Q", "S3_Q", "positive_gain", "good_effect", "outside_effect", "delta")
    curves = []
    for item, _, channels in anomalies:
        for i, (defect, sat, pos) in enumerate(channels):
            y = channel_auc(pos, sat, t)
            curves.append(y)
            v = decompose(y[:, :N].mean(1))
            tables["regions"].append(
                dict(
                    **key,
                    image=item["image"],
                    channel=i,
                    defect=defect,
                    **dict(zip(names, v)),
                    q_at_1=y[0, N + 1],
                    full_at_1=y[4, N + 1],
                )
            )
    curves = np.mean(curves, axis=0)
    d = decompose(curves[:, :N].mean(1))
    actual = [official.loc[(cat, a), key["kind"]] for a in ARMS]
    np.testing.assert_allclose(d[2:5].sum(), d[-1], atol=1e-9)
    if d[2] < -1e-8 or max(d[3:5]) > 1e-8:
        raise ValueError(("non-monotone", cat, group, d))
    tables["decomposition"].append(
        dict(
            **key,
            **dict(zip(names, d)),
            official_Q=actual[0],
            official_S3_Q=actual[1],
            official_delta=actual[1] - actual[0],
            residual=d[-1] - (actual[1] - actual[0]),
        )
    )
    for j in range(N, len(FPRS)):
        old, new = t[0, j], t[3, j]
        row = dict(
            **key,
            fpr=FPRS[j],
            threshold_Q=old,
            threshold_S3_Q=new,
            **dict(zip(names, decompose(curves[:, j]))),
        )
        counts = np.zeros(3)
        for label, subset in (("good", good), ("outside", anomalies)):
            fp = np.array([[above(a, old), above(b, old), above(b, new)] for _, (a, b), _ in subset])
            counts += fp.sum(0)
            n = sum(len(r[1][0]) for r in subset)
            for suffix, val in zip(("Q", "S3_at_Q", "S3_Q"), fp.sum(0)):
                row[label + "_" + suffix] = 100 * val / n
            if j == N + 1:
                for (item, neg, _), v in zip(subset, fp):
                    tables["false_positives"].append(
                        dict(
                            **key,
                            image=item["image"],
                            origin=label,
                            defects=item["defects"],
                            negative_pixels=len(neg[0]),
                            fp_Q=v[0],
                            fp_S3_at_Q=v[1],
                            fp_S3_Q=v[2],
                            added_at_Q=v[1] - v[0],
                        )
                    )
        total = sum(len(r[1][0]) for r in good + anomalies)
        if max(counts[0], counts[2]) > np.floor(total * FPRS[j]):
            raise ValueError("FPR exceeded")
        row.update(zip(("actual_Q", "S3_at_Q", "actual_S3_Q"), 100 * counts / total))
        tables["thresholds"].append(row)

    normals = np.array([[r[0][a] for r in good] for a in ARMS])
    for item, _, _ in anomalies:
        x = np.array([item[a] for a in ARMS])
        w = (x[:, None] > normals) + 0.5 * (x[:, None] == normals)
        change = w[1] - w[0]
        tables["rank"].append(
            dict(
                **item,
                normal_count=len(good),
                wins_Q=w[0].sum(),
                wins_S3_Q=w[1].sum(),
                gained=change.clip(min=0).sum(),
                lost=-change.clip(max=0).sum(),
                net=change.sum(),
                iauroc_pp=50 * change.mean() / len(anomalies),
            )
        )


def analyze(cat, scores, official):
    tables = {k: [] for k in ("regions", "decomposition", "false_positives", "thresholds", "rank")}
    images = load(cat, scores, official)
    for group in GROUPS:
        summarize(cat, images, group, official, tables)
    diff = official.loc[(cat, "S3_Q"), "iauroc"] - official.loc[(cat, "Q"), "iauroc"]
    np.testing.assert_allclose(sum(r["iauroc_pp"] for r in tables["rank"]), diff, atol=1e-10)
    return tables


def main(out):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    scores = pd.read_csv(RUN / "audit/image_scores.csv").set_index(["category", "group", "image"])
    official = pd.read_csv(RUN / "results.csv").set_index(["category", "variant"])
    for i, cat in enumerate((*CATEGORIES[:1], *reversed(CATEGORIES[1:]))):
        tables = analyze(cat, scores, official)
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(
                out / (name + ".csv"), mode="a" if i else "x", index=False, header=not i
            )
        print(
            cat,
            [
                (r["kind"], round(r["delta"], 3), round(r["residual"], 4))
                for r in tables["decomposition"]
            ],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
