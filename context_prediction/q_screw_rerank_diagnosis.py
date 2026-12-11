"""Paired screw-bag Q replay. Keep the original target-ranked calibration fixed."""
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml

from five_configuration_evidence import DATA, OUT, ROOT, representation


def main():
    cat = "screw_bag"
    data = DATA / cat
    roles = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"]
    train = sorted((data / "train/good").glob("*.png"))
    bank = [representation(path, len(roles)) for path in train]
    features, masks = map(np.stack, zip(*bank))
    scale = np.maximum(features.std(0), .03)

    def measure(path):
        feat, mask = representation(path, len(roles))
        diff = abs(features - feat) / scale
        dist = (diff[:, :, :3].mean(2) + diff[:, :, 3:].mean(2)) / 2
        amps, fields, details = [], [], []
        for r, role in enumerate(roles[:-1]):
            context = dist[:, np.arange(len(mask)) != r].mean(1)
            pool = np.argsort(context, kind="stable")[:32]
            c = pool[:3]
            t = pool[np.argsort(dist[pool, r], kind="stable")[:3]]
            a = [dist[s, r].mean() for s in (c, t)]
            amps.append(a)
            pair = []
            for s in (c, t):
                field = cv2.GaussianBlur(abs(mask[r] - masks[s, r].mean(0)), (0, 0), 1.25)
                pair.append(field / max(.05, field.max()))
            fields.append(pair)
            dispersion = features[pool, r].std(0) / scale[r]
            details.append(dict(role=role, dC=a[0], dT=a[1], delta=a[0]-a[1],
                                dispersion=(dispersion[:3].mean()+dispersion[3:].mean())/2,
                                C=" ".join(train[i].stem for i in c),
                                T=" ".join(train[i].stem for i in t)))
        return np.array(amps), np.array(fields), details

    validation = sorted((data / "validation/good").glob("*.png"))
    cal = [measure(path) for path in validation]
    original = np.stack([a[:, 1] for a, _, _ in cal])
    center = np.median(original, axis=0)
    spread = np.maximum(np.quantile(original, .95, axis=0) - center, .10)
    dispersion = np.array([[row["dispersion"] for row in details] for _, _, details in cal])
    deltas = np.array([[row["delta"] for row in details] for _, _, details in cal])
    split = np.median(dispersion, axis=0)
    rows = []
    for path in sorted((data / "test").glob("*/*.png")):
        group = path.parent.name
        amps, fields, details = measure(path)
        heat = (np.maximum(0, (amps-center[:, None])/spread[:, None])[:, :, None, None]*fields).max(0)
        with np.load(ROOT / f"saved_results/ab_screw_bag/maps/{group}/{path.stem}.npz") as base:
            merged = [np.maximum(base["B"], cv2.resize(h.astype("float32"), (256, 256))) for h in heat]
        with np.load(OUT / cat / f"configuration/maps/{group}/{path.stem}.npz") as saved:
            np.testing.assert_array_equal(merged[1], saved["configuration"])
        k = int(merged[0].size * .005)
        scores = [np.partition(h.ravel(), -k)[-k:].mean(dtype=np.float64) for h in merged]
        for r, row in enumerate(details):
            low = row["dispersion"] <= split[r]
            matched = deltas[(dispersion[:, r] <= split[r]) == low, r]
            rows.append(dict(group=group, image=path.stem, **row, low_dispersion=int(low),
                             normal_q95=np.quantile(matched, .95), normal_max=matched.max(),
                             score_C=scores[0], score_T=scores[1]))
    out = OUT / cat / "q_rerank_paired.csv"
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
