"""Audit paired training schedules and the detection effects of adding Q."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.evaluate import CATEGORIES, ROOT, source
from experiments.sias_paired import PREV, SEED, ARMS, schedule


def calibration(root):
    table = pd.read_csv(ROOT / "research/checkpoints.csv")
    rows = []
    for r in table.query("protocol=='epoch200' and supervision=='original'").itertuples():
        base = torch.load(ROOT / r.checkpoint, map_location="cpu", mmap=True, weights_only=True)
        arms = json.loads((root / r.category / "training.json").read_text())["arms"]
        arms["A"] = dict(mean=float(base["SMD_mean"]), std=float(base["SMD_std"]))
        for name, state in arms.items():
            rows.append(
                dict(
                    category=r.category,
                    arm=name,
                    mean=state["mean"],
                    std=state["std"],
                    std_ratio=state["std"] / arms["A"]["std"],
                )
            )
    return pd.DataFrame(rows)


def scores(root, dest):
    pred = pd.read_csv(PREV / "predictions.csv", dtype={"image": str})
    schedules, records, sensitivity = [], [], []
    for cat in CATEGORIES:
        folder = root / cat
        rows = pd.read_csv(folder / "schedule.csv", dtype={"image": str})
        frame = pred[(pred.category == cat) & (pred.split == "confirm")]
        pd.testing.assert_frame_equal(rows, schedule(frame))
        schedules.append(
            dict(
                category=cat,
                unique_edits=rows.case.nunique(),
                images=rows.image.nunique(),
                mean_exact=rows.S3.mean(),
                mean_abs_S3_S1=(rows.S3 - rows.S1).abs().mean(),
                mean_abs_S3_S2=(rows.S3 - rows.S2).abs().mean(),
            )
        )
        refs = {k: source("epoch200", k, cat)[1:] for k in ("A", "B", "Q")}
        for p in sorted((ROOT / "data/mvtec_loco" / cat / "test").glob("*/*.png")):
            rel = Path(p.parent.name) / (p.stem + ".npz")
            fix = folder / "corrections" / rel
            maps = {}
            for k, (src, key) in refs.items():
                with np.load(fix if fix.exists() else src / "maps" / rel) as z:
                    maps[k] = z[k if fix.exists() else key]
            for a in ARMS:
                for k in (a, a + "_Q"):
                    with np.load(folder / k / "maps" / rel) as z:
                        maps[k] = z["final"]
                np.testing.assert_array_equal(maps[a + "_Q"], np.maximum(maps[a], maps["Q"]))

            def readout(x):
                k = int(x.size * 0.005)
                return np.partition(x.ravel(), -k)[-k:].mean(dtype=np.float64)

            values = {k: readout(v) for k, v in maps.items()}
            records.append(dict(category=cat, group=p.parent.name, image=p.name, **values))
            for control in ARMS[:3]:
                row = dict(category=cat, control=control)
                for suffix in ("", "_Q"):
                    a, b = "S3" + suffix, control + suffix
                    row["map" + suffix] = np.abs(maps[a] - maps[b]).mean(dtype=np.float64)
                    row["score" + suffix] = abs(values[a] - values[b])
                sensitivity.append(row)
        print(cat, flush=True)
    changes = pd.DataFrame(sensitivity).groupby(["category", "control"]).mean()
    changes["map_retained"] = changes.map_Q / changes["map"]
    changes.to_csv(dest / "sensitivity.csv", mode="x")
    pd.DataFrame(schedules).to_csv(dest / "exposure.csv", index=False, mode="x")
    return pd.DataFrame(records)


def bootstrap(df):
    # Draw images separately within each product and group, sharing normals
    # across the logical and structural comparisons and all model variants.
    rng = np.random.default_rng(SEED)
    auc = {}
    variants = list(df.columns[3:])
    for cat, part in df.groupby("category"):
        values, weights = {}, {}
        for group, x in part.groupby("group"):
            values[group] = x[variants].to_numpy()
            n = len(x)
            counts = rng.multinomial(n, np.full(n, 1 / n), size=2000)
            weights[group] = np.vstack([np.ones(n), counts]) / n
        auc[cat] = {}
        for i, v in enumerate(variants):
            a = np.zeros(2001)
            for group in ("logical_anomalies", "structural_anomalies"):
                diff = values[group][:, i, None] - values["good"][None, :, i]
                wins = (diff > 0) + 0.5 * (diff == 0)
                a += 50 * ((weights[group] @ wins) * weights["good"]).sum(1)
            auc[cat][v] = a
    auc["macro"] = {v: np.mean([auc[c][v] for c in CATEGORIES], axis=0) for v in variants}
    rows = []
    for cat, s in auc.items():
        for suffix, base in [("", "A"), ("_Q", "Q")]:
            for control in ("U" + suffix, "S1" + suffix, "S2" + suffix, base):
                a = "S3" + suffix
                d = s[a] - s[control]
                lo, hi = np.quantile(d[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        category=cat,
                        variant=a,
                        control=control,
                        iauroc=s[a][0],
                        reference=s[control][0],
                        delta_pp=d[0],
                        lo=lo,
                        hi=hi,
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    dest = root / "audit"
    dest.mkdir()
    calibration(root).to_csv(dest / "calibration.csv", index=False, mode="x")
    data = scores(root, dest)
    data.to_csv(dest / "image_scores.csv", index=False, mode="x")
    table = bootstrap(data)
    table.to_csv(dest / "paired_iauroc.csv", index=False, mode="x")
    print(table[table.category == "macro"].to_string(index=False))
