"""Locate false positives in the model's semantic segmentation, not ground-truth roles."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from experiments.sias_fusion import ROOT, RUN, DefectsConfig, read_maps, source


def main(out):
    cv2.setNumThreads(1)
    t = pd.read_csv(out / "thresholds.csv")
    controls = pd.read_csv(out / "controls.csv")
    cases = pd.read_csv(out / "false_positives.csv")
    joined = cases.merge(controls, on=["category", "kind", "image", "origin"], validate="1:1")
    rows = []
    for cat, kind in (
        ("splicing_connectors", "logical"),
        ("pushpins", "structural"),
        ("screw_bag", "logical"),
    ):
        data = ROOT / "data/mvtec_loco" / cat
        prompts = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())[
            "prompts"
        ]
        conf = DefectsConfig.create_from_list(json.loads((data / "defects_config.json").read_text()))
        refs = {a: source("epoch200", a, cat)[1:] for a in ("A", "Q")}
        threshold = np.float32(
            t[(t.category == cat) & (t.kind == kind) & (t.fpr == 0.01)].threshold_Q.item()
        )
        for record in joined[(joined.category == cat) & (joined.kind == kind)].itertuples():
            group = "good" if record.origin == "good" else kind + "_anomalies"
            p = data / "test" / group / record.image
            rel = Path(group) / (p.stem + ".npz")
            fix = RUN / cat / "corrections" / rel
            maps = {}
            for k, (root, key) in refs.items():
                with np.load(fix if fix.exists() else root / "maps" / rel) as z:
                    maps[k] = z[k if fix.exists() else key]
            with np.load(RUN / cat / "S3_Q/maps" / rel) as z:
                maps["S3_Q"] = z["final"]
            gt, base = read_maps([str(p)], [maps["Q"]], cat, conf)
            q = base[0].np_array
            with Image.open(
                ROOT / "data/mvtec_loco_segmentations" / cat / "test" / group / record.image
            ) as im:
                labels = cv2.resize(np.array(im), q.shape[::-1], interpolation=cv2.INTER_NEAREST)
            neg = ~gt[0].get_or_over_channels() if gt[0] is not None else np.ones(q.shape, bool)

            def counts(mask):
                return np.bincount(labels[mask], minlength=len(prompts))

            by_role = dict(negative=counts(neg))
            for arm, k in (("A_Q", "A"), ("S3_Q", "S3_Q")):
                heat = cv2.resize(np.maximum(maps[k], maps["Q"]), q.shape[::-1])
                by_role[arm] = counts(neg & (q <= threshold) & (heat > threshold))
                if by_role[arm].sum() != getattr(record, arm):
                    raise ValueError((p, arm))
            if len(by_role["negative"]) != len(prompts):
                raise ValueError(p)
            for i, name in enumerate(prompts):
                rows.append(
                    dict(
                        category=cat,
                        kind=kind,
                        origin=record.origin,
                        image=record.image,
                        defects=record.defects,
                        role=name,
                        **{k: v[i] for k, v in by_role.items()},
                    )
                )
    pd.DataFrame(rows).to_csv(out / "roles.csv", index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
