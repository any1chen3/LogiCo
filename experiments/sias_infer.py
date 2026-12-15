"""Frozen reconstruction with four paired SMD heads, reusing verified Q maps."""

import argparse
from copy import deepcopy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.evaluate import read_csv, one, source, replay
from experiments.sias_paired import ARMS, STEPS, SEED, PAIRS, LR, PREV, base, sha
from experiments.sias_probe import ROOT, DATA, CATEGORIES, labels
from utils.utils import setup_seed


def references(cat):
    records = read_csv(ROOT / "research/experiments.csv")
    result = {}
    for variant in ("A", "B", "Q"):
        row = one(records, protocol="epoch200", variant=variant, category=cat)
        _, folder, key = source("epoch200", variant, cat)
        values, digest = replay(folder, key, cat, int(row["images"]), False)
        if digest != row["maps_sha256"] or abs(values[0] - float(row["iauroc"])) > 1e-8:
            raise ValueError(variant)
        result[variant] = (folder / "maps", key)
    return result


def verify(folder):
    meta = json.loads((folder / "training.json").read_text())
    if (meta["seed"], meta["steps"], meta["pairs"], meta["lr"]) != (SEED, STEPS, PAIRS, LR):
        raise ValueError("Unexpected short training protocol")
    if (
        sha(folder / "schedule.csv") != meta["schedule"]
        or sha(PREV / "predictions.csv") != meta["predictions"]
    ):
        raise ValueError("Training records changed")
    for arm in ARMS:
        if sha(folder / (arm + ".pt")) != meta["arms"][arm]["sha256"]:
            raise ValueError(arm)
    return meta


@torch.no_grad()
def infer(cat, out):
    setup_seed(SEED)
    folder = out / cat
    meta = verify(folder)
    model, _, digest = base(cat)
    records = read_csv(ROOT / "research/experiments.csv")
    if digest != meta["source"] or any(
        digest != one(records, protocol="epoch200", variant=v, category=cat)["checkpoint_sha256"]
        for v in ("A", "B", "Q")
    ):
        raise ValueError(cat)
    heads = {"A": (model.SMD, model.SMD_mean, model.SMD_std)}
    for arm in ARMS:
        state = torch.load(folder / (arm + ".pt"), map_location="cpu", weights_only=True)
        head = deepcopy(model.SMD)
        head.load_state_dict(state["SMD"])
        heads[arm] = head, state["SMD_mean"], state["SMD_std"]
    refs = references(cat)
    cache = ROOT / "data/mvtec_loco_cached-dinov3_vitb16-[11]-8-512" / cat / "test"
    paths = sorted((DATA / cat / "test").glob("*/*.png"))
    if [p.relative_to(DATA / cat / "test") for p in paths] != sorted(
        p.relative_to(ROOT / "data/mvtec_loco" / cat / "test")
        for p in (ROOT / "data/mvtec_loco" / cat / "test").glob("*/*.png")
    ):
        raise ValueError(cat)
    errors = dict(A=0.0, B=0.0)
    drift = []
    field = None
    for start in range(0, len(paths), 2):
        batch = paths[start : start + 2]
        features = torch.stack(
            [
                torch.load(
                    cache / p.parent.name / (p.stem + ".pkl"), map_location="cpu", weights_only=True
                )
                for p in batch
            ]
        ).cuda()
        lab = torch.as_tensor(np.stack([labels(p) for p in batch]), device="cuda").float()
        small = model.resize_seg_map(lab, features.shape[-2:])
        context, hs = model.CRN(model.lookup(small, model.get_comp_prototypes(features, small)))
        crn = model.cal_anomaly_maps(features, context)
        srn = model.cal_anomaly_maps(features, model.SRN(features, hs[::-1]))
        x = model.get_one_hot_encoding(model.resize_seg_map(lab, model.SMD_size))

        def fuse(smd):
            heat = model.anomaly_map_fusion(crn, srn, smd, 512)
            return (
                F.interpolate(heat, size=256, mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            )

        outputs = {"B": fuse(None)}
        for name, (head, mu, sigma) in heads.items():
            model.SMD_mean, model.SMD_std = mu, sigma
            outputs[name] = fuse(head(x).sigmoid())
        for j, p in enumerate(batch):
            rel = Path(p.parent.name) / (p.stem + ".npz")
            ref = {}
            for name, (root, key) in refs.items():
                with np.load(root / rel) as a:
                    ref[name] = a[key]
            delta = {}
            for name in errors:
                diff = float(np.max(np.abs(outputs[name][j] - ref[name])))
                delta[name] = diff
                errors[name] = max(errors[name], diff)
                if not np.isfinite(diff):
                    raise ValueError((cat, rel, name, diff))
            q = ref["Q"]
            if max(delta.values()) > 0:
                if field is None:
                    sys.path.insert(0, str(ROOT / "context_prediction"))
                    from five_configuration_evidence import configuration_heat_builder

                    field = configuration_heat_builder(cat)
                q = field(p)
                np.testing.assert_array_equal(np.maximum(ref["B"], q), ref["Q"])
                drift.append(dict(image=str(rel), **delta))
                path = folder / "corrections" / rel
                path.parent.mkdir(exist_ok=True, parents=True)
                np.savez(path, A=outputs["A"][j], B=outputs["B"][j], Q=np.maximum(outputs["B"][j], q))
            for arm in ARMS:
                heat = outputs[arm][j]
                # Positive smoothing and resize preserve dominance over B.
                # Qarchive=max(B,q), hence max(heat,Qarchive)=max(heat,q).
                if (heat < outputs["B"][j]).any() or (ref["Q"] < ref["B"]).any():
                    raise ValueError(("B dominance", cat, arm, rel, float((heat - ref["B"]).min())))
                for variant, final in ((arm, heat), (arm + "_Q", np.maximum(heat, q))):
                    path = folder / variant / "maps" / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(path, final=final)
        if start % 100 == 0:
            print(cat, start, len(paths), errors, flush=True)
    with (folder / "inference.json").open("x") as f:
        json.dump(
            dict(
                training=sha(folder / "training.json"), images=len(paths), max_error=errors, drift=drift
            ),
            f,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for category in CATEGORIES:
        if not (args.out / category / "inference.json").exists():
            infer(category, args.out)
