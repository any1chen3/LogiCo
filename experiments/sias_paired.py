"""Paired SMD-only adaptation from a frozen epoch-200 LogiCo. No test inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import sigmoid_focal_loss
import yaml

from experiments.sias_probe import CATEGORIES, ROOT, DATA, SEED, components, labels
from models import LogiCo
from utils.syn import build_occurrence_ranges
from utils.utils import setup_seed

PREV = ROOT / "saved_results/sias_reliability_20261215"
ARMS = ("U", "S1", "S2", "S3")
STEPS, PAIRS, LR = 32, 4, 1e-5
CONFIG = yaml.safe_load((ROOT / "configs/train/mvtec_loco.yaml").read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def base(cat):
    prompts = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())[
        "prompts"
    ]
    registry = pd.read_csv(ROOT / "research/checkpoints.csv")
    (row,) = registry.query(
        "protocol=='epoch200' and supervision=='original' and category==@cat"
    ).itertuples()
    path = ROOT / row.checkpoint
    if sha(path) != row.sha256:
        raise ValueError(path)
    model = LogiCo(
        torch.nn.Identity(), len(prompts), CONFIG["encoder_feat_dim"], device="cuda", **CONFIG["model"]
    )
    model.load_ckpt(path)
    model.eval().requires_grad_(False)
    return model, prompts, row.sha256


def schedule(frame):
    rng = np.random.default_rng(SEED)
    n = PAIRS * STEPS
    order = np.concatenate([rng.permutation(len(frame)) for _ in range(1 + n // len(frame))])
    rows = frame.iloc[order[:n]][["case", "role", "image", "full"]].reset_index(drop=True)
    rows["U"] = 0.0
    rows["S3"] = rows.pop("full")
    group = rows.groupby("role").S3
    rows["S1"] = group.transform("mean")
    rows["S2"] = group.transform(lambda s: rng.permutation(s))
    if not rows.S3.between(0, 1).all() or rows.S2.equals(rows.S3):
        raise ValueError("Invalid reliability control")
    for _, sub in rows.groupby("role"):
        np.testing.assert_array_equal(np.sort(sub.S2), np.sort(sub.S3))
        np.testing.assert_allclose(sub.S1, sub.S3.mean())
    rows["step"] = np.arange(n) // PAIRS + 1
    return rows


def prepare(cat, prompts, folder):
    data = pd.read_csv(PREV / "predictions.csv", dtype={"image": str})
    rows = schedule(data[(data.category == cat) & (data.split == "confirm")])
    split = pd.read_csv(PREV / f"{cat}_split.csv", dtype={"image": str})
    folder_train = DATA / cat / "train/good"
    hashes = split[split.split == "confirm"].set_index("image").sha256
    support = build_occurrence_ranges(sorted(folder_train.glob("*.png")), 512)
    tensors = []
    for r in rows.itertuples():
        image, role, idx = r.case.split("_")
        role = int(role)
        normal = labels(folder_train / (image + ".png"))
        if (
            image != r.image
            or hashlib.sha256(normal).hexdigest() != hashes[image]
            or prompts[role] != r.role
        ):
            raise ValueError(r.case)
        ids, kept, _ = components(normal == role)
        exact = ids == int(idx)
        altered = normal.copy()
        altered[exact] = len(prompts) - 2 + int(cat == "splicing_connectors")
        union = support[role]
        if int(idx) not in kept or (exact & ~union).any() or not exact[::2, ::2].any():
            raise ValueError(r.case)
        tensors.append(np.stack([a[::2, ::2] for a in (altered, normal, union, exact)]))
    rows.to_csv(folder / "schedule.csv", index=False)
    return rows, torch.as_tensor(np.stack(tensors), device="cuda", dtype=torch.float32)


def paired_loss(pred, union, exact, w):
    def cost(mask):
        return (5 * sigmoid_focal_loss(pred, mask) + (pred.sigmoid() - mask).abs()).mean((1, 2))

    return ((1 - w) * cost(union) + w * cost(exact)).mean()


@torch.no_grad()
def calibrate(model, cat):
    paths = sorted((DATA / cat / "validation/good").glob("*.png"))
    values = []
    for start in range(0, len(paths), 2):
        x = np.stack([labels(p)[::2, ::2] for p in paths[start : start + 2]])
        values.append(
            model.SMD(model.get_one_hot_encoding(torch.as_tensor(x, device="cuda"))).sigmoid().cpu()
        )
    v = torch.cat(values).flatten()
    v = v.topk(int(0.2 * v.numel())).values
    if not torch.isfinite(v).all() or v.std() <= 0:
        raise ValueError("Bad SMD calibration")
    return v.mean(), v.std()


def train(cat, out):
    setup_seed(SEED)
    folder = out / cat
    folder.mkdir()
    model, prompts, source = base(cat)
    rows, tensors = prepare(cat, prompts, folder)
    smd = model.SMD.requires_grad_(True)
    initial = {k: v.detach().cpu().clone() for k, v in smd.state_dict().items()}
    log = {}
    for arm in ARMS:
        setup_seed(SEED)
        smd.load_state_dict(initial)
        smd.train()
        optim = torch.optim.AdamW(smd.parameters(), lr=LR, weight_decay=1e-4)
        weights = torch.tensor(rows[arm].values, device="cuda", dtype=torch.float32)
        trace = []
        for batch, w in zip(tensors.split(PAIRS), weights.split(PAIRS), strict=True):
            post, normal, union, exact = batch.unbind(1)
            z = torch.zeros_like(exact)
            x = model.get_one_hot_encoding(torch.cat([post, normal]))
            optim.zero_grad(set_to_none=True)
            loss = paired_loss(
                smd(x)[:, 0],
                torch.cat([union, z]),
                torch.cat([exact, z]),
                torch.cat([w, torch.zeros_like(w)]),
            )
            loss.backward()
            optim.step()
            trace.append(float(loss.detach()))
        if not np.isfinite(trace).all() or len(trace) != STEPS:
            raise ValueError(arm)
        smd.eval()
        mu, std = calibrate(model, cat)
        path = folder / (arm + ".pt")
        torch.save(dict(SMD=smd.state_dict(), SMD_mean=mu, SMD_std=std), path)
        log[arm] = dict(sha256=sha(path), mean=float(mu), std=float(std), loss=trace)
        print(cat, arm, len(trace), round(trace[-1], 5), float(std), flush=True)
    meta = dict(
        seed=SEED,
        steps=STEPS,
        pairs=PAIRS,
        lr=LR,
        source=source,
        arms=log,
        schedule=sha(folder / "schedule.csv"),
        predictions=sha(PREV / "predictions.csv"),
    )
    (folder / "training.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for category in CATEGORIES:
        train(category, args.out)
