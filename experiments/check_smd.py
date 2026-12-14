"""Paired short training on cached breakfast-box features, with no test-set access."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from models import LogiCo
from utils.syn import DeleteComponents, build_occurrence_ranges
from utils.utils import setup_seed


ROOT = Path(__file__).resolve().parents[1]
CATEGORY = "breakfast_box"


def digest(tensors):
    result = hashlib.sha256()
    for tensor in tensors:
        if tensor is None or not torch.isfinite(tensor).all():
            raise ValueError("Missing or nonfinite tensor")
        result.update(tensor.detach().cpu().contiguous().numpy())
    return result.hexdigest()


def run(mode, config, roles, batches, support, device):
    setup_seed(42)
    model = LogiCo(torch.nn.Identity(), roles, config["encoder_feat_dim"],
                   device=device, **config["model"]).train()
    optimizer = torch.optim.AdamW(model.get_trainable_params(), lr=2e-4, weight_decay=1e-4)
    delete = DeleteComponents(smallest_top=.6, occurrence_ranges=support)
    trace = []
    for step, (features, segments) in enumerate(batches):
        altered, target = delete(segments[0])
        data = dict(feat=features, seg_map=segments,
                    anomaly_seg_map=torch.stack([altered, segments[1]]),
                    masks=torch.stack([target, torch.zeros_like(target)]))
        optimizer.zero_grad(set_to_none=True)
        losses = model.get_losses(data, train_smd=mode != "skip")
        sum(losses).backward()
        reconstruction = [*model.CRN.parameters(), *model.SRN.parameters()]
        row = dict(input=digest([altered]), label=digest([target]),
                   gradients=digest(p.grad for p in reconstruction))
        if mode == "skip":
            assert all(p.grad is None for p in model.SMD.parameters())
        else:
            row["smd"] = digest(p.grad for p in model.SMD.parameters())
        for branch in (model.CRN, model.SRN):
            torch.nn.utils.clip_grad_norm_(branch.parameters(), .1)
        optimizer.step()
        row["weights"] = digest(reconstruction)
        trace.append(row)
        print(mode, step + 1, [round(float(x.detach()), 7) for x in losses],
              row["weights"][:16], flush=True)
    return trace


def main():
    config = yaml.safe_load((ROOT / "configs/train/mvtec_loco.yaml").read_text())
    roles = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{CATEGORY}.yaml").read_text())
    paths = sorted((ROOT / "data/mvtec_loco_segmentations" / CATEGORY / "train/good").glob("*.png"))
    cache = ROOT / "data/mvtec_loco_cached-dinov3_vitb16-[11]-8-512" / CATEGORY / "train/good"
    support = build_occurrence_ranges(paths, config["image_size"])
    batches = []
    for start in range(0, 6, 2):
        pair = paths[start:start + 2]
        feats = [torch.load(cache / (p.stem + ".pkl"), map_location="cpu", weights_only=True) for p in pair]
        masks = []
        for p in pair:
            with Image.open(p) as image:
                masks.append(torch.from_numpy(np.array(image.resize((512, 512), Image.Resampling.NEAREST))))
        batches.append((torch.stack(feats), torch.stack(masks).float()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.__version__, device, [p.name for p in paths[:6]], flush=True)
    base, union, skip = [run(mode, config, len(roles["prompts"]), batches, target, device)
                         for mode, target in (("original", None), ("union", support), ("skip", None))]
    for i, (a, b, c) in enumerate(zip(base, union, skip)):
        for key in ("input", "gradients", "weights"):
            if not a[key] == b[key] == c[key]:
                raise AssertionError(f"Step {i+1}: different {key}")
        if a["label"] == b["label"] or a["smd"] == b["smd"]:
            raise AssertionError("Positive control failed")
    print("PASS: identical reconstruction gradients and weights at every step. SMD gradients changed.")


if __name__ == "__main__":
    main()
