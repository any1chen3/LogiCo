"""Pushpins paired residual experiment with a frozen component correction teacher."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "saved_results"
sys.path.insert(0, str(RESULTS / "paired_experts_20261202"))
import ablation as exp

CAT = "pushpins"
OUT = RESULTS / "pushpins_anchored_residual"


class AnchoredHead(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher
        self.residual = exp.Experts("fixed").cuda()
        self.enabled = True
        self.saturation = None

    def forward(self, x):
        correction = self.teacher(x)
        if self.enabled:
            correction = correction + self.residual(x)
        self.saturation = ((x[:, :1] + correction).sigmoid() == 1).float().mean((1, 2, 3))
        return correction


def train(head):
    items = []
    for path in sorted((exp.OUT / CAT / "matched_pairs").glob("*.pt")):
        pair = torch.load(path, weights_only=True)
        x = pair["x"].cuda()
        masks = F.adaptive_max_pool2d(pair["mask"].float()[None], x.shape[-2:])[0].bool()
        if pair["kind"] == "legal":
            masks.zero_()
        items.append((x, masks))
    assert items
    opt = torch.optim.AdamW(head.residual.parameters(), lr=0.0002)
    for epoch in range(1, 51):
        indices = np.random.default_rng(42 + epoch).permutation(len(items))
        for start in range(0, len(indices), 8):
            batch = [items[i] for i in indices[start:start + 8]]
            x = torch.stack([entry[0] for entry in batch])
            masks = torch.stack([entry[1] for entry in batch])
            flat = x.flatten(0, 1)
            with torch.no_grad():
                teacher = (flat[:, :1] + head.teacher(flat)).reshape(*x.shape[:2], *x.shape[-2:])
            delta = head.residual(flat).reshape_as(teacher)
            outside = ~masks.any(1)
            loss = delta[:, 0].square().mean() + delta[:, 1][outside].square().mean()
            # Require an edited participant to exceed its normal counterpart by one logit.
            gap = F.relu(1 + teacher[:, 0] - teacher[:, 1] - delta[:, 1])
            counts = masks.sum((2, 3))
            participants = (gap[:, None] * masks).sum((2, 3)) / counts.clamp_min(1)
            loss += participants.sum() / (counts > 0).sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (1, 5, 10, 20, 50):
            torch.save(head.residual.state_dict(), OUT / f"residual_{epoch}.pt")
            print(f"epoch {epoch}/50", flush=True)


@torch.inference_mode()
def evaluate(model, head):
    rows = exp.verify_rows(CAT)
    results = {}
    for variant in ("teacher", "residual"):
        head.enabled = variant == "residual"
        folder = OUT / variant
        records, saturation = [], []
        for start in range(0, len(rows), 2):
            paths = [Path(r["image_path"]) for r in rows[start:start + 2]]
            samples = [exp.load_input(CAT, Path("test") / p.parent.name / (p.stem + ".pkl")) for p in paths]
            lab, feat = (torch.stack(v) for v in zip(*samples))
            heat = model(dict(seg_map=lab, feat=feat, image=lab[:, None]))
            heat = F.interpolate(heat, size=exp.cfg.resize_mask, mode="bilinear", align_corners=False)
            for p, image, sat in zip(paths, heat, head.saturation.tolist()):
                dest = folder / "maps" / p.parent.name
                dest.mkdir(exist_ok=True, parents=True)
                np.savez(dest / (p.stem + ".npz"), **{variant: image[0].cpu().numpy()})
                records.append(dict(image_path=str(p), label=int(p.parent.name != "good"),
                                    score=exp.top(image, exp.cfg.max_ratio).item()))
                if p.parent.name == "good":
                    saturation.append(sat)
        exp.write_table(folder / "scores.csv", records)
        scores = [r["score"] for r in records]
        metrics = exp.compute_imagewise_log_metrics(scores, [r["label"] for r in records], [r["image_path"] for r in records])
        metrics.update(exp.score(CAT, rows, folder, variant))
        metrics.update(unique_scores=len(set(scores)), normal_saturation=float(np.mean(saturation)))
        results[variant] = metrics
        (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    exp.setup_seed(42)
    OUT.mkdir(exist_ok=True)
    names = exp.yaml.safe_load((ROOT / "configs/segmentations/mvtec_loco/pushpins.yaml").read_text())["prompts"]
    model = exp.LogiCo(**exp.cfg.model, encoder=nn.Identity(), comp_num=len(names),
                       encoder_feat_dim=exp.cfg.encoder_feat_dim, device="cuda:0")
    model.load_ckpt(exp.PREV / CAT / "correction_epoch_50.pkl")
    model.eval().requires_grad_(False)
    base = torch.load(RESULTS / "occurrence_union_train/mvtec_loco" / CAT / "LogiCo_epoch_200_ckpt.pkl",
                      map_location="cpu", mmap=True, weights_only=True)
    model.SMD_mean, model.SMD_std = base["SMD_mean"], base["SMD_std"]
    head = AnchoredHead(model.component_correction.head)
    model.component_correction.head = head
    train(head)
    evaluate(model, head)
