"""Paired SRN sensitivity probe. Run from repository root with the LogiCo environment."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.logico import LogiCo
from utils.utils import setup_seed

OUT = ROOT / "saved_results/srn_reference_probe"
SEG = ROOT / "data/mvtec_loco_segmentations"
CACHE = next((ROOT / "data").glob("mvtec_loco_cached-*"))


def edit_masks(labels, seed):
    """Choose one horizontal or vertical class boundary and expand a local edit."""
    pairs = []
    for dy, dx in [(1, 0), (0, 1)]:
        h, w = labels.shape
        a = labels[:h-dy, :w-dx]
        b = labels[dy:, dx:]
        ys, xs = np.where(a != b)
        pairs.extend(zip(ys, xs, a[ys, xs], b[ys, xs]))
    if not pairs:
        return
    rng = np.random.default_rng(seed)
    y, x, source, target = pairs[rng.integers(len(pairs))]
    yy, xx = np.indices(labels.shape)
    for radius in (1, 2, 4):
        mask = ((yy-y)**2 + (xx-x)**2 <= radius**2) & (labels == source)
        edited = labels.copy()
        edited[mask] = target
        yield radius, edited, mask


@torch.inference_mode()
def probe(cat):
    cfg = yaml.safe_load((ROOT / "configs/train/mvtec_loco.yaml").read_text())
    prompts = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"]
    model = LogiCo(encoder=torch.nn.Identity(), comp_num=len(prompts), encoder_feat_dim=cfg["encoder_feat_dim"],
                   device="cuda", **cfg["model"])
    base = "breakfast_ab" if cat == "breakfast_box" else "ab_" + cat
    ckpt = json.loads((ROOT / "saved_results" / base / "inference.json").read_text())["checkpoint"]
    model.load_ckpt(ckpt)
    model.eval()
    paths = sorted((CACHE / cat / "validation/good").glob("*.pkl"))
    assert len(paths) >= 2

    def inputs(path):
        feat = torch.load(path, map_location="cpu", weights_only=True).cuda().reshape(1, cfg["encoder_feat_dim"], -1)
        side = int(feat.shape[-1] ** .5)
        feat = feat.reshape(1, cfg["encoder_feat_dim"], side, side)
        seg = np.array(Image.open(SEG / cat / "validation/good" / (path.stem + ".png")))
        labels = model.resize_seg_map(torch.tensor(seg, device="cuda")[None], (side, side))[0]
        return feat, labels.cpu().numpy()

    def heat(feat, labels):
        seg = torch.tensor(labels, device="cuda")[None]
        comp = model.get_comp_prototypes(feat, seg)
        _, hs = model.CRN(model.lookup(seg, comp))
        reconstructed = model.SRN(feat, hs[::-1])
        raw = model.cal_anomaly_maps(feat, reconstructed)
        return ((raw - model.SRN_mean) / model.SRN_std)[0, 0].cpu().numpy()

    if "--control" in sys.argv:
        feat, labels = inputs(paths[1])
        def features(lab):
            seg = torch.tensor(lab, device="cuda")[None]
            prototypes = model.get_comp_prototypes(feat, seg)
            return model.CRN(model.lookup(seg, prototypes))[1]
        clean_h = features(labels)
        edited_h = features(list(edit_masks(labels, 1))[-1][1])
        def output(h):
            return model.cal_anomaly_maps(feat, model.SRN(feat, h[::-1]))
        clean_out = output(clean_h)
        result = dict(category=cat, image=paths[1].stem,
                      max_reference_change=max((a-b).abs().max().item() for a,b in zip(clean_h, edited_h)),
                      max_raw_heat_change=(clean_out-output(edited_h)).abs().max().item(),
                      max_zero_reference_change=(clean_out-output([torch.zeros_like(a) for a in clean_h])).abs().max().item())
        (OUT / (cat+"_control.json")).write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        return

    cal = [heat(*inputs(p)) for p in paths[::2]]
    threshold = float(np.quantile(np.stack(cal), .99))
    rows = []
    for idx, path in enumerate(paths[1::2]):
        feat, labels = inputs(path)
        clean = heat(feat, labels)
        for radius, edited, mask in edit_masks(labels, idx + 1):
            changed = heat(feat, edited)
            for region, area in [("inside", mask), ("outside", ~mask)]:
                before, after = clean[area], changed[area]
                rows.append(dict(category=cat, image=path.stem, radius=radius, region=region,
                                 patches=len(before), clean_fp=(before > threshold).sum(),
                                 edited_fp=(after > threshold).sum(),
                                 new_fp=((after > threshold) & (before <= threshold)).sum(),
                                 cleared_fp=((after <= threshold) & (before > threshold)).sum(),
                                 mean_delta=(after-before).mean(), threshold=threshold,
                                 calibration_images=len(cal), eval_images=len(paths[1::2])))
    dest = OUT / (cat + ".csv")
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)
    print(cat, len(rows), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    setup_seed(1)
    torch.set_num_threads(1)
    for directory in sorted(SEG.iterdir()):
        if directory.is_dir():
            probe(directory.name)

