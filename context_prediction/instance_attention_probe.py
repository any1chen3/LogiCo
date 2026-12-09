"""Frozen, paired interventions on same-role, different-instance CRN references."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.nn import functional as F
from srn_reference_probe import ROOT, SEG, CACHE, LogiCo, setup_seed
from srn_zero_test import evaluate
from five_configuration_evidence import configuration_heat_builder
from models.model_utils import CrossAttention

OUT = ROOT / "saved_results/instance_attention_probe"
VARIANTS = ("Q", "instance", "random")


def instances(labels, roles):
    ids = np.zeros(labels.shape, np.int32)
    classes = [-1]
    for role in range(roles-1):
        _, components, stats, _ = cv2.connectedComponentsWithStats((labels == role).astype(np.uint8))
        for number in np.flatnonzero(stats[1:, -1] >= labels.size*.001)+1:
            ids[components == number] = len(classes)
            classes.append(role)
    return ids, np.array(classes)


class Intervention:
    def __init__(self):
        self.mode = "Q"
        self.donor = None
        self.grid = {}

    def hook(self, module, args, weights):
        if self.mode == "Q":
            return weights
        n = weights.size(-1)
        ids, roles, permutation = self.grid[n]
        active = (ids > 0) & (roles == 0) if self.donor is not None else ids > 0
        mask = active[:, None] & (roles[:, None] == roles[None, :]) & (ids[:, None] != ids[None, :])
        if self.donor is not None:
            mask = mask & (ids[None, :] == self.donor)
        total = weights.sum(-1, keepdim=True)
        intact = weights.masked_fill(mask, 0)
        kept = intact.sum(-1, keepdim=True)
        stable = (kept > total*1e-6) & (kept < total)
        if self.mode == "random":
            shuffled = weights[..., permutation]
            # Trim a random ordering until exactly the targeted weight mass is removed.
            remaining = (shuffled.cumsum(-1) - (total-kept)).clamp_min(0).minimum(shuffled)
            intact = torch.empty_like(weights)
            intact[..., permutation] = remaining
        return torch.where(stable, intact*(total/kept.clamp_min(1e-20)), weights)


@torch.inference_mode()
def run(cat):
    dest = OUT/cat
    dest.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT/"configs/train/mvtec_loco.yaml").read_text())
    roles = len(yaml.safe_load((ROOT/f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"])
    base = ROOT/"saved_results"/("breakfast_ab" if cat=="breakfast_box" else "ab_"+cat)
    model = LogiCo(encoder=torch.nn.Identity(), comp_num=roles, encoder_feat_dim=cfg["encoder_feat_dim"], device="cuda", **cfg["model"])
    model.load_ckpt(json.loads((base/"inference.json").read_text())["checkpoint"])
    model.eval()
    configuration = configuration_heat_builder(cat)
    control = Intervention()
    layers = [m for m in model.SRN.modules() if isinstance(m,CrossAttention)]
    assert layers
    def apply(module,args,w):
        n = w.shape[-1]
        if n not in control.grid:
            side = int(np.sqrt(n))
            grid = cv2.resize(ids, (side,side), interpolation=cv2.INTER_NEAREST).ravel()
            control.grid[n] = (torch.as_tensor(grid,device="cuda"),torch.as_tensor(classes[grid],device="cuda"),
                               torch.as_tensor(rng.permutation(n),device="cuda"))
        return control.hook(module,args,w)
    for layer in layers:
        layer.attn_drop.register_forward_hook(apply)
    records, probes = [], []
    for index,row in pd.read_csv(base/"scores.csv").iterrows():
        image = Path(row.image_path)
        rel = Path(cat,"test",image.parent.name,image.name)
        with Image.open(SEG/rel) as im:
            labels = np.array(im.resize((512,512),Image.Resampling.NEAREST))
        ids,classes = instances(labels,roles)
        control.grid.clear()
        rng = np.random.default_rng(1009+index)
        x = torch.load(CACHE/rel.with_suffix(".pkl"),map_location="cpu",weights_only=True)[None].cuda()
        seg = model.resize_seg_map(torch.as_tensor(labels,device="cuda")[None],x.shape[-2:])
        reconstruction, refs = model.CRN(model.lookup(seg,model.get_comp_prototypes(x,seg)))
        crn = model.cal_anomaly_maps(x,reconstruction)
        config_map = configuration(SEG/rel)
        def forward(mode,donor=None):
            control.mode, control.donor = mode, donor
            srn = model.cal_anomaly_maps(x,model.SRN(x,refs[::-1]))
            b = F.interpolate(model.anomaly_map_fusion(crn,srn,None,512),size=256,mode="bilinear",align_corners=False)[0,0].cpu().numpy()
            return srn[0,0].cpu().numpy(), np.maximum(config_map,b)
        baseline, q = forward("Q")
        maps = {"Q":q}
        for mode in VARIANTS[1:]:
            _,maps[mode] = forward(mode)
        folder = dest/"maps"/image.parent.name
        folder.mkdir(exist_ok=True,parents=True)
        np.savez(folder/(image.stem+".npz"),**maps)
        with np.load(ROOT/"saved_results/five_shape_calibration"/cat/"configuration/maps"/image.parent.name/(image.stem+".npz")) as saved:
            drift = np.abs(q-saved["configuration"]).max()
        records.append(dict(image_path=str(image),baseline_max_error=drift))
        if cat!="screw_bag" or image.parent.name=="structural_anomalies":
            continue
        gt = np.zeros_like(baseline,bool)
        if image.parent.name=="logical_anomalies":
            for p in (ROOT/"data/mvtec_loco"/cat/"ground_truth"/image.parent.name/image.stem).glob("*.png"):
                raw = np.array(Image.open(p))
                if raw.max()==255:
                    gt |= cv2.resize((raw>0).astype("uint8"), baseline.shape[::-1], interpolation=cv2.INTER_NEAREST)>0
            if not gt.any():
                continue
        elif int(image.stem)>=32:
            continue
        # Diagnose each separable screw donor; read effects only on OTHER screws.
        grid = next(iter(control.grid.values()))[0].cpu().numpy()
        present = [v for v in np.unique(grid) if v and classes[v]==0]
        query_ids = cv2.resize(ids,baseline.shape[::-1],interpolation=cv2.INTER_NEAREST)
        for donor in present:
            others = np.isin(query_ids,[v for v in present if v!=donor])
            region = others & gt if gt.any() else others
            if not region.any():
                continue
            rec = dict(image=image.name,group=image.parent.name,donor=donor,tokens=int((grid==donor).sum()),query_patches=int(region.sum()))
            for mode in VARIANTS[1:]:
                raw,_ = forward(mode,donor)
                rec[mode] = float((raw-baseline)[region].mean())
            probes.append(rec)
    records = pd.DataFrame(records)
    if probes:
        pd.DataFrame(probes).to_csv(dest/"donors.csv",index=False)
    results = [evaluate(cat,mode,records,dest) for mode in VARIANTS]
    records.to_csv(dest/"scores.csv",index=False)
    pd.DataFrame(results).to_csv(dest/"summary.csv",index=False)
    print(cat,results,flush=True)


if __name__=="__main__":
    setup_seed(1)
    torch.set_num_threads(1)
    cats = ["screw_bag","breakfast_box","pushpins","juice_bottle","splicing_connectors"]
    for category in cats:
        if not (OUT/category/"summary.csv").exists():
            run(category)
    pd.concat([pd.read_csv(OUT/c/"summary.csv") for c in cats]).to_csv(OUT/"comparison.csv",index=False)
