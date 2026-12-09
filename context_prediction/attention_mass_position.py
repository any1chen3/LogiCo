"""Separate ReLU attention row mass from its allocation in frozen LogiCo + Q."""
from collections import defaultdict
from pathlib import Path
import json
import math

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from PIL import Image
import yaml

from srn_reference_probe import ROOT, CACHE, SEG, setup_seed, LogiCo
from srn_zero_test import evaluate
from five_configuration_evidence import configuration_heat_builder
from models.model_utils import CrossAttention

OUT = ROOT / "saved_results/attention_mass_position"
SEEDS = (11, 23, 47)
MODES = ("Q", "mass", *(f"perm_{seed}" for seed in SEEDS))
CATEGORIES = ("screw_bag", "splicing_connectors", "pushpins", "breakfast_box", "juice_bottle")
METRICS = ["mean_iauroc", "logical_spro", "structural_spro"]


class AttentionProbe:
    def __init__(self, srn):
        self.samples = defaultdict(list)
        self.targets = {}
        self.stats = defaultdict(lambda: np.zeros(4))
        self.masses = {}
        self.mode = "calibrate"
        self.generator = torch.Generator(device="cuda")
        for name, module in srn.named_modules():
            if isinstance(module, CrossAttention):
                module.attn_drop.register_forward_hook(self.weight_hook(name))
                module.proj.register_forward_pre_hook(self.projection_hook(name))

    def weight_hook(self, name):
        def hook(module, args, w):
            mass = w.sum(-1, keepdim=True)
            if self.mode == "calibrate":
                self.samples[name].append(mass[0,:,:,0].cpu())
            elif self.mode == "Q":
                self.masses[name] = mass[0,:,:,0]
            elif self.mode == "mass":
                target = self.targets[name][None,:,None,None]
                return torch.where((mass>0) & (target>0), (w/mass.clamp_min(1e-30))*target, w)
            else:
                # Uniform permutation of the positive entries within each individual row.
                positive = w>0
                order = torch.rand(w.shape, device=w.device, generator=self.generator).masked_fill(~positive,2).argsort(-1)
                rank = (positive.long().cumsum(-1)-1).clamp_min(0)
                shuffled = w.gather(-1,order.gather(-1,rank)).masked_fill(~positive,0)
                torch.testing.assert_close(shuffled.sum(-1),mass.squeeze(-1),rtol=2e-5,atol=1e-7)
                return shuffled
            return w
        return hook

    def projection_hook(self, name):
        def hook(module, args):
            if self.mode != "Q":
                return
            mass = self.masses[name]
            heads,n = mass.shape
            # Input of output projection, before the learned bias and head mixing.
            rms = args[0][0].reshape(n,heads,-1).square().mean(-1).sqrt().T
            side = math.isqrt(n)
            fg = cv2.resize(self.gt,(side,side),interpolation=cv2.INTER_AREA).ravel()
            regions = {"normal_image":1-fg} if self.good else {"defect":fg,"background":1-fg}
            for region,area in regions.items():
                a = torch.as_tensor(area,device=mass.device)
                vals = torch.stack([a.sum().expand(heads), ((mass==0)*a).sum(-1),
                                    (mass*a).sum(-1),(rms*a).sum(-1)],dim=1).cpu().numpy()
                for head,v in enumerate(vals):
                    self.stats[name,head,region] += v
        return hook

    def finish_calibration(self):
        rows = []
        for name,parts in self.samples.items():
            heads = torch.cat(parts,dim=1)
            medians = []
            for head,row in enumerate(heads):
                pos = row[row>0]
                median = pos.median().item() if len(pos) else 0.
                medians.append(median)
                rows.append(dict(layer=name,head=head,positive_rows=len(pos),validation_rows=len(row),positive_median=median))
            self.targets[name] = torch.tensor(medians,device="cuda")
        self.samples.clear()
        return rows


@torch.inference_mode()
def run(cat):
    dest = OUT/cat
    dest.mkdir(exist_ok=True,parents=True)
    cfg = yaml.safe_load((ROOT/"configs/train/mvtec_loco.yaml").read_text())
    roles = len(yaml.safe_load((ROOT/f"configs/segmentations/mvtec_loco/{cat}.yaml").read_text())["prompts"])
    base = ROOT/"saved_results"/("breakfast_ab" if cat=="breakfast_box" else "ab_"+cat)
    model = LogiCo(encoder=torch.nn.Identity(),comp_num=roles,encoder_feat_dim=cfg["encoder_feat_dim"],device="cuda",**cfg["model"])
    model.load_ckpt(json.loads((base/"inference.json").read_text())["checkpoint"])
    model.eval()
    probe = AttentionProbe(model.SRN)

    def inputs(rel):
        x = torch.load(CACHE/rel.with_suffix(".pkl"),map_location="cpu",weights_only=True)[None].cuda()
        with Image.open(SEG/rel) as seg:
            labels = np.array(seg.resize((512,512),Image.Resampling.NEAREST))
        labels = model.resize_seg_map(torch.as_tensor(labels,device="cuda")[None],x.shape[-2:])
        recon,refs = model.CRN(model.lookup(labels,model.get_comp_prototypes(x,labels)))
        return x,model.cal_anomaly_maps(x,recon),refs

    for path in sorted((SEG/cat/"validation/good").glob("*.png")):
        x,_,refs = inputs(path.relative_to(SEG))
        model.SRN(x,refs[::-1])
    pd.DataFrame(probe.finish_calibration()).to_csv(dest/"calibration.csv",index=False)
    config = configuration_heat_builder(cat)
    records = pd.read_csv(base/"scores.csv")[["image_path"]].copy()
    for idx,path in enumerate(map(Path,records.image_path)):
        rel = Path(cat,"test",path.parent.name,path.name)
        x,crn,refs = inputs(rel)
        probe.good = path.parent.name=="good"
        gt_files = sorted((ROOT/"data/mvtec_loco"/cat/"ground_truth"/path.parent.name/path.stem).glob("*.png"))
        assert probe.good or gt_files
        probe.gt = np.maximum.reduce([np.asarray(Image.open(p))>0 for p in gt_files]).astype("float32") if gt_files else np.zeros((1,1),np.float32)
        field = config(SEG/rel)
        maps = {}
        for mode in MODES:
            probe.mode = mode
            if mode.startswith("perm_"):
                probe.generator.manual_seed(int(mode.split("_")[1])*100000+idx)
            raw = model.cal_anomaly_maps(x,model.SRN(x,refs[::-1]))
            fused = model.anomaly_map_fusion(crn,raw,None,512)
            b = F.interpolate(fused,size=256,mode="bilinear",align_corners=False)[0,0].cpu().numpy()
            maps[mode] = np.maximum(field,b)
        folder = dest/"maps"/path.parent.name
        folder.mkdir(exist_ok=True,parents=True)
        np.savez(folder/(path.stem+".npz"),**maps)
    rows = []
    for (layer,head,region),(count,zero,total,rms) in probe.stats.items():
        if count:
            rows.append(dict(layer=layer,head=head,region=region,rows_equivalent=count,zero_fraction=zero/count,
                             mean_mass=total/count,mean_preprojection_rms=rms/count))
    pd.DataFrame(rows).to_csv(dest/"participation.csv",index=False)
    summaries = []
    for mode in MODES:
        summaries.append(evaluate(cat,mode,records,dest))
        print(cat,mode,summaries[-1],flush=True)
    records.to_csv(dest/"scores.csv",index=False)
    pd.DataFrame(summaries).to_csv(dest/"summary.csv",index=False)


if __name__=="__main__":
    setup_seed(1)
    torch.set_num_threads(1)
    for cat in CATEGORIES:
        if not (OUT/cat/"summary.csv").exists():
            run(cat)
    t = pd.concat([pd.read_csv(OUT/c/"summary.csv") for c in CATEGORIES])
    t.to_csv(OUT/"by_category.csv",index=False)
    t.groupby("variant")[METRICS].mean().to_csv(OUT/"macro.csv")
