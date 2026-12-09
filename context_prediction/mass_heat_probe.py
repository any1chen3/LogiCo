"""Evaluate a two-tailed attention row-mass heat map with frozen LogiCo and Q."""
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
import yaml

from srn_reference_probe import ROOT, CACHE, SEG, LogiCo, setup_seed
from five_configuration_evidence import configuration_heat_builder
from srn_zero_test import evaluate
from models.model_utils import CrossAttention
from utils.metrics import compute_imagewise_log_metrics

OUT = ROOT/"saved_results/mass_heat_probe"
CATS = ("screw_bag","splicing_connectors","pushpins","breakfast_box","juice_bottle")
MODES = ("Q","aligned","shifted")
METRICS = ["mean_iauroc","logical_spro","structural_spro"]


def top_score(field):
    return np.partition(field.ravel(),-327)[-327:].mean(dtype=np.float64)


def rarity(masses, bounds):
    # Equally weight heads after expressing deviations in head-specific tail units.
    fields = []
    for layer,(low,med,high) in zip(masses,bounds):
        lower = (med-layer)/np.maximum(med-low,.01)
        upper = (layer-med)/np.maximum(high-med,.01)
        fields.append(np.maximum(lower,upper).mean(axis=0))
    return cv2.resize(np.mean(fields,axis=0),(256,256),interpolation=cv2.INTER_LINEAR)


def variants(q, signal, scale, rng):
    signal = (signal*scale).astype(np.float32)
    # A nonlocal circular translation retains the histogram and patch smoothness.
    shift = tuple(rng.integers(64,193,size=2))
    return dict(Q=q,aligned=np.maximum(q,signal),shifted=np.maximum(q,np.roll(signal,shift,axis=(0,1))))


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
    captured = []
    def hook(module,args,w):
        n = math.isqrt(w.shape[-2])
        x = w.sum(-1)[0].reshape(w.shape[1],n,n).log1p()
        captured.append(x.cpu().numpy())
    for module in model.SRN.modules():
        if isinstance(module,CrossAttention):
            module.attn_drop.register_forward_hook(hook)
    configuration = configuration_heat_builder(cat)
    def extract(rel,need_q):
        captured.clear()
        x = torch.load(CACHE/rel.with_suffix(".pkl"),map_location="cpu",weights_only=True)[None].cuda()
        with Image.open(SEG/rel) as im:
            labels = np.array(im.resize((512,512),Image.Resampling.NEAREST))
        labels = model.resize_seg_map(torch.as_tensor(labels,device="cuda")[None],x.shape[-2:])
        recon,refs = model.CRN(model.lookup(labels,model.get_comp_prototypes(x,labels)))
        srn = model.SRN(x,refs[::-1])
        q = None
        if need_q:
            b = model.anomaly_map_fusion(model.cal_anomaly_maps(x,recon),model.cal_anomaly_maps(x,srn),None,512)
            q = np.maximum(F.interpolate(b,size=256,mode="bilinear",align_corners=False)[0,0].cpu().numpy(),configuration(SEG/rel))
        return list(captured),q
    val = sorted((SEG/cat/"validation/good").glob("*.png"))
    calibration = [extract(p.relative_to(SEG),True) for p in val[::2]]
    bounds = []
    for maps in zip(*(m for m,q in calibration)):
        samples = np.stack(maps)
        bounds.append(np.quantile(samples,[.05,.5,.95],axis=(0,2,3)).astype(np.float32)[:,:,None,None])
    raw = [rarity(m,bounds) for m,q in calibration]
    qcut = float(np.quantile(np.stack([q for m,q in calibration]),.99))
    scale = qcut / max(float(np.quantile(raw,.99)),1e-6)
    rng = np.random.default_rng(2026)
    fp = []
    for p in val[1::2]:
        m,q = extract(p.relative_to(SEG),True)
        for mode,field in variants(q,rarity(m,bounds),scale,rng).items():
            fp.append(dict(image=p.name,mode=mode,fp_pct=100*(field>qcut).mean()))
    pd.DataFrame(fp).to_csv(dest/"validation_fp.csv",index=False)
    (dest/"scale.json").write_text(json.dumps(dict(fit=len(calibration),heldout=len(val[1::2]),qcut=qcut,scale=scale)))
    records = pd.read_csv(base/"scores.csv")[["image_path"]].copy()
    for idx,p in enumerate(map(Path,records.image_path)):
        rel = Path(cat,"test",p.parent.name,p.name)
        m,_ = extract(rel,False)
        raw_signal = rarity(m,bounds)
        with np.load(ROOT/"saved_results/five_shape_calibration"/cat/"configuration/maps"/p.parent.name/(p.stem+".npz")) as f:
            q = f["configuration"]
        maps = variants(q,raw_signal,scale,rng)
        folder = dest/"maps"/p.parent.name
        folder.mkdir(parents=True,exist_ok=True)
        np.savez(folder/(p.stem+".npz"),signal=raw_signal.astype(np.float32),**maps)
        records.loc[idx,"signal"] = top_score(raw_signal)
        if p.parent.name=="good":
            for mode,field in maps.items():
                records.loc[idx,mode+"_fp_pct"] = 100*(field>qcut).mean()
    results=[]
    for mode in MODES:
        res=evaluate(cat,mode,records,dest)
        results.append(res)
        print(cat,mode,res,flush=True)
    paths=records.image_path.tolist()
    solo=compute_imagewise_log_metrics(records.signal.tolist(),[int(Path(p).parent.name!="good") for p in paths],paths)
    (dest/"signal_detection.json").write_text(json.dumps(solo))
    records.to_csv(dest/"scores.csv",index=False)
    pd.DataFrame(results).to_csv(dest/"summary.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(1)
    setup_seed(1)
    for cat in CATS:
        if not (OUT/cat/"summary.csv").exists():
            run(cat)
    t=pd.concat([pd.read_csv(OUT/c/"summary.csv") for c in CATS])
    t.to_csv(OUT/"by_category.csv",index=False)
    t.groupby("variant")[METRICS].mean().to_csv(OUT/"macro.csv")
