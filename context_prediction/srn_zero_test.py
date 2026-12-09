"""Measure the effect of zeroing every CRN reference received by the frozen SRN."""
import csv
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
import yaml

from srn_reference_probe import ROOT, SEG, CACHE, LogiCo, setup_seed
from ab_spro_acceleration import clear, validate_and_install
from utils.metrics import compute_imagewise_log_metrics
from utils.spro.image import DefectsConfig
from utils.spro.spro import read_maps, get_auc_spros_for_metrics
from utils.spro.aggregation import MetricsAggregator

OUT = ROOT / "saved_results/srn_zero_test"
METRICS = ["mean_iauroc", "logical_spro", "structural_spro"]


@torch.inference_mode()
def paired_maps(category, rows, checkpoint, directory):
    cfg = yaml.safe_load((ROOT / "configs/train/mvtec_loco.yaml").read_text())
    size = cfg["image_size"]
    roles = yaml.safe_load((ROOT / f"configs/segmentations/mvtec_loco/{category}.yaml").read_text())["prompts"]
    model = LogiCo(encoder=torch.nn.Identity(), comp_num=len(roles), encoder_feat_dim=cfg["encoder_feat_dim"],
                   device="cuda", **cfg["model"])
    model.load_ckpt(checkpoint)
    model.eval()
    records = []
    for start in range(0, len(rows), 2):
        batch = rows[start:start+2]
        feats, labels = [], []
        for row in batch:
            image = Path(row["image_path"])
            relative = Path(category, "test", image.parent.name, image.name)
            feats.append(torch.load(CACHE / relative.with_suffix(".pkl"), map_location="cpu", weights_only=True))
            with Image.open(SEG / relative) as seg:
                labels.append(np.array(seg.resize((size, size), Image.Resampling.NEAREST)))
        x = torch.stack(feats).cuda()
        seg = model.resize_seg_map(torch.tensor(np.stack(labels), device="cuda"), x.shape[-2:])
        comp, refs = model.CRN(model.lookup(seg, model.get_comp_prototypes(x, seg)))
        crn = model.cal_anomaly_maps(x, comp)
        normal = model.cal_anomaly_maps(x, model.SRN(x, refs[::-1]))
        zero = model.cal_anomaly_maps(x, model.SRN(x, [torch.zeros_like(h) for h in reversed(refs)]))
        final = {}
        for name, raw in [("B", normal), ("zero", zero)]:
            heat = model.anomaly_map_fusion(crn, raw, None, size)
            final[name] = F.interpolate(heat, size=cfg["resize_mask"], mode="bilinear", align_corners=False)[:,0].cpu().numpy()
        raw_delta = (normal-zero).abs().flatten(1).max(1).values.cpu().numpy()
        for j, row in enumerate(batch):
            image = Path(row["image_path"])
            with np.load(row["map_path"]) as stored:
                error = np.abs(final["B"][j] - stored["B"]).max()
                np.testing.assert_allclose(final["B"][j], stored["B"], atol=0.0003, rtol=0.00005)
            dest = directory / "maps" / image.parent.name
            dest.mkdir(exist_ok=True, parents=True)
            np.savez(dest / (image.stem+".npz"), **{k:v[j] for k,v in final.items()})
            records.append(dict(image_path=str(image), baseline_max_error=error, srn_max_delta=raw_delta[j],
                                fused_max_delta=np.abs(final["B"][j]-final["zero"][j]).max()))
    return pd.DataFrame(records)


def evaluate(category, name, records, directory):
    paths = records.image_path.tolist()
    maps = []
    for path in map(Path, paths):
        with np.load(directory/"maps"/path.parent.name/(path.stem+".npz")) as f:
            maps.append(f[name])
    records[name] = [np.partition(m.ravel(), -327)[-327:].mean(dtype=np.float64) for m in maps]
    metrics = compute_imagewise_log_metrics(records[name].tolist(), [int(Path(p).parent.name!="good") for p in paths], paths)
    result = dict(category=category, variant=name, images=len(paths), mean_iauroc=100*metrics["mean-iAUC"])
    config = DefectsConfig.create_from_list(json.loads((ROOT/f"data/mvtec_loco/{category}/defects_config.json").read_text()))
    gt, pred = read_maps(paths, maps, category, config)
    validate_and_install(gt, pred)
    np.random.seed(1)
    measured = MetricsAggregator(gt_maps=gt, anomaly_maps=pred, parallel_workers=None, parallel_niceness=20).run(curve_max_distance=.001, max_steps=10)
    for group in ["logical", "structural"]:
        subset = measured.reduce_to_images([p for p in pred if Path(p.file_path).parent.name in ("good", group+"_anomalies")])
        result[group+"_spro"] = 100*get_auc_spros_for_metrics(subset)[.05]
        if category=="splicing_connectors" and group=="structural":
            for defect in ["open_lever","broken_connector"]:
                result[defect] = 100*get_auc_spros_for_metrics(subset,[defect])[.05]
    clear()
    return result


def main():
    setup_seed(1)
    torch.set_num_threads(1)
    ledger = pd.read_csv(ROOT/"saved_results/five_shape_calibration/by_category.csv").query('variant=="B"').set_index("category")
    for category in ledger.index:
        directory = OUT/category
        directory.mkdir(exist_ok=True, parents=True)
        summary = directory/"summary.csv"
        if summary.exists():
            continue
        base = ROOT/"saved_results"/("breakfast_ab" if category=="breakfast_box" else "ab_"+category)
        meta = json.loads((base/"inference.json").read_text())
        with open(meta["checkpoint"], "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest()==meta["checkpoint_sha256"]
        with (base/"scores.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==meta["count"]
        records = paired_maps(category, rows, meta["checkpoint"], directory)
        print(category, records.iloc[:,1:].max(), flush=True)
        baseline = evaluate(category,"B",records,directory)
        for key in METRICS:
            assert abs(baseline[key]-ledger.loc[category,key])<.005,(baseline,key)
        gc.collect()
        if records.fused_max_delta.max()==0:
            zero = dict(baseline, variant="zero")
            records["zero"] = records["B"]
        else:
            zero = evaluate(category,"zero",records,directory)
        records.to_csv(directory/"scores.csv",index=False)
        pd.DataFrame([baseline,zero]).to_csv(summary,index=False)
        print(zero,flush=True)
        gc.collect()
    pd.concat([pd.read_csv(OUT/c/"summary.csv") for c in ledger.index]).to_csv(OUT/"comparison.csv",index=False)


if __name__=="__main__":
    main()
