"""Evaluate the frozen pushpins teacher with SMD omitted from fusion."""
from pushpins_anchored_residual import CAT, ROOT, OUT, Path, exp, nn, torch, F, np, json


@torch.inference_mode()
def run():
    exp.setup_seed(42)
    names = exp.yaml.safe_load((ROOT / "configs/segmentations/mvtec_loco/pushpins.yaml").read_text())["prompts"]
    model = exp.LogiCo(**exp.cfg.model, encoder=nn.Identity(), comp_num=len(names),
                       encoder_feat_dim=exp.cfg.encoder_feat_dim, device="cuda:0")
    model.load_ckpt(exp.PREV / CAT / "correction_epoch_50.pkl")
    model.eval()
    fusion = model.anomaly_map_fusion
    model.anomaly_map_fusion = lambda cr, sr, smd, size: fusion(cr, sr, None, size)
    folder = OUT / "smd_off"
    rows = exp.verify_rows(CAT)
    records = []
    for start in range(0, len(rows), 2):
        paths = [Path(r["image_path"]) for r in rows[start:start + 2]]
        samples = [exp.load_input(CAT, Path("test") / p.parent.name / (p.stem + ".pkl")) for p in paths]
        lab, feat = (torch.stack(v) for v in zip(*samples))
        heat = model(dict(seg_map=lab, feat=feat, image=lab[:, None]))
        heat = F.interpolate(heat, size=exp.cfg.resize_mask, mode="bilinear", align_corners=False)
        for p, image in zip(paths, heat):
            dest = folder / "maps" / p.parent.name
            dest.mkdir(exist_ok=True, parents=True)
            np.savez(dest / (p.stem + ".npz"), smd_off=image[0].cpu().numpy())
            records.append(dict(image_path=str(p), label=int(p.parent.name != "good"),
                                score=exp.top(image, exp.cfg.max_ratio).item()))
    exp.write_table(folder / "scores.csv", records)
    metrics = exp.compute_imagewise_log_metrics([r["score"] for r in records], [r["label"] for r in records],
                                                [r["image_path"] for r in records])
    metrics.update(exp.score(CAT, rows, folder, "smd_off"))
    (folder / "results.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run()
