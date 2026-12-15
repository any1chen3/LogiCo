"""Replay audited LOCO results or score a candidate against one checkpoint protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from utils.metrics import compute_imagewise_log_metrics
from utils.spro.aggregation import MetricsAggregator
from utils.spro.image import DefectsConfig
from utils.spro.spro import get_auc_spro_results, read_maps
from utils.spro import metrics
import ab_spro_acceleration as acceleration


ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "saved_results"
HISTORY = SAVED / "five_shape_calibration"
CATEGORIES = ("breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors")
FIELDS = ("iauroc", "logical", "structural")
BEST = {"A": "A", "B": "B", "Q": "configuration", "QL": "configuration_lengths"}
FIXED = ("A", "B", "Q", "union_A", "union_B", "union_AQ", "union_BQ")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def one(rows, **keys):
    matches = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {keys}, found {len(matches)}")
    return matches[0]


def source(protocol, variant, cat):
    supervision = "union" if variant.startswith("union_") else "original"
    smd = variant.removeprefix("union_").startswith("A")
    if protocol == "best":
        folder = SAVED / ("breakfast_ab" if cat == "breakfast_box" else "ab_" + cat)
        if variant in ("Q", "QL"):
            return folder, HISTORY / cat / BEST[variant], BEST[variant]
        return folder, folder, variant
    base = "occurrence_union_test" if smd else "epoch200_smd_compare"
    folder = SAVED / base / cat / supervision
    if variant.endswith("Q"):
        return folder, SAVED / "q_epoch200_report" / variant / cat, variant
    return folder, folder, supervision


def archived(protocol, cat, variant, folder, key):
    if protocol == "best":
        row = one(read_csv(HISTORY / "by_category.csv"), category=cat, variant=BEST[variant])
        return [float(row[k]) for k in ("mean_iauroc", "logical_spro", "structural_spro")]
    if variant.endswith("Q"):
        row = one(read_csv(SAVED / "q_epoch200_report/metrics.csv"), category=cat, variant=key)
        values = [float(row[k]) for k in FIELDS]
    else:
        row = one(read_csv(folder.parents[1] / "metrics.csv"), category=cat, variant=key)
        values = [float(row[k]) for k in ("mean-iAUC", "logical_auc", "structural_auc")]
    local = one(read_csv(folder / f"{key}_metrics.csv"), category=cat, variant=key)
    if values[1:] != [float(local[k]) for k in ("logical_auc", "structural_auc")]:
        raise ValueError(f"Localization source mismatch: {folder}")
    return [100 * value for value in values]


def verify_checkpoint(record, metadata, verify_file):
    path = ROOT / record["checkpoint"]
    recorded_path = metadata["checkpoint"].replace("\\", "/")
    digest = metadata.get("sha256", metadata.get("checkpoint_sha256"))
    if not recorded_path.endswith("/" + record["checkpoint"]) or digest != record["sha256"]:
        raise ValueError(f"Checkpoint mismatch: {path}")
    if verify_file:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checkpoint bytes changed: {path}")


def localization_scores(data, names, maps):
    config = DefectsConfig.create_from_list(json.loads((data / "defects_config.json").read_text()))
    gt, predictions = read_maps(names, maps, data.name, config)
    state = np.random.get_state()
    try:
        acceleration.validate_and_install(gt, predictions)
        np.random.seed(1)
        aggregator = MetricsAggregator(gt_maps=gt, anomaly_maps=predictions,
                                       parallel_workers=None, parallel_niceness=20)
        curves = aggregator.run(curve_max_distance=.001, max_steps=10)
        auc = get_auc_spro_results(curves)["auc_spro"]
        return [100 * float(auc[group][.05]) for group in ("logical_anomalies", "structural_anomalies")]
    finally:
        acceleration.clear()
        metrics.get_tp_areas_for_thresholds = acceleration.ORIGINAL_TP
        metrics.get_fp_areas_for_thresholds = acceleration.ORIGINAL_FP
        metrics.get_tn_areas_for_thresholds = acceleration.ORIGINAL_TN
        np.random.set_state(state)


def replay(folder, key, cat, expected_count, localization):
    data = ROOT / "data/mvtec_loco" / cat
    images = sorted((data / "test").glob("*/*.png"))
    files = [folder / "maps" / p.parent.name / (p.stem + ".npz") for p in images]
    if len(images) != expected_count or set(files) != set((folder / "maps").glob("*/*.npz")):
        raise ValueError(f"Incomplete or extra images: {folder}")
    scores, maps = [], []
    digest = hashlib.sha256()
    for image, path in zip(images, files):
        with np.load(path, allow_pickle=False) as archive:
            heat = archive[key]
        if heat.shape != (256, 256) or not np.isfinite(heat).all():
            raise ValueError(f"Invalid heat map: {path}")
        digest.update(f"{image.parent.name}/{image.name}:{heat.dtype}".encode())
        digest.update(heat.tobytes())
        k = int(heat.size * .005)
        scores.append(float(np.partition(heat.ravel(), -k)[-k:].mean(dtype=np.float64)))
        if localization:
            maps.append(heat)
    names = [str(p) for p in images]
    labels = [int(p.parent.name != "good") for p in images]
    detection = compute_imagewise_log_metrics(scores, labels, names)
    values = [100 * detection["mean-iAUC"]]
    if localization:
        values.extend(localization_scores(data, names, maps))
    return values, digest.hexdigest()


def gates():
    ledger = read_csv(HISTORY / "ledger.csv")
    limits = float(one(ledger, variant="A")["mean_iauroc"]), float(one(ledger, variant="B")["logical_spro"])
    registry = read_csv(ROOT / "research/experiments.csv")
    for variant, field, value in zip(("A", "B"), ("iauroc", "logical"), limits):
        reference = one(registry, protocol="best", variant=variant, category="macro")
        if float(reference[field]) != value:
            raise ValueError(f"Historical gate changed for {variant}")
    return limits


def verify_archive(record, digest, sha, scores):
    if record["maps_sha256"] != digest or record["checkpoint_sha256"] != sha:
        raise ValueError(f"Changed heat maps or weights: {record['variant']} / {record['category']}")
    if scores != [float(record[k]) for k in FIELDS]:
        raise ValueError("Archived metrics changed. Re-evaluate as a separate candidate.")


def candidate_results(folder, protocol, checkpoints):
    """Read one explicitly identified run with final maps under <category>/maps/<group>."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol"] != protocol or set(manifest["categories"]) != set(CATEGORIES):
        raise ValueError("Candidate checkpoint protocol or category set differs")
    if manifest["supervision"] not in ("original", "union"):
        raise ValueError("Specify original or union supervision")
    results = {}
    for cat in CATEGORIES:
        meta = manifest["categories"][cat]
        expected = one(checkpoints, protocol=protocol, category=cat, supervision="original")
        with (folder / meta["checkpoint"]).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != meta["sha256"]:
            raise ValueError(f"Candidate checkpoint hash mismatch for {cat}")
        if protocol == "epoch200" and meta["epoch"] != 200:
            raise ValueError(f"Expected epoch 200 for {cat}")
        if protocol == "best" and meta["selection"] != "historical_best":
            raise ValueError(f"Expected historical_best selection for {cat}")
        values, digest = replay(folder / cat, "final", cat, int(expected["images"]), True)
        results[cat] = dict(supervision=manifest["supervision"], checkpoint_sha256=sha,
                            maps_sha256=digest, images=expected["images"], **dict(zip(FIELDS, values)))
    return results


def summarize(protocol, results):
    limits = gates()
    rows = []
    for variant, records in results.items():
        if set(records) != set(CATEGORIES):
            raise ValueError(f"Expected five categories for {variant}")
        avg = [mean(record[field] for record in records.values()) for field in FIELDS]
        if protocol == "best" and variant in BEST:
            reference = one(read_csv(HISTORY / "ledger.csv"), variant=BEST[variant])
            expected = [float(reference[k]) for k in ("mean_iauroc", "logical_spro", "structural_spro")]
            np.testing.assert_allclose(avg, expected, rtol=0, atol=1e-10)
            avg = expected
        records["macro"] = dict(zip(FIELDS, avg))
    for variant, records in results.items():
        for cat, record in records.items():
            row = dict(protocol=protocol, variant=variant, category=cat, **record)
            row["mean_location"] = (record["logical"] + record["structural"]) / 2
            for baseline in ("A", "B", "Q"):
                for field in FIELDS:
                    row[f"{field}_vs_{baseline}_pp"] = record[field] - results[baseline][cat][field]
            if cat == "macro":
                row["passes_historical_gates"] = record["iauroc"] >= limits[0] and record["logical"] > limits[1]
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=("best", "epoch200", "sias32"))
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--candidate", type=Path, help="Additional run with manifest.json and final NPZ maps.")
    parser.add_argument("--recompute-localization", action="store_true",
                        help="Recompute full AU-sPRO from maps instead of reading paired archived scores.")
    parser.add_argument("--output", type=Path, help="New CSV file. Existing reports are never replaced.")
    args = parser.parse_args()
    checkpoints = read_csv(ROOT / "research/checkpoints.csv")
    registry = read_csv(ROOT / "research/experiments.csv")
    if args.output and args.output.exists():
        parser.error("Output already exists. Choose a new CSV path.")
    if args.protocol == "sias32":
        if not args.candidate or not args.output or args.verify_weights or args.recompute_localization:
            parser.error("sias32 requires --candidate and --output. Short-run weights are always "
                         "verified and candidate localization is always recomputed.")
        from experiments.sias_score import score
        return score(args.candidate, args.output)
    results = {}
    checked = set()
    for variant in BEST if args.protocol == "best" else FIXED:
        results[variant] = {}
        for cat in CATEGORIES:
            supervision = "union" if variant.startswith("union_") else "original"
            checkpoint = one(checkpoints, protocol=args.protocol, supervision=supervision, category=cat)
            base, folder, key = source(args.protocol, variant, cat)
            meta = json.loads((base / "inference.json").read_text())
            sha = checkpoint["sha256"]
            verify_checkpoint(checkpoint, meta, args.verify_weights and sha not in checked)
            checked.add(sha)
            saved = archived(args.protocol, cat, variant, folder, key)
            values, digest = replay(folder, key, cat, int(checkpoint["images"]), args.recompute_localization)
            record = one(registry, protocol=args.protocol, category=cat, variant=variant)
            verify_archive(record, digest, sha, saved)
            np.testing.assert_allclose(values, saved[:len(values)], atol=1e-8, rtol=0, err_msg=str(folder))
            results[variant][cat] = dict(supervision=supervision, checkpoint_sha256=sha, maps_sha256=digest,
                                         images=checkpoint["images"], **dict(zip(FIELDS, saved)))
        print(args.protocol, variant, "verified", flush=True)
    if args.candidate:
        results["candidate"] = candidate_results(args.candidate, args.protocol, checkpoints)
    rows = summarize(args.protocol, results)
    for row in rows:
        row["localization_source"] = "recomputed_and_checked" if args.recompute_localization else "archived"
        if row["variant"] == "candidate":
            row["localization_source"] = "recomputed"
            row["run"] = args.candidate.name
        if row["category"] == "macro":
            print(row["variant"], *(round(row[k], 5) for k in FIELDS), row["passes_historical_gates"])
    if args.output:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
