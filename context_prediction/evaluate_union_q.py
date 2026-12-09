"""Evaluate frozen Q on paired full and SMD-disabled occurrence-union maps."""
import csv
from pathlib import Path

import numpy as np

from five_configuration_evidence import DATA, ROOT, configuration_heat_builder
from five_shape_calibration import compute_imagewise_log_metrics, score


def read_rows(path):
    with path.open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def main():
    base = ROOT / "saved_results/occurrence_union_ab"
    output = ROOT / "saved_results/union_q_probe"
    results = []
    for item in read_rows(base / "metrics.csv"):
        cat = item["category"]
        rows = read_rows(base / cat / "scores.csv")
        paths = [Path(row["image_path"]) for row in rows]
        labels = [int(path.parent.name != "good") for path in paths]
        assert len(rows) == int(item["images"])
        heat = configuration_heat_builder(cat)
        folder = output / "paired" / cat
        scores = {key: [] for key in ("A", "B", "AQ", "BQ")}
        for path in paths:
            rel = Path(path.parent.name) / path.with_suffix(".npz").name
            field = heat(DATA / cat / "test" / path.parent.name / path.name)
            with np.load(base / cat / "maps" / rel) as pair:
                maps = {key: pair[key] for key in ("A", "B")}
            merged = {key + "Q": np.maximum(value, field) for key, value in maps.items()}
            dest = folder / "maps" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dest, **merged)
            for key, values in (maps | merged).items():
                flat = values.ravel()
                count = int(flat.size * .005)
                scores[key].append(np.partition(flat, -count)[-count:].mean(dtype=np.float64))
        for key, values in scores.items():
            metrics = compute_imagewise_log_metrics(values, labels, list(map(str, paths)))
            if key in ("A", "B"):
                logical, structural = item[key + "_logical"], item[key + "_structural"]
            else:
                localization = score(cat, rows, folder, key)
                logical, structural = localization["logical_auc"], localization["structural_auc"]
            results.append(dict(category=cat, epoch=item["epoch"], variant=key,
                                iauroc=metrics["mean-iAUC"], logical=logical, structural=structural))
    with (output / "paired_metrics.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
