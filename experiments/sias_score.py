"""Exploratory evaluation only. Keep short adaptation separate from epoch200."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd

from experiments.evaluate import CATEGORIES, FIELDS, ROOT, one, read_csv, replay, summarize, source
from experiments.sias_infer import verify, sha, ARMS

VARIANTS = [a + s for a in ARMS for s in ("", "_Q")]


def evaluate_arm(folder, variant, n):
    cv2.setNumThreads(1)
    if variant in VARIANTS:
        values, digest = replay(folder / variant, "final", folder.name, n, True)
    else:
        _, original, key = source("epoch200", variant, folder.name)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            for path in (original / "maps").glob("*/*.npz"):
                rel = path.relative_to(original / "maps")
                corrected = folder / "corrections" / rel
                target = Path(temp) / "maps" / rel
                target.parent.mkdir(exist_ok=True, parents=True)
                with np.load(corrected if corrected.exists() else path) as z:
                    np.savez(target, final=z[variant if corrected.exists() else key])
            values, digest = replay(Path(temp), "final", folder.name, n, True)
    print(folder.name, variant, [round(x, 4) for x in values], flush=True)
    return dict(maps_sha256=digest, images=n, **dict(zip(FIELDS, values)))


def score(root, output):
    registry = read_csv(ROOT / "research/experiments.csv")
    results = {v: {} for v in ("A", "B", "Q", *VARIANTS)}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for cat in CATEGORIES:
            folder = root / cat
            meta = verify(folder)
            info = json.loads((folder / "inference.json").read_text())
            fixes = {
                str(p.relative_to(folder / "corrections"))
                for p in (folder / "corrections").glob("*/*.npz")
            }
            if info["training"] != sha(folder / "training.json") or fixes != {
                d["image"] for d in info.get("drift", [])
            }:
                raise ValueError(cat)
            for v in ("A", "B", "Q"):
                record = one(registry, protocol="epoch200", category=cat, variant=v)
                if meta["source"] != record["checkpoint_sha256"] or info["images"] != int(
                    record["images"]
                ):
                    raise ValueError(record)
                results[v][cat] = dict(
                    checkpoint_sha256=meta["source"],
                    maps_sha256=record["maps_sha256"],
                    images=info["images"],
                    **{k: float(record[k]) for k in FIELDS},
                )
            if (folder / (output.stem + "_scores.csv")).exists():
                raise FileExistsError("Choose a new report stem for all products")
            variants = list(results) if fixes else VARIANTS
            tasks = {v: pool.submit(evaluate_arm, folder, v, info["images"]) for v in variants}
            for v, future in tasks.items():
                ckpt = meta["arms"][v.split("_")[0]]["sha256"] if v in VARIANTS else meta["source"]
                results[v][cat] = dict(checkpoint_sha256=ckpt, **future.result())
            pd.DataFrame([dict(variant=v, category=cat, **r[cat]) for v, r in results.items()]).to_csv(
                folder / (output.stem + "_scores.csv"), mode="x", index=False
            )
    rows = pd.DataFrame(summarize("sias32", results))
    rows["source"] = rows.variant.map(
        lambda v: "epoch200_original+32" if v in VARIANTS else "epoch200_original"
    )
    rows["localization_source"] = [
        (
            "recomputed"
            if v in VARIANTS or (root / c / "corrections").exists()
            else ("mixed" if c == "macro" else "archived")
        )
        for v, c in zip(rows.variant, rows.category)
    ]
    for suffix in ("", "_Q"):
        for arm in ARMS:
            sub = rows.variant.eq(arm + suffix)
            for control in ARMS[:3]:
                baseline = rows[rows.variant.eq(control + suffix)].set_index("category")
                for k in FIELDS:
                    rows.loc[sub, f"{k}_vs_{control}_pp"] = rows.loc[sub, k] - rows.loc[
                        sub, "category"
                    ].map(baseline[k])
    rows.to_csv(output, mode="x", index=False)
    print(
        rows[rows.category == "macro"][["variant", *FIELDS, "passes_historical_gates"]].to_string(
            index=False
        )
    )
