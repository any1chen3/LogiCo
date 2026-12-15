"""Compare negative pixels at Q's fixed 1% FPR threshold and draw mask diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.sias_fusion import ROOT, RUN, CATEGORIES, GROUPS, DefectsConfig, read_maps, source

CASES = [
    ("splicing_connectors", "logical", "038.png", "连接器 038  ·  缺连接器"),
    ("pushpins", "structural", "073.png", "图钉 073  ·  正面弯曲"),
    ("screw_bag", "logical", "000.png", "螺丝袋 000  ·  螺丝过长"),
    ("screw_bag", "logical", "001.png", "螺丝袋 001  ·  螺丝过长"),
]


def draw(out, cases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "Microsoft YaHei", "text.color": "#172a43", "font.size": 12})
    fig, axes = plt.subplots(4, 3, figsize=(13, 12.8))
    fig.subplots_adjust(left=0.035, right=0.965, bottom=0.045, top=0.87, hspace=0.38, wspace=0.09)
    fig.text(0.035, 0.962, "加回 SMD 后，哪些像素越过了阈值？", weight="bold", fontsize=23)
    fig.text(
        0.035,
        0.931,
        "按产品和异常组分别取 1% 假阳率阈值。中列沿用左列阈值，右列重新匹配 1% 假阳率。",
        color="#425972",
    )
    colors = ["#e3eaf1", "#ef7751", "#354c84", "#007e76"]
    legend = ["标注外低分", "标注外误报", "缺陷漏检", "缺陷命中"]
    fig.legend(
        handles=[Patch(color=c, label=s) for c, s in zip(colors, legend)],
        ncol=4,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.75, 0.968),
    )
    for col, title in enumerate(["Q", "S3＋Q  ·  固定 Q 阈值", "S3＋Q  ·  重新取阈值"]):
        fig.text(0.035 + col * 0.319, 0.892, title, weight="bold", fontsize=15)
    for row, (cat, kind, name, desc) in enumerate(CASES):
        gt, q, s, old, new = cases[(cat, kind, name)]
        for col, (a, v) in enumerate([(q, old), (s, old), (s, new)]):
            ax = axes[row, col]
            pos = a > v
            ax.imshow(
                2 * gt.astype("uint8") + pos,
                cmap=ListedColormap(colors),
                vmin=0,
                vmax=3,
                interpolation="nearest",
            )
            ax.contour(gt.astype(float), levels=[0.5], colors="#102544", linewidths=1)
            ax.axis("off")
            ax.set_title(desc if col == 0 else f"阈值  {v:.2f}", fontsize=12, loc="left", pad=5)
            if col == 0:
                ax.set_title(f"{v:.2f}", loc="right", fontsize=12, pad=5)
            ax.text(
                0,
                -0.105,
                f"标注外误报 {100*pos[~gt].mean():.1f}%    缺陷覆盖 {100*pos[gt].mean():.1f}%",
                transform=ax.transAxes,
                fontsize=11,
            )
    fig.text(
        0.035,
        0.009,
        "缺陷覆盖为该图实际缺陷像素命中率，未做 sPRO 饱和处理。深色轮廓为真实标注。",
        fontsize=10,
    )
    fig.savefig(out / "examples.png", dpi=120)
    plt.close(fig)


def main(out):
    cv2.setNumThreads(1)
    stats = pd.read_csv(out / "thresholds.csv")
    cut = stats[stats.fpr == 0.01].set_index(["category", "kind"])
    registry = pd.read_csv(RUN / "results.csv").set_index(["category", "variant"])
    cases = {}
    rows = []
    for cat in CATEGORIES:
        data = ROOT / "data/mvtec_loco" / cat
        conf = DefectsConfig.create_from_list(json.loads((data / "defects_config.json").read_text()))
        refs = {a: source("epoch200", a, cat)[1:] for a in ("A", "Q")}
        digests = {k: hashlib.sha256() for k in ("A", "Q", "U_Q", "S3_Q")}
        for p in sorted((data / "test").glob("*/*.png")):
            group = p.parent.name
            rel = Path(group) / (p.stem + ".npz")
            fix = RUN / cat / "corrections" / rel
            maps = {}
            for k, h in digests.items():
                if k in refs:
                    src, key = refs[k]
                    path = fix if fix.exists() else src / "maps" / rel
                    key = k if fix.exists() else key
                else:
                    path, key = RUN / cat / k / "maps" / rel, "final"
                with np.load(path) as z:
                    maps[k] = z[key]
                h.update(f"{group}/{p.name}:{maps[k].dtype}".encode())
                h.update(maps[k].tobytes())
            gt, base = read_maps([str(p)], [maps["Q"]], cat, conf)
            q = base[0].np_array
            mask = gt[0].get_or_over_channels() if gt[0] is not None else np.zeros(q.shape, bool)
            # A and Q share the identical reconstruction result. Max with Q
            # simulates adding the original SMD at the fixed Q threshold.
            augmented = {
                k: cv2.resize(np.maximum(m, maps["Q"]), q.shape[::-1])
                for k, m in maps.items()
                if k != "Q"
            }
            for subset in GROUPS if group == "good" else [group]:
                kind = subset.split("_")[0]
                old, new = cut.loc[(cat, kind), ["threshold_Q", "threshold_S3_Q"]].astype("float32")
                if (cat, kind, p.name) in [x[:3] for x in CASES] and group != "good":
                    cases[(cat, kind, p.name)] = (mask, q, augmented["S3_Q"], old, new)
                below = (~mask) & (q <= old)
                r = dict(
                    category=cat,
                    kind=kind,
                    image=p.name,
                    origin="good" if group == "good" else "outside",
                )
                for k, m in augmented.items():
                    r["A_Q" if k == "A" else k] = np.count_nonzero((m > old) & below)
                rows.append(r)
        for arm, h in digests.items():
            if h.hexdigest() != registry.loc[(cat, arm), "maps_sha256"]:
                raise ValueError((cat, arm))
        print(cat, flush=True)
    keys = ["category", "kind", "image", "origin"]
    controls = pd.DataFrame(rows).set_index(keys).sort_index()
    fp = pd.read_csv(out / "false_positives.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(controls.index, fp.index)
    np.testing.assert_array_equal(controls.S3_Q, fp.added_at_Q)
    draw(out, cases)
    controls.to_csv(out / "controls.csv", mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
