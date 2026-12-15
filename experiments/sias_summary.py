"""Role-balanced analysis and image-cluster bootstrap for the SIAS precheck."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.sias_probe import CATEGORIES, SEED

KEYS = ["category", "role"]
MEASURES = ["conditional_iou", "conditional_recall", "conditional_support", "conditional_covered",
            "random_iou", "frequency_iou", "union_iou", "unaligned_iou", "majority_iou", "union_full_iou"]
MIN_IMAGES = 10


def rho(x, y):
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return spearmanr(x, y).statistic


def describe(frame):
    groups = []
    for (cat, role), group in frame.groupby(KEYS):
        c = group.agreement
        y = group.conditional_iou
        rank = c.rank(pct=True)
        low, high = y[rank <= 1/3], y[rank > 2/3]
        split_rho = .5 * (rho(group.agreement_a, group.iou_b) + rho(group.agreement_b, group.iou_a))
        groups.append(dict(category=cat, role=role, n=len(group), images=group.image.nunique(),
                           **group[MEASURES].mean().to_dict(), agreement=c.mean(),
                           rho=rho(c, y), split_rho=split_rho, entropy_rho=rho(group.concentration, y),
                           majority_rho=rho(c, group.majority_iou), recall_rho=rho(c, group.conditional_recall),
                           low=low.mean(), high=high.mean(), gap=high.mean()-low.mean(),
                           iou_q10=y.quantile(.1), iou_q90=y.quantile(.9)))
    return pd.DataFrame(groups)


def balanced(table):
    means = table.groupby("category").mean(numeric_only=True)
    means["roles"] = table.groupby("category").size().astype(float)
    means["n"] = table.groupby("category").n.sum().astype(float)
    means = means.drop(columns="images")
    if len(means) == len(CATEGORIES):
        means.loc["macro"] = means.mean()
        means.loc["macro", ["n", "roles"]] = table.n.sum(), len(table)
    return means


def bootstrap(frame, reps=2000):
    # Resample original images jointly across all roles and edits. Keep the
    # empirical rank transforms and confidence cut points fixed within role.
    rng = np.random.default_rng(SEED)
    results = {}
    for cat, category in frame.groupby("category"):
        images = category.image.unique()
        weights = rng.multinomial(len(images), np.full(len(images), 1/len(images)), size=reps)
        estimates = []
        for _, group in category.groupby("role"):
            if group.image.nunique() < MIN_IMAGES:
                continue
            x = group.agreement.rank(pct=True)
            y = group.conditional_iou
            r = y.rank(pct=True)
            z = pd.DataFrame(dict(n=1., x=x, y=r, xx=x*x, yy=r*r, xy=x*r,
                                  high=(x > 2/3).astype(float), low=(x <= 1/3).astype(float),
                                  high_y=y*(x > 2/3), low_y=y*(x <= 1/3),
                                  freq=y-group.frequency_iou, rand=y-group.random_iou,
                                  aligned=y-group.unaligned_iou))
            for side, other in (("a", "b"), ("b", "a")):
                first = group["agreement_"+side].rank(pct=True)
                second = group["iou_"+other].rank(pct=True)
                z[side+"x"] = first
                z[side+"y"] = second
                z[side+"xx"] = first**2
                z[side+"yy"] = second**2
                z[side+"xy"] = first*second
            by_image = z.groupby(group.image).sum().reindex(images, fill_value=0)
            sums = pd.DataFrame(weights @ by_image.to_numpy(), columns=z.columns)
            def correlation(prefix):
                xsum, ysum = sums[prefix+"x"], sums[prefix+"y"]
                cov = sums[prefix+"xy"] - xsum*ysum/sums.n
                var_x = sums[prefix+"xx"] - xsum**2/sums.n
                var_y = sums[prefix+"yy"] - ysum**2/sums.n
                return cov / np.sqrt((var_x*var_y).where((var_x > 1e-10) & (var_y > 1e-10)))

            estimates.append(pd.DataFrame(dict(
                rho=correlation(""), split_rho=(correlation("a")+correlation("b"))/2,
                gap=sums.high_y/sums.high - sums.low_y/sums.low,
                delta_alignment=sums.aligned/sums.n,
                delta_frequency=sums.freq/sums.n, delta_random=sums.rand/sums.n)))
        if estimates:
            results[cat] = pd.concat(estimates).groupby(level=0).mean()
    if len(results) == len(CATEGORIES):
        results["macro"] = pd.concat(results.values()).groupby(level=0).mean()
    return pd.DataFrame([dict(category=k, metric=m, low=v[m].quantile(.025), high=v[m].quantile(.975))
                         for k, v in results.items() for m in v])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    data = pd.concat([pd.read_csv(out/(cat+".csv"), dtype={"image":str}) for cat in CATEGORIES],
                     ignore_index=True)
    data.groupby(KEYS+["status"]).size().unstack(fill_value=0).to_csv(out/"coverage.csv")
    valid = data[data.status=="ok"].copy()
    if valid.duplicated(["category", "case"]).any():
        raise ValueError("Repeated case")
    frames = {"all":valid,
              "stable":valid[(valid.stable==1) & (valid.alignment >= valid.groupby(KEYS).alignment.transform("median"))],
              "one_per_image_role":valid.sample(frac=1, random_state=SEED).drop_duplicates(KEYS+["image"])}
    for label, frame in frames.items():
        stats = describe(frame)
        stats.to_csv(out/f"{label}_roles.csv", index=False)
        eligible = stats[stats.images >= MIN_IMAGES]
        summary = balanced(eligible)
        included = frame.merge(eligible[KEYS], on=KEYS, validate="many_to_one")
        summary["images"] = included.groupby("category").image.nunique()
        if "macro" in summary.index:
            summary.loc["macro","images"] = summary.images.sum()
        summary.to_csv(out/f"{label}_products.csv")
        bootstrap(frame).to_csv(out/f"{label}_intervals.csv", index=False)
        print(label, "eligible roles", len(eligible))
        print(summary[["n","conditional_iou","random_iou","frequency_iou","rho","gap"]].round(4).to_string())
    print("pooled", rho(valid.agreement, valid.conditional_iou))


if __name__ == "__main__":
    main()
