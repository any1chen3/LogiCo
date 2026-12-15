"""Predict synthetic deletion recovery quality without access to the removed mask."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from experiments.sias_probe import CATEGORIES, SEED
from experiments.sias_summary import KEYS, MIN_IMAGES

VOTES = ["agreement", "peak", "concentration", "support", "majority", "area_ratio", "area_std", "top_mass"]
CONTEXT = ["alignment", "visible_count", "visible_area", "available", "nearest",
           "mean_cost", "spread", "collision", "warp_shift"]
MODELS = {"role_count": ["visible_count"], "role_agreement": ["agreement"],
          "vote_only": VOTES, "full": VOTES + CONTEXT}
METHODS = ["role_mean", "agreement", *MODELS, "shuffled"]
REPS = 2000


def fit(frame, fields, target):
    # Categories and roles are shared covariates, never per-product hyperparameters.
    x = frame[fields].copy()
    x = x.join(pd.get_dummies(frame.category + "/" + frame.role, dtype=float))
    weight = 1 / (frame.groupby(KEYS).image.transform("size") *
                  frame.groupby("category").role.transform("nunique"))
    forest = RandomForestRegressor(n_estimators=160, min_samples_leaf=8, max_depth=10,
                                   random_state=SEED, n_jobs=2)
    forest.fit(x, frame[target], sample_weight=weight)
    return forest


def predict(model, frame, fields):
    x = frame[fields].join(pd.get_dummies(frame.category + "/" + frame.role, dtype=float))
    return model.predict(x.reindex(columns=model.feature_names_in_, fill_value=0.))


def score_models(fit_data, query, out):
    means = fit_data.groupby(KEYS).iou.mean()
    pred = query.copy()
    pred["role_mean"] = means.reindex(pd.MultiIndex.from_frame(query[KEYS])).to_numpy()
    if pred.role_mean.isna().any():
        raise ValueError("Unseen category/role")
    for name, fields in MODELS.items():
        model = fit(fit_data, fields, "iou")
        pred[name] = predict(model, query, fields)
        if name == "full":
            joblib.dump(model, out/"quality.joblib", compress=3)
    rng = np.random.default_rng(SEED)
    pred["shuffled"] = pred.groupby(["split", *KEYS]).full.transform(lambda x: rng.permutation(x))
    # With disjoint references, predict IoU on the other half. Only features
    # computed on the input half are allowed; no pooled alignment or context.
    for side, other in (("a","b"), ("b","a")):
        fields = [side+"_"+field for field in VOTES]
        model = fit(fit_data, fields, "iou_"+other)
        pred["cross_"+side] = predict(model, query, fields)
    return pred


def summarize_group(group, method, draws, target="iou"):
    # First row gives the point estimate. Other rows resample source images
    # with shared bootstrap weights, retaining the original ranks and tertiles.
    x, y = group[method], group[target]
    rank = x.rank(pct=True)
    r = y.rank(pct=True)
    # Share tied predictions equally across the boundary of each third.
    third = len(x)/3
    ties = x.groupby(x).transform("size")
    hi = ((third + 1 - x.rank(method="min", ascending=False))/ties).clip(0,1)
    lo = ((third + 1 - x.rank(method="min"))/ties).clip(0,1)
    count = group.visible_count
    within_x = x.groupby(count).rank(pct=True)
    within_y = y.groupby(count).rank(pct=True)
    wx = within_x - within_x.groupby(count).transform("mean")
    wy = within_y - within_y.groupby(count).transform("mean")
    diff = x-y
    z = pd.DataFrame(dict(n=1., x=rank, y=r, xx=rank**2, yy=r**2, xy=rank*r,
                          high=hi.astype(float), low=lo.astype(float), high_y=y*hi, low_y=y*lo,
                          mae=diff.abs(), mse=diff**2, bias=diff, recall=group.recall.rank(pct=True),
                          wx2=wx**2, wy2=wy**2, wxy=wx*wy))
    z["xrec"] = rank*z.recall
    z["rec2"] = z.recall**2
    by_image = z.groupby(group.image).sum().reindex(draws.columns, fill_value=0)
    s = pd.DataFrame(draws.to_numpy() @ by_image.to_numpy(), columns=z.columns)
    vx = s.xx-s.x**2/s.n
    vy = s.yy-s.y**2/s.n
    vr = s.rec2-s.recall**2/s.n
    corr = (s.xy-s.x*s.y/s.n) / np.sqrt((vx*vy).where((vx>1e-10)&(vy>1e-10)))
    rec = (s.xrec-s.x*s.recall/s.n) / np.sqrt((vx*vr).where((vx>1e-10)&(vr>1e-10)))
    within = s.wxy / np.sqrt((s.wx2*s.wy2).where((s.wx2>1e-10)&(s.wy2>1e-10)))
    return pd.DataFrame(dict(rho=corr, within_count=within, mae=s.mae/s.n, mse=s.mse/s.n, bias=s.bias/s.n,
                             gap=s.high_y/s.high-s.low_y/s.low, recall_rho=rec))


def report(frame, split, out):
    rng = np.random.default_rng(SEED)
    estimates, by_role = {}, []
    for cat, group in frame.groupby("category"):
        images = group.image.unique()
        draws = pd.DataFrame(rng.multinomial(len(images), np.full(len(images),1/len(images)), size=REPS),
                             columns=images)
        draws.loc[0] = 1
        role_tables = []
        for role, subset in group.groupby("role"):
            if subset.image.nunique() < MIN_IMAGES:
                continue
            tables = {m:summarize_group(subset, m, draws) for m in METHODS}
            for label, method in (("cross_votes","cross_"), ("cross_agreement", "")):
                a = summarize_group(subset, method+"a" if method else "a_agreement", draws, "iou_b")
                b = summarize_group(subset, method+"b" if method else "b_agreement", draws, "iou_a")
                tables[label] = (a+b)/2
            for method, table in tables.items():
                by_role.append(dict(category=cat, role=role, method=method, n=len(subset),
                                    images=subset.image.nunique(), **table.iloc[0].to_dict()))
            role_tables.append(pd.concat(tables, axis=1))
        if not role_tables:
            raise ValueError(f"No eligible roles in {cat}")
        estimates[cat] = pd.concat(role_tables).groupby(level=0).mean()
    # A constant predictor has no Spearman correlation. Do not silently
    # compare its variable-role subset to a five-category ranking average.
    estimates["macro"] = pd.concat(estimates.values()).groupby(level=0).mean()
    for table in estimates.values():
        for method in ("role_mean", "role_count"):
            table[(method,"rho")] = np.nan
            table[(method,"within_count")] = np.nan
            table[(method,"recall_rho")] = np.nan
    rows = []
    for cat, table in estimates.items():
        for method in table.columns.levels[0]:
            rows.append(dict(category=cat, method=method, **table[method].iloc[0].to_dict()))
        for method, baseline in (("full","agreement"), ("full","role_agreement"), ("full","role_count"),
                                 ("full","role_mean"), ("full","vote_only"), ("cross_votes","cross_agreement")):
            delta = table[method] - table[baseline]
            row = dict(category=cat, method=method+"-minus-"+baseline, **delta.iloc[0].to_dict())
            for column in ("rho","within_count","mae","mse","gap"):
                row[column+"_lo"], row[column+"_hi"] = delta[column].iloc[1:].quantile([.025,.975])
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/f"{split}_summary.csv", index=False)
    pd.DataFrame(by_role).to_csv(out/f"{split}_roles.csv", index=False)
    print(split, summary[summary.category=="macro"][["method","rho","mae","gap","recall_rho"]].round(4).to_string(index=False))


def calibration(frame, out):
    rows = []
    for split, group in frame.groupby("split"):
        weights = 1 / (group.groupby(KEYS).image.transform("size") *
                       group.groupby("category").role.transform("nunique"))
        for method in ("full", "role_mean", "role_agreement", "agreement"):
            bins = np.minimum((group[method]*10).astype(int), 9)
            for bucket, subset in group.groupby(bins):
                w = weights.loc[subset.index]
                rows.append(dict(split=split, method=method, lower=bucket/10,
                                 cases=len(subset), weight=w.sum()/weights.sum(),
                                 predicted=np.average(subset[method], weights=w),
                                 observed=np.average(subset.iou, weights=w)))
    pd.DataFrame(rows).to_csv(out/"calibration.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    data = pd.concat([pd.read_csv(folder/(cat+".csv"),dtype={"image":str}) for cat in CATEGORIES],
                     ignore_index=True)
    data.groupby(["split", *KEYS, "status"]).size().unstack(fill_value=0).to_csv(folder/"coverage.csv")
    ok = data[data.status=="ok"]
    train = ok[ok.split=="fit"]
    query = ok[ok.split.isin(["confirm","validation"])]
    predictions = score_models(train, query, folder)
    calibration(predictions, folder)
    predictions.to_csv(folder/"predictions.csv", index=False)
    for split, frame in predictions.groupby("split"):
        report(frame, split, folder)
        stable = frame[(frame.stable==1) & (frame.alignment>=frame.groupby(KEYS).alignment.transform("median"))]
        report(stable, split+"_stable", folder)


if __name__ == "__main__":
    main()
