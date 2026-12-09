"""Report paired aggregate metrics and the screw donor intervention diagnostics."""
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
from instance_attention_probe import OUT, ROOT, VARIANTS

CORE = ["mean_iauroc","logical_spro","structural_spro"]
table = pd.read_csv(OUT/"comparison.csv")
ledger = pd.read_csv(ROOT/"saved_results/five_shape_calibration/by_category.csv").query('variant=="configuration"').set_index("category")
summary = table.groupby("variant")[CORE].mean().loc[list(VARIANTS)]
baseline = table.query('variant=="Q"').set_index("category")
assert baseline.images.sum()==1568 and len(table)==15
print("Q baseline drift (pp)",(baseline[CORE]-ledger[CORE]).abs().max().to_dict())
summary.to_csv(OUT/"macro.csv")
diff = table.set_index(["category","variant"])[CORE].unstack()
delta = diff.xs("instance",level=1,axis=1)-diff.xs("Q",level=1,axis=1)
delta.to_csv(OUT/"by_category_delta.csv")
screw = OUT/"screw_bag"
scores = pd.read_csv(screw/"scores.csv")
scores["group"] = scores.image_path.map(lambda p: Path(p).parent.name)
scores["image"] = scores.image_path.map(lambda p: Path(p).name)
normal = scores[scores.group=="good"]
long = scores[scores.group=="logical_anomalies"].copy()
for k in VARIANTS:
    gaps = long[k].to_numpy()[:,None]-normal[k].to_numpy()[None,:]
    long[k+"_wins"] = ((gaps>0)+.5*(gaps==0)).sum(1)
donors = pd.read_csv(screw/"donors.csv")
donors["target_minus_random"] = donors.instance-donors.random
per_image = donors.groupby(["group","image"]).agg(donors=("donor","size"),mean_delta=("target_minus_random","mean"),mean_target=("instance","mean"),mean_random=("random","mean")).reset_index()
per_image.to_csv(OUT/"per_image_donor.csv",index=False)
gt_root=ROOT/"data/mvtec_loco/screw_bag/ground_truth/logical_anomalies"
def is_long(image):
    for channel in (gt_root/Path(image).stem).glob("*.png"):
        with Image.open(channel) as labels:
            if np.asarray(labels).max()==255:
                return True
    return False
long=long[long.image.map(is_long)].copy()
long["donor_probe_eligible"]=long.image.isin(per_image.query('group=="logical_anomalies"').image)
long.to_csv(OUT/"long_scores.csv",index=False)
# A common threshold, calibrated on half of the saved normal images for diagnostic use only.
fp=[]
for cat in baseline.index:
    paths=sorted((OUT/cat/"maps/good").glob("*.npz"))
    def heat(p,k):
        with np.load(p) as maps:return maps[k]
    cut=np.quantile(np.stack([heat(p,"Q") for p in paths[::2]]),.99)
    for k in VARIANTS:
        fp.append(dict(category=cat,variant=k,threshold=cut,held_out=len(paths[1::2]),fp_percent=100*np.mean([np.mean(heat(p,k)>cut) for p in paths[1::2]])))
pd.DataFrame(fp).to_csv(OUT/"normal_fp.csv",index=False)
print(summary,delta,per_image.groupby("group")[["mean_delta","mean_target","mean_random"]].agg(["mean","median","count"]),long[long.image.isin(["004.png","013.png","014.png","015.png"])][["image","Q_wins","instance_wins","random_wins"]],pd.DataFrame(fp).pivot(index="category",columns="variant",values="fp_percent"),sep="\n")

