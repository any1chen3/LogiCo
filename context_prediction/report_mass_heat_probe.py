"""Summarize attention-strength fusion, including held-out normals and screw 013."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from mass_heat_probe import ROOT,OUT,CATS,MODES,METRICS


def main():
    t=pd.read_csv(OUT/"by_category.csv")
    assert len(t)==15 and t.query('variant=="Q"').images.sum()==1568
    macro=pd.read_csv(OUT/"macro.csv").set_index("variant")
    ledger=pd.read_csv(ROOT/"saved_results/five_shape_calibration/ledger.csv").set_index("variant")
    differences=[]
    for mode in MODES:
        for ref in ["A","B","configuration"]:
            diff=macro.loc[mode,METRICS]-ledger.loc[ref,METRICS]
            differences.append(dict(variant=mode,reference=ref,**diff.to_dict()))
    pd.DataFrame(differences).to_csv(OUT/"reference_deltas.csv",index=False)
    cats=t.set_index(["category","variant"])[METRICS].unstack()
    delta=cats.xs("aligned",axis=1,level=1)-cats.xs("Q",axis=1,level=1)
    delta.to_csv(OUT/"category_delta.csv")
    fp=[]; solo=[]
    for cat in CATS:
        val=pd.read_csv(OUT/cat/"validation_fp.csv").groupby("mode").fp_pct.mean()
        s=pd.read_csv(OUT/cat/"scores.csv")
        good=s[s.image_path.map(lambda p:Path(p).parent.name=="good")]
        for mode in MODES:
            fp.append(dict(category=cat,mode=mode,val_fp=val[mode],test_good_fp=good[mode+"_fp_pct"].mean()))
        solo.append(dict(category=cat,iauroc=100*json.loads((OUT/cat/"signal_detection.json").read_text())["mean-iAUC"]))
    fp=pd.DataFrame(fp);fp.to_csv(OUT/"normal_fp.csv",index=False)
    solo=pd.DataFrame(solo);solo.to_csv(OUT/"signal_iauroc.csv",index=False)
    s=pd.read_csv(OUT/"screw_bag/scores.csv")
    s["group"]=s.image_path.map(lambda p:Path(p).parent.name)
    good=s[s.group=="good"]
    rows=[]
    for image in ["004","013","014","015"]:
        r=s[(s.group=="logical_anomalies") & (s.image_path.map(lambda p:Path(p).stem)==image)].iloc[0]
        gtpath=ROOT/"data/mvtec_loco/screw_bag/ground_truth/logical_anomalies"/image
        gt=np.maximum.reduce([np.asarray(Image.open(p))>0 for p in gtpath.glob("*.png")])
        with np.load(OUT/"screw_bag/maps/logical_anomalies"/(image+".npz")) as f:
            for mode in [*MODES,"signal"]:
                heat=cv2.resize(f[mode],gt.shape[::-1])
                gain=heat-cv2.resize(f["Q"],gt.shape[::-1]) if mode!="signal" else None
                rows.append(dict(image=image,mode=mode,score=r[mode],normal_wins=(good[mode]<r[mode]).sum()+.5*(good[mode]==r[mode]).sum(),
                                 gt_mean=heat[gt].mean(),outside_mean=heat[~gt].mean(),gt_gain=gain[gt].mean() if gain is not None else None))
    examples=pd.DataFrame(rows);examples.to_csv(OUT/"long_screws.csv",index=False)
    print(macro,delta,fp.groupby("mode")[["val_fp","test_good_fp"]].mean(),solo,examples.query('image=="013"'),sep="\n")
    html='<meta charset="utf-8"><title>注意力读取强度热图</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:30px auto}td,th{padding:4px 10px}</style><h1>读取强度热图与 Q 融合</h1><p>五类同参，冻结模型。各头取 log(1+权重和)，用按文件名交替拆分的正常验证图拟合第 5、50、95 百分位，各头双侧偏差以对应半区间宽度标准化，分母下限 0.01；各头各层等权。将强度图的正常 99 分位匹配 Q 的正常 99 分位，逐像素取最大。对照将强度图循环平移，逐图固定随机种子序列。原 Q 沿用既有正常校准。测试 Q 使用保存的正式热图。</p>'
    for title,df in [('五类等权（%）',macro),('融合减 Q（百分点）',delta),('正常图背景误报（%）',fp),('强度图单独检测（%）',solo),('长螺丝排序与标注区响应',examples)]:
        html+='<h2>'+title+'</h2>'+df.to_html(float_format=lambda v:f'{v:.4f}')
    (OUT/"index.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
