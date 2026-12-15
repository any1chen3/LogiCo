"""Diagnostic figure for the SIAS normal-only probe."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from experiments.sias_probe import CATEGORIES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    products = pd.read_csv(out/"all_products.csv").set_index("category")
    intervals = pd.read_csv(out/"all_intervals.csv").set_index(["metric","category"])
    labels = ["早餐盒", "果汁瓶", "图钉", "螺丝袋", "连接器", "五类等权"]
    names = [*CATEGORIES, "macro"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.3))
    fig.subplots_adjust(left=.085, right=.975, bottom=.22, top=.76, wspace=.27)
    fig.text(.028,.912,"缺件位置能否恢复？", fontsize=20, weight="bold", color="#162c49")
    fig.text(.028,.847,"正常验证集合成删除   /   2,431 个有效案例   /   各产品内按组件角色等权", fontsize=11, color="#4e6279")
    y = np.arange(6)
    for ax in axes:
        ax.set_yticks(y, labels)
        ax.set_ylim(5.5,-.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dbe2ec", linewidth=.7)
        ax.axhspan(4.55,5.48, color="#edf4fa", zorder=-1)
    left, right = axes
    left.set_title("相同预测面积下的恢复 IoU（%）", loc="left", pad=12)
    for field,offset,color,label in [("conditional_iou",-.22,"#126b78","条件参考"),
                                     ("random_iou",0,"#81b9b7","随机参考"),
                                     ("frequency_iou",.22,"#c7ccd7","全库频率")]:
        scores = products.loc[names,field].to_numpy()*100
        left.barh(y+offset, scores, .20, color=color, label=label)
        if field == "conditional_iou":
            for pos, value in enumerate(scores):
                left.text(value+1, pos+offset, f"{value:.1f}", va="center", fontsize=9)
    left.set_xlim(0,62)
    right.set_title("角色内一致性与恢复 IoU 的相关性", loc="left", pad=12)
    right.axvline(0, color="#8290a3", lw=1)
    for field,offset,color,label in [("rho",-.12,"#126b78","共用 16 张参考"),
                                     ("split_rho",.12,"#bc5c2f","分开 8 + 8 张")]:
        ci = intervals.loc[field].loc[names]
        right.hlines(y+offset, ci.low, ci.high, color=color, lw=1.6)
        right.scatter(products.loc[names,field],y+offset,color=color,label=label,s=35)
    right.set_xlim(-.29,.48)
    for ax in axes:
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.1),ncol=3,fontsize=9,frameon=False)
    fig.text(.028,.034,"右图为 Spearman 相关系数，横线为按原图重采样的近似 95% 区间。左图衡量合成缺件的空间恢复能力。",fontsize=9,color="#4e6279")
    fig.savefig(out/"diagnosis.png",dpi=150)


if __name__ == "__main__":
    main()
