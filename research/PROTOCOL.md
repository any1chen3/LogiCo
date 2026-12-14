# LogiCo 五类实验协议

在仓库根目录使用 logico 环境，当前机器可用 E:/anaconda3/envs/logico/python。

## 评估

```powershell
python -m experiments.evaluate --protocol best
python -m experiments.evaluate --protocol epoch200 --verify-weights --output saved_results/epoch200_review.csv
```

- best 使用原监督历史选优权重。epoch200 固定 200 轮，含原监督和并集监督。195/200 择优仅属历史记录，不能并入上述任一组。
- A 启用 SMD，B 在推理时关闭 SMD，Q 在 B 上加入配置图，QL 增加长度统计。union_ 前缀指并集监督权重，AQ 在 A 上加入 Q，BQ 在 B 上加入 Q。比较基线 A、B、Q 始终取同协议的原监督版本。
- 默认逐图复算 iAUROC，并核对检查点元数据、五类样本和热图内容摘要。定位值读取对应历史记录并与 experiments.csv 核对。--verify-weights 额外读取实际检查点。--recompute-localization 用全部热图和 GT 重新计算定位并比对原值，运行时间较长。--output 仅接受新文件名。核对失败时先查来源，不能直接刷新指纹。
- 每图取 256×256 最终热图最高 0.5% 像素均值。分别计算逻辑异常对正常和结构异常对正常的 AUROC，再等权平均。AU-sPRO 的 FPR 上限为 0.05，采样种子为 1，曲线细化距离 0.001，最多 10 步。每类等权。定位均值为派生项。
- 同一版本须同时达到历史 A 的平均 iAUROC，且逻辑 AU-sPRO 严格超过历史 B。门槛取 saved_results/five_shape_calibration/ledger.csv 未舍入值并核对归档。结构定位和逐类损益必须报告。固定轮次差值用于公平比较，历史验收目标单列。
- 使用 train/good 建库，validation/good 校准。固定数据、种子、融合、读出与选轮。测试参与方向选择的结果归入探索。正式结论需另行独立复验。

## 新候选

在同一命令追加 --candidate <运行目录>。每类按 <类别>/maps/<测试组>/<图号>.npz 保存最终图，数组名 final。目录中须包含 manifest.json。下例省略其余四类，实际必须提供五类。检查点路径相对运行目录或使用绝对路径。历史选优协议的每类记录需提供 selection 为 historical_best。候选的实际权重需匹配 SHA-256，轮次、选轮和监督来源由生成方登记，普通权重本身无法证明这些信息。

```json
{
  "protocol": "epoch200",
  "supervision": "original",
  "categories": {
    "breakfast_box": {
      "checkpoint": "breakfast_box/LogiCo_epoch_200_ckpt.pkl",
      "sha256": "<实测 SHA-256>",
      "epoch": 200
    }
  }
}
```

候选始终从同一组最终热图计算全部三项指标，输出逐类和宏平均及相对 A、B、Q 的百分点差。用独立运行目录保存输出和配置，研究记录写明 Git 提交、训练种子、数据来源、校准和融合。基线与候选的资格由各自协议决定。

## 训练与恢复

```powershell
python train_logico.py --dataset mvtec_loco --category breakfast_box --delete_gt original --fixed_epoch_only --save_training_state --seed 42 --save_dir saved_results/experiments/<新运行名>
```

将 <新运行名> 换成新目录名。并集监督显式用 --delete_gt occurrence_union。固定轮次模式只读取训练及正常验证集，每个评估周期保存推理权重和可选的 training_state.pt。后者保存分支状态、AdamW、调度器、轮次及 Python、NumPy、PyTorch CPU/CUDA 随机状态。恢复时给同一命令追加 --resume，仅加载可信本地文件。使用相同输入、缓存、设备和软件环境。中途停止从最近保存的完整周期重跑。组件修正专用训练和历史推理权重没有此恢复能力。

旧训练命令仍遵循 YAML 默认并集标签并可按测试集选择 best。复现旧结果时优先使用已有检查点。历史独立随机流无法靠旧 seed 重建。
