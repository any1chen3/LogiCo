# 免训练组件替代实验记录

五类各自使用历史 best 权重，CRN/SRN 共用已保存的输出。组件分支只用各类别正常训练图建库、正常验证图校准。最终热图的最高 0.5% 像素均值作为唯一图像分数。

| 版本 | 实现入口 | 相对上版的改变与假设 |
|---|---|---|
| C0 | five_component_replacement.py，a441ade | 按其他组件的数量与中心检索 7 个正常参考。同类中心距离匹配，正常验证热图上尾均值和标准差校准。 |
| S | five_shape_calibration.py，shape | 基于 C0 增加面积及两个形状主轴尺度。三项取对数，按同类训练标准差缩放。形状距离是三个绝对差之和除以 9，与位置代价取欧氏范数。假设长度证据有助于长螺丝、短电缆。 |
| R | five_shape_calibration.py，role | 保留 C0 位置匹配。每一语义类别使用正常验证图峰值的中位数和第 95 百分位校准，分母下限 0.05，再融合各角色热图。假设正常组件的高响应可以得到抑制。此改动同时改变统计粒度及标度。 |
| SR | five_shape_calibration.py，both | 将 S 与 R 同时启用，检验形状证据在按角色校准后还能否改善定位。 |

同一轮参数在五类中固定。以五类平均 iAUROC 达到原版水平、逻辑 AUC-sPRO 超过关闭 SMD 为工作目标，同时报告结构定位和各类别的代价。已有测试结果参与了研究方向选择，这批结果用于探索。

控制组结果位于 saved_results/five_component_replacement；各版结果位于 saved_results/five_shape_calibration/<类别>/<版本>/result.json。
