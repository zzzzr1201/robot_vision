# 区域二训练记录 · smoke

- 时间：2026-11-23 21:17:02
- 数据集：`D:\robot_vision\dataset\zone2\data.yaml`
- 输入 320×320，batch 8，epochs 3，device 0
- 训练耗时：7.6 分钟

| 指标 | 值 |
|---|---|
| mAP@50 | 0.9950 |
| mAP@50-95 | 0.9898 |
| Precision | 0.9996 |
| Recall | 1.0000 |
| 板端模型 | `D:\robot_vision\weights\zone2_int8.tflite` (2.72 MB) |

> 合成数据上的指标不能当比赛成绩，实拍数据到位后必须重训并重测。
