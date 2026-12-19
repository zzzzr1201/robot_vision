#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练入口（默认就是区域二 YOLOv8n@128 那套）。

等价于：
    python train_yolov8_board.py --epochs 80 --tag v8n128

用法（数据集和预训练权重不在仓库里，用 --data/--base 指定）：
    python train.py                       # 用默认路径训练 80 轮
    python train.py --epochs 3 --tag smoke
    python train.py --resume              # 断了接着跑
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "train_yolov8_board.py"

if __name__ == "__main__":
    if "--epochs" not in sys.argv:
        sys.argv += ["--epochs", "80"]
    if "--tag" not in sys.argv:
        sys.argv += ["--tag", "v8n128"]
    args = sys.argv[1:]
    sys.argv = [str(TARGET)] + args
    runpy.run_path(str(TARGET), run_name="__main__")
