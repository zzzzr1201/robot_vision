#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""probe_robust.py —— 对同一张真实照片做小幅扰动，看模型置信度是不是"脆"

为什么需要它：实测 `runs\\yolo_now.jpg` 蓝类 0.577、而板子刚拍的 `runs\\yolo_now2.jpg`
几乎同一幅画面（两半区域色差 <4 灰阶）蓝类只有 **0.022**。两张图肉眼看不出区别，
说明置信度对**取景/清晰度**极其敏感。这个脚本把"敏感在哪儿"量化出来：

    缩放(中心裁剪 80%/90%/100%) × 亮度(×0.85/1.0/1.15) × 模糊(0/3/5)

每一项都跑一次 int8 模型（板端等价预处理），打印蓝/红两类的原始最大分数。
如果只有"某一档裁剪"能出高分，就说明模型对**取景**过拟合，需要在数据里补
"同一块色垫在不同取景/缩放下"的样本。

用法：
    python pc\\probe_robust.py --image runs\\yolo_now2.jpg --model weights\\zone2_int8_tflm_128_bl.tflite
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pc"))

from check_channel_order import letterbox_rgb, load_interp, run_one  # noqa: E402

NAMES = {0: "blue", 1: "red"}


def imread_bgr(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"读不了图：{path}")
    return img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default=str(ROOT / "weights" / "zone2_int8_tflm_128_bl.tflite"))
    ap.add_argument("--imgsz", type=int, default=128)
    args = ap.parse_args(argv)

    bgr = imread_bgr(Path(args.image))
    it = load_interp(Path(args.model))
    print(f"[probe] {Path(args.image).name}  {bgr.shape[1]}x{bgr.shape[0]}  模型 {Path(args.model).name}")

    crops = [1.00, 0.92, 0.84, 0.75]
    bright = [0.85, 1.00, 1.15]
    blur = [0, 3, 5]

    rows = []
    for c, b, k in itertools.product(crops, bright, blur):
        img = bgr
        if c < 1.0:
            h, w = img.shape[:2]
            nw, nh = int(w * c), int(h * c)
            x0, y0 = (w - nw) // 2, (h - nh) // 2
            img = cv2.resize(img[y0:y0 + nh, x0:x0 + nw], (w, h), interpolation=cv2.INTER_AREA)
        if b != 1.0:
            img = np.clip(img.astype(np.float32) * b, 0, 255).astype(np.uint8)
        if k:
            img = cv2.GaussianBlur(img, (k, k), 0)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        canvas, _, _, _ = letterbox_rgb(rgb, args.imgsz, args.imgsz)
        _dets, raw = run_one(it, canvas, args.imgsz, 0.35)
        rows.append((c, b, k, raw[0], raw[1]))

    print(f"{'crop':>5} {'gain':>5} {'blur':>5} {'blue':>7} {'red':>7}")
    for c, b, k, rb, rr in rows:
        print(f"{c:>5.2f} {b:>5.2f} {k:>5d} {rb:>7.3f} {rr:>7.3f}")

    blue = [r[3] for r in rows]
    red = [r[4] for r in rows]
    print(f"\n[stat] blue: min={min(blue):.3f} max={max(blue):.3f} 达标(>0.5) {sum(v > 0.5 for v in blue)}/{len(blue)}")
    print(f"[stat] red : min={min(red):.3f} max={max(red):.3f} 达标(>0.5) {sum(v > 0.5 for v in red)}/{len(red)}")
    # 哪一维最敏感
    for idx, name in ((0, "crop"), (1, "gain"), (2, "blur")):
        vals = {}
        for r in rows:
            vals.setdefault(r[idx], []).append(r[3])
        spread = max(np.mean(v) for v in vals.values()) - min(np.mean(v) for v in vals.values())
        print(f"[sens] {name:>4} 对 blue 均值的最大跨度 = {spread:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
