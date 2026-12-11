#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""probe_resample.py —— 板端 letterbox 的**重采样方式**对置信度的影响（决定性实验）

背景：`zone2_nav.ino` 的 `run()` 里，320×240 → 128×96 走的是**最近邻**分支
（`sx = (int)(x / s)`），而 ultralytics 训练/验证时的 letterbox 是 `cv2.INTER_LINEAR`
（双线性）。在摩尔纹很重的"翻拍屏幕"照片上，2.5 倍最近邻抽样等于"每 2~3 个像素只留一个"，
低对比度的色差会被直接抽掉。

这个脚本对同一张图分别用 **最近邻 / 双线性 / 面积平均** 做 letterbox，跑同一个 int8 模型，
把蓝/红两类的原始最大分数和板端 `[u] det` 对照 —— 如果"最近邻"能复现板端的数字，
就证明差异来自重采样方式，不是模型或通道顺序。

用法：
    python pc\probe_resample.py --image runs\yolo_now.jpg
    python pc\probe_resample.py --image runs\yolo_now2.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pc"))
from check_channel_order import load_interp, run_one  # noqa: E402

NAMES = {0: "blue", 1: "red"}
CV_INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}


def imread_rgb(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def letterbox(rgb: np.ndarray, in_w: int, how: str):
    """和固件同参数（scale=0.4、居中、灰边 114），只改重采样方式。"""
    h, w = rgb.shape[:2]
    s = min(in_w / w, in_w / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    if how == "pil_bilinear":
        small = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    else:
        small = cv2.resize(rgb, (nw, nh), interpolation=CV_INTERP[how])
    canvas = np.full((in_w, in_w, 3), 114, np.uint8)
    ox, oy = (in_w - nw) // 2, (in_w - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    return canvas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--model", default=str(ROOT / "weights" / "zone2_int8_tflm_128_bl.tflite"))
    ap.add_argument("--imgsz", type=int, default=128)
    args = ap.parse_args(argv)

    it = load_interp(Path(args.model))
    print(f"[probe] 模型 {Path(args.model).name}  输入 {args.imgsz}  "
          f"（对应板端 run() 的 320×240 → 128×96 分支）")
    for p in args.image:
        rgb = imread_rgb(Path(p))
        print(f"\n### {Path(p).name}")
        for how in ("nearest", "bilinear", "area", "pil_bilinear"):
            canvas = letterbox(rgb, args.imgsz, how)
            dets, raw = run_one(it, canvas, args.imgsz, 0.45)
            top = ", ".join(f"{NAMES[d['cls']]} {d['conf']:.3f}" for d in dets[:4]) or "无框"
            print(f"  {how:>12}: raw_max blue={raw[0]:.3f} red={raw[1]:.3f}   conf>=0.45: {top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
