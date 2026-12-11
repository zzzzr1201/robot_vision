#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""compare_models.py —— A/B 两套模型（可加对照）在真实照片上的逐张置信度表

板端等价：320×240 → letterbox 到 128×96（**最近邻**，和固件 run() 一致）+ int8 量化，
用 ultralytics 导出的全整数 tflite（= 板子里跑的那份字节）推理。

同时给出每张图的"颜色判据"，回答"现场该选 A 还是 B"：
  * 左右两半的平均饱和度（0~1）
  * 蓝垫区域的 B−R、红垫区域的 R−B

用法：
    python pc\\compare_models.py --models A=weights\\zone2_A_vivid.tflite B=weights\\zone2_B_gray.tflite
"""

from __future__ import annotations

import argparse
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
from check_channel_order import load_interp, run_one  # noqa: E402

NAMES = {0: "blue", 1: "red"}


def imread_bgr(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def letterbox_nearest(rgb: np.ndarray, in_w: int = 128) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(in_w / w, in_w / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((in_w, in_w, 3), 114, np.uint8)
    ox, oy = (in_w - nw) // 2, (in_w - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    return canvas


def color_probe(bgr: np.ndarray):
    """左右两半平均饱和度 + 两半的 B−R / R−B（判"该用 A 还是 B"）。"""
    _h, w, _ = bgr.shape
    out = {}
    for label, half in (("left", bgr[:, : w // 2]), ("right", bgr[:, w // 2:])):
        m = half.reshape(-1, 3).mean(axis=0)                 # BGR
        mx, mn = float(m.max()), float(m.min())
        sat = 0.0 if mx < 1 else (mx - mn) / mx
        out[label] = dict(b=float(m[0]), g=float(m[1]), r=float(m[2]),
                          sat=round(sat, 3), b_minus_r=round(float(m[0] - m[2]), 1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--images", nargs="*", default=["yolo_now.jpg", "blue_boxed.jpg",
                                                   "blue_blob.jpg", "camera_proof.jpg"])
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--out", default="runs/model_compare.md")
    args = ap.parse_args(argv)

    models = []
    for spec in args.models:
        name, _, path = spec.partition("=")
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"模型不存在：{p}")
        models.append((name, p, load_interp(p), p.stat().st_size))

    rows = []
    for img_name in args.images:
        ip = ROOT / "runs" / img_name
        bgr = imread_bgr(ip)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas = letterbox_nearest(rgb, args.imgsz)
        probe = color_probe(bgr)
        rec = {"image": img_name, "probe": probe, "models": {}}
        for name, _p, it, _size in models:
            dets, raw = run_one(it, canvas, args.imgsz, 0.35)
            rec["models"][name] = {
                "blue": round(raw[0], 3), "red": round(raw[1], 3),
                "dets": [{"cls": NAMES[d["cls"]], "conf": round(d["conf"], 3),
                          "box": [round(v, 1) for v in d["box"]]} for d in dets],
            }
        rows.append(rec)

    # ---- markdown 表 ----
    lines = ["# A/B 模型在真实照片上的置信度对照（板端等价：128 最近邻 letterbox）", ""]
    head = "| 照片 | 左半 sat | 右半 sat | 左 B−R | 右 B−R | " + \
           " | ".join(f"{n} blue | {n} red" for n, *_ in models) + " |"
    lines += [head, "|" + "---|" * (5 + 2 * len(models))]
    for r in rows:
        pr = r["probe"]
        cells = [r["image"], f"{pr['left']['sat']:.3f}", f"{pr['right']['sat']:.3f}",
                 f"{pr['left']['b_minus_r']:+.0f}", f"{pr['right']['b_minus_r']:+.0f}"]
        for name, *_ in models:
            m = r["models"][name]
            cells += [f"**{m['blue']:.3f}**", f"**{m['red']:.3f}**"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 检出框（conf>=0.35）", ""]
    for r in rows:
        lines.append(f"### {r['image']}")
        for name, *_ in models:
            ds = r["models"][name]["dets"]
            if not ds:
                lines.append(f"- {name}: 无框")
            for d in ds:
                lines.append(f"- {name}: {d['cls']} {d['conf']:.3f} box={d['box']}")
        lines.append("")

    txt = "\n".join(lines)
    Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\n[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
