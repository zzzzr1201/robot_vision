#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""check_channel_order.py —— 板端"喂给模型的到底是 RGB 还是 BGR"排查 + 真实照片基线

为什么要有它
------------
板上 `zone2_nav.ino` 的链路是：
    fb_get(JPEG) → fmt2rgb888() → 逐字节查表量化 → 直接写进模型输入张量
`fmt2rgb888` 输出的是 **R,G,B** 排列（esp32-camera 的 `jpg2rgb888(..., is_bgr=false)`）。
ultralytics 训练时把图读成 BGR 再 `[..., ::-1]` 转 RGB，所以"模型期望 RGB"。
两边都说是 RGB，那 0 置信度就不是通道问题 —— 但这是**推断**，必须用实测把它钉死。

本脚本做的事
------------
对同一张真实照片，用 **板子上那个 int8 tflite**（`weights\\zone2_int8_tflm_128.tflite`，
和固件里编进去的字节一致）复刻固件预处理（letterbox→int8 量化→贪心 NMS），
把 6 种通道排列（RGB / RBG / GRB / GBR / BRG / BGR）各跑一遍，看：
  * 每种排列下的**原始最大类别分数**（不设阈值，最能区分"差一点"和"完全没反应"）
  * 每种排列下 conf≥0.05 / ≥0.45 的框
结论只有两种：
  * 若 "RGB"（= 板端现状）最大、其它排列明显更低 → **通道是对的，板端预处理不用改**；
  * 若 "BGR" 之类反过来明显更高 → **板端预处理确实反了，必须改**。

另外做两件事（都是为了让结论不被"照片本身太难"稀释）：
1. **对照组**：同一套代码跑一张合成 val 图（`dataset\\zone2\\images\\val`）。
   如果 6 种排列在这张图上就能差出 0.9 的置信度，说明这个测试本身是**有鉴别力的**；
   真实照片上 6 种排列**全都**是 0，那就是"看不见"而不是"看反了"。
2. **位姿 OOD 对照**：用 `synth_zone2.camera_homography` 直接合成几张"色垫占满画面"的
   位姿（相机高 300~500 mm、俯角 60~75°、贴着红蓝分界线），跑旧模型。
   这些图**没有真实相机的色差/摩尔纹**，只有位姿是新分布 ——
   如果它们也是 0 置信度，就证明"0 置信度"里**至少有一部分是位姿分布外**，
   不是"必须拿到真实色垫才能救"。

用法：
    python pc/check_channel_order.py                     # 默认 4 张真实照片 + 1 张合成对照 + 3 张位姿对照
    python pc/check_channel_order.py --images runs\\yolo_now.jpg
    python pc/check_channel_order.py --model weights\\zone2_int8_tflm.tflite --imgsz 320
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
RUNS = ROOT / "runs"
OUT = RUNS / "channel_check"

NAMES = {0: "blue", 1: "red"}
MAX_DET = 8
NMS_IOU = 0.45


# ---------------------------------------------------------------- 板端预处理复刻
def letterbox_rgb(rgb: np.ndarray, in_w: int, in_h: int):
    """和固件 run() 一模一样：等比缩放 + 居中 + 灰边 114（用 PIL 双线性，和板端 fmt2rgb888
    + 最近邻的差别只在 1 px 级，对"能不能检出"没有影响）。"""
    im = Image.fromarray(rgb)
    w, h = im.size
    s = min(in_w / w, in_h / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    box = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (in_w, in_h), (114, 114, 114))
    ox, oy = (in_w - nw) // 2, (in_h - nh) // 2
    canvas.paste(box, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8), s, ox, oy


def load_interp(model: Path):
    import ai_edge_litert.interpreter as litert
    it = litert.Interpreter(model_path=str(model))
    it.allocate_tensors()
    return it


def run_one(it, canvas: np.ndarray, in_w: int, conf_min: float):
    """复刻固件：量化 → Invoke → 贪心 NMS（按类抹分）→ 返回 (dets, raw_max_per_class)。"""
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]

    q = np.clip(np.round(canvas.astype(np.float32) / 255.0 / in_scale) + in_zp,
                -128, 127).astype(np.int8)
    it.set_tensor(inp["index"], q[None])
    it.invoke()
    o = it.get_tensor(out["index"])[0].copy()      # [6, S] int8，后面要就地抹分
    _rows, S = o.shape

    f = lambda v: (float(v) - out_zp) * out_scale
    raw_max = [f(o[4, :].max()), f(o[5, :].max())]

    thr = int(math.ceil(conf_min / out_scale)) + out_zp
    dets = []
    while len(dets) < MAX_DET:
        cand = o[4:6].max(axis=0).astype(np.int32)
        i = int(cand.argmax())
        if cand[i] < thr:
            break
        cls = int(np.argmax(o[4:6, i]))
        bq = int(o[4 + cls, i])

        def box(j):
            v = (o[0:4, j].astype(np.float32) - out_zp) * out_scale * in_w
            cx, cy, bw, bh = v
            return cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2

        nx0, ny0, nx1, ny1 = box(i)
        sc = o[4 + cls]
        for j in range(S):
            if j == i or sc[j] < thr:
                continue
            jx0, jy0, jx1, jy1 = box(j)
            iw = max(0.0, min(nx1, jx1) - max(nx0, jx0))
            ih = max(0.0, min(ny1, jy1) - max(ny0, jy0))
            inter = iw * ih
            union = (nx1 - nx0) * (ny1 - ny0) + (jx1 - jx0) * (jy1 - jy0) - inter
            if union > 0 and inter / union > NMS_IOU:
                sc[j] = out_zp
        sc[i] = out_zp
        dets.append({"cls": cls, "conf": f(bq),
                     "box": (nx0, ny0, nx1, ny1)})
    return dets, raw_max


PERMS = ["".join(p) for p in itertools.permutations("RGB")]   # 6 种


def permute(rgb: np.ndarray, order: str) -> np.ndarray:
    """把真实 RGB 张量按 order 重新排列通道。

    order == "RGB"  → 原样（= 板端现状：fmt2rgb888 输出 R,G,B 直接喂）
    order == "BGR"  → R/B 互换（= 如果 fmt2rgb888 其实输出 B,G,R 的效果）
    """
    idx = ["RGB".index(c) for c in order]
    return rgb[..., idx]


# ---------------------------------------------------------------- 位姿对照组
def synth_lookalike(pose: dict, in_w: int) -> np.ndarray:
    """用 synth_zone2 的相机单应模型合成"色垫占满画面"的图（不做域随机化）。

    只借几何，不借纹理随机化 —— 目的是把"位姿新"和"真实色差"两个因素分开。
    """
    sys.path.insert(0, str(ROOT / "pc"))
    import random

    import cv2
    import synth_zone2 as S

    rng = random.Random(pose.get("seed", 0))
    npr = np.random.default_rng(pose.get("seed", 0) + 1)
    h_img, w_img = 240, 320                     # 板端 QVGA
    Hm = S.camera_homography((pose["x"], pose["y"]), pose["h"], pose["pitch"],
                             pose["yaw"], pose["roll"], S.CAM_FOV_H_DEG, w_img, h_img)
    field = S.paint_field(pose.get("red_left", True), rng, npr, 1.0)
    Sx = np.diag([1.0, 1.0, 1.0])
    Sx[1, 1] = -1.0
    Sx[1, 2] = S.FIELD_H
    img = cv2.warpPerspective(field, Hm @ Sx, (w_img, h_img),
                              flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    canvas, _, _, _ = letterbox_rgb(rgb, in_w, in_w)
    return canvas


# ---------------------------------------------------------------- 主流程
def analyze(it, canvas, in_w, tag, conf_list=(0.05, 0.45)):
    rows = []
    for order in PERMS:
        c = permute(canvas, order)
        dets, raw_max = run_one(it, c, in_w, min(conf_list))
        rows.append({"order": order, "raw_max": raw_max, "dets": dets})
    best = max(rows, key=lambda r: max(r["raw_max"]))
    print(f"\n--- {tag} --- (模型 {in_w}×{in_w})")
    for r in rows:
        mark = " <== 板端现状" if r["order"] == "RGB" else ("  <== 通道反了的话" if r["order"] == "BGR" else "")
        top = ", ".join(f"{NAMES[d['cls']]} {d['conf']:.3f}" for d in r["dets"][:4]) or "无框"
        print(f"  {r['order']}: raw_max blue={r['raw_max'][0]:.3f} red={r['raw_max'][1]:.3f}"
              f"   conf>=0.05: {top}{mark}")
    print(f"  => 最大原始分数的排列 = {best['order']}")
    return rows


def color_stats(rgb: np.ndarray, name: str):
    """左右两半的平均 RGB + 极值，用来描述真实照片的色差有多大。"""
    _h, w, _ = rgb.shape
    L, R = rgb[:, : w // 2], rgb[:, w // 2:]
    f = lambda a: "R%3d G%3d B%3d" % tuple(a.reshape(-1, 3).mean(axis=0).round().astype(int))
    sat = lambda a: float((a.max(axis=2).astype(np.int16) - a.min(axis=2)).mean())
    print(f"  [色] {name}: 左半 {f(L)} (平均饱和度 {sat(L):.0f}) | 右半 {f(R)} (平均饱和度 {sat(R):.0f})")


def draw_dets(rgb: np.ndarray, rows, in_w, out_png: Path, tag: str):
    """把 6 种排列里 conf>=0.45 的框画出来（只有检出的才画）。"""
    im = Image.fromarray(rgb).resize((rgb.shape[1] * 2, rgb.shape[0] * 2), Image.NEAREST)
    d = ImageDraw.Draw(im)
    y = 2
    for r in rows:
        for det in r["dets"]:
            if det["conf"] < 0.45:
                continue
            x0, y0, x1, y1 = [v * 2 for v in det["box"]]
            col = (0, 128, 255) if det["cls"] == 0 else (255, 40, 40)
            d.rectangle([x0, y0, x1, y1], outline=col, width=2)
            d.text((x0 + 2, y0 + 1), f"{r['order']} {NAMES[det['cls']]} {det['conf']:.2f}", fill=col)
        y += 12
    im.save(out_png)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=None,
                    help="默认 runs\\yolo_now.jpg blue_boxed blue_blob camera_proof")
    ap.add_argument("--model", default=str(WEIGHTS / "zone2_int8_tflm_128.tflite"))
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--no-control", action="store_true", help="不跑合成 val 对照")
    ap.add_argument("--no-pose", action="store_true", help="不跑位姿对照组")
    args = ap.parse_args(argv)

    model = Path(args.model)
    if not model.exists():
        raise SystemExit(f"模型不存在：{model}")
    in_w = args.imgsz
    OUT.mkdir(parents=True, exist_ok=True)
    it = load_interp(model)
    print(f"[model] {model}  ({model.stat().st_size} B)  输入 {in_w}×{in_w}")
    print(f"[model] 输入量化 {it.get_input_details()[0]['quantization']}  "
          f"输出 {it.get_output_details()[0]['dtype'].__name__}"
          f"{it.get_output_details()[0]['quantization']}")

    imgs = args.images or [str(RUNS / n) for n in
                           ("yolo_now.jpg", "blue_boxed.jpg", "blue_blob.jpg", "camera_proof.jpg")]

    # ---------- 1) 合成 val 对照：证明这套测试有鉴别力 ----------
    if not args.no_control:
        ctrl = ROOT / "dataset" / "zone2" / "images" / "val"
        cand = sorted(ctrl.glob("*.jpg"))[:2]
        if cand:
            print("\n================ 对照组：合成 val 图（应该检得很好） ================")
            for p in cand:
                rgb = np.asarray(Image.open(p).convert("RGB"))
                canvas, _, _, _ = letterbox_rgb(rgb, in_w, in_w)
                analyze(it, canvas, in_w, f"合成对照 {p.name}", conf_list=(0.05, 0.45))

    # ---------- 2) 真实照片 ----------
    print("\n================ 真实照片 ================")
    real_rows = {}
    for p in imgs:
        p = Path(p)
        if not p.is_absolute():
            p = (RUNS / p) if not p.exists() else p
        if not p.exists():
            print(f"[skip] 不存在：{p}")
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        print(f"\n### {p.name}  ({rgb.shape[1]}×{rgb.shape[0]})")
        color_stats(rgb, p.name)
        canvas, _s, _ox, _oy = letterbox_rgb(rgb, in_w, in_w)
        rows = analyze(it, canvas, in_w, p.name, conf_list=(0.05, 0.45))
        real_rows[p.name] = rows
        draw_dets(rgb, rows, in_w, OUT / f"chk_{p.stem}.png", p.name)

    # ---------- 3) 位姿对照：只新位姿、不老实的色差 ----------
    if not args.no_pose:
        poses = [
            dict(x=750, y=1000, h=400, pitch=70, yaw=0, roll=0, red_left=True, seed=11,
                 note="贴分界线、高俯角、色垫占满画面"),
            dict(x=1125, y=1100, h=500, pitch=60, yaw=20, roll=5, red_left=False, seed=12,
                 note="蓝垫中心、偏航 20°"),
            dict(x=750, y=400, h=300, pitch=45, yaw=-25, roll=-8, red_left=True, seed=13,
                 note="中距离、斜视"),
        ]
        print("\n================ 位姿对照组：只改位姿、无真实色差 ================")
        for po in poses:
            canvas = synth_lookalike(po, in_w)
            analyze(it, canvas, in_w, f"合成 {po['note']}", conf_list=(0.05, 0.45))

    print("\n[out] 画框图 →", OUT)
    print("[结论] 若只有 RGB 排列能出高分，则 fmt2rgb888→模型 的通道顺序是对的。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
