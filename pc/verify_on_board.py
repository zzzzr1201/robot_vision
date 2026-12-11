"""verify_on_board.py —— 板端检测框正确性验证（电脑侧配套）

三件事：
  prep  ｜把 dataset\\zone2\\images\\val 里的图缩成 320×240（和相机 QVGA 完全一样的
        ｜输入），存 JPEG，同时算出"参考结果"：① 标注真值 ② PC 上跑同一份 int8 模型
        ｜（复刻固件的 letterbox+量化+贪心NMS）得到的框
  draw  ｜把固件从串口报回来的框画到那张图上，出 PNG，肉眼验证"框落在蓝/红垫上"
  ref   ｜只打印参考结果

坐标空间：全部是 320×240 采集分辨率像素，和固件 [u] det 打印的数值同一套。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "dataset" / "zone2" / "images" / "val"
LBL = ROOT / "dataset" / "zone2" / "labels" / "val"
MODEL = ROOT / "weights" / "zone2_int8_full.tflite"
OUT = ROOT / "runs" / "board_check"

# 模型输入尺寸：输入尺寸扫描（192/160/128）用 --imgsz 覆盖，默认沿用 320
IN_W = IN_H = 320
SRC_W, SRC_H = 320, 240       # 板端采集分辨率（相机 QVGA）
CONF_MIN = 0.45
NMS_IOU = 0.45
MAX_DET = 8


def letterbox(img: Image.Image):
    """等比缩到 320×320，居中，灰边 114 —— 和固件里一模一样。"""
    w, h = img.size
    s = min(IN_W / w, IN_H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    box = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (IN_W, IN_H), (114, 114, 114))
    ox, oy = (IN_W - nw) // 2, (IN_H - nh) // 2
    canvas.paste(box, (ox, oy))
    return canvas, s, ox, oy


def load_interp():
    import ai_edge_litert.interpreter as litert
    it = litert.Interpreter(model_path=str(MODEL))
    it.allocate_tensors()
    return it


def infer(it, img320: Image.Image):
    """复刻固件：letterbox → int8 量化 → Invoke → 贪心 NMS → 映射回 320×240。"""
    canvas, s, ox, oy = letterbox(img320)
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]

    x = np.asarray(canvas, dtype=np.float32) / 255.0
    q = np.clip(np.round(x / in_scale) + in_zp, -128, 127).astype(np.int8)
    it.set_tensor(inp["index"], q[None])
    it.invoke()
    o = it.get_tensor(out["index"])[0]          # [6,2100] int8
    o = o.copy()                                 # 后面要就地抹分数
    _rows, S = o.shape
    thr = int(np.ceil(CONF_MIN / out_scale)) + out_zp

    dets = []
    while len(dets) < MAX_DET:
        cand = o[4:6].max(axis=0).astype(np.int32)
        i = int(cand.argmax())
        if cand[i] < thr:
            break
        cls = int(np.argmax(o[4:6, i]))
        bq = int(o[4 + cls, i])

        def box(j):
            v = (o[0:4, j].astype(np.float32) - out_zp) * out_scale * IN_W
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

        x0 = (nx0 - ox) / s
        y0 = (ny0 - oy) / s
        x1 = (nx1 - ox) / s
        y1 = (ny1 - oy) / s
        if x1 <= 0 or y1 <= 0 or x0 >= SRC_W or y0 >= SRC_H:
            continue
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(SRC_W - 1.0, x1), min(SRC_H - 1.0, y1)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        dets.append({"cls": cls, "conf": float((bq - out_zp) * out_scale),
                     "x0": float(x0), "y0": float(y0),
                     "x1": float(x1), "y1": float(y1)})
    return dets


def gt_boxes(stem: str):
    """标注是真值：归一化 cx cy w h（相对 640×480），换到 320×240。"""
    p = LBL / f"{stem}.txt"
    out = []
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        f = line.split()
        if len(f) < 5:
            continue
        cls = int(float(f[0]))
        cx, cy, w, h = (float(v) for v in f[1:5])
        out.append({"cls": cls,
                    "x0": (cx - w / 2) * SRC_W, "y0": (cy - h / 2) * SRC_H,
                    "x1": (cx + w / 2) * SRC_W, "y1": (cy + h / 2) * SRC_H})
    return out


NAMES = {0: "blue", 1: "red"}
COLORS = {0: (0, 110, 255), 1: (255, 40, 40)}


def cmd_prep(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    it = load_interp()
    stems = args.images or ["val_000000"]
    rows = []
    for stem in stems:
        src = VAL / f"{stem}.jpg"
        img = Image.open(src).convert("RGB")
        small = img.resize((SRC_W, SRC_H), Image.BILINEAR)
        jpg = OUT / f"in_{stem}.jpg"
        small.save(jpg, quality=args.quality)
        dets = infer(it, small)
        gt = gt_boxes(stem)
        rows.append({"stem": stem, "jpg": str(jpg), "bytes": jpg.stat().st_size,
                     "gt": gt, "ref": dets})
        print(f"[prep] {stem}: {img.size} -> 320x240  {jpg.stat().st_size} B  "
              f"gt={len(gt)} ref={len(dets)}")
        for d in dets:
            print(f"       ref {NAMES[d['cls']]} {d['conf']:.3f} "
                  f"{d['x0']:.1f} {d['y0']:.1f} {d['x1']:.1f} {d['y1']:.1f}")
    (OUT / "prep.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


def cmd_draw(args) -> int:
    """把"固件报回来的框"和"标注真值"画到同一张图上。"""
    det_path = Path(args.dets)
    lines = det_path.read_text(encoding="utf-8", errors="replace").splitlines()
    board = []
    for ln in lines:
        f = ln.split()
        if len(f) >= 8 and f[0] == "[u]" and f[1] == "det":
            board.append({"cls": int(f[2]), "conf": float(f[3]),
                          "x0": float(f[4]), "y0": float(f[5]),
                          "x1": float(f[6]), "y1": float(f[7])})
    img = Image.open(args.image).convert("RGB")
    d = ImageDraw.Draw(img)
    for g in gt_boxes(Path(args.image).stem.replace("in_", "")):
        d.rectangle([g["x0"], g["y0"], g["x1"], g["y1"]], outline=(0, 220, 0), width=1)
    for b in board:
        d.rectangle([b["x0"], b["y0"], b["x1"], b["y1"]],
                    outline=COLORS[b["cls"]], width=2)
        d.text((b["x0"] + 2, b["y0"] + 1),
               f"{NAMES[b['cls']]} {b['conf']:.2f}", fill=COLORS[b["cls"]])
    # 放大 3 倍好看清
    big = img.resize((img.width * 3, img.height * 3), Image.NEAREST)
    outp = Path(args.out)
    big.save(outp)
    print(f"[draw] {len(board)} 个板端框 + 真值 -> {outp}")
    for b in board:
        print(f"       board {NAMES[b['cls']]} {b['conf']:.3f} "
              f"{b['x0']:.1f} {b['y0']:.1f} {b['x1']:.1f} {b['y1']:.1f}")
    return 0


def main() -> int:
    global IN_W, IN_H, MODEL
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prep")
    p1.add_argument("--images", nargs="*", default=None)
    p1.add_argument("--quality", type=int, default=30)
    p1.add_argument("--imgsz", type=int, default=320, help="模型输入尺寸（要和板端模型一致）")
    p1.add_argument("--model", default="", help="默认 weights\\zone2_int8_full.tflite")
    p1.set_defaults(func=cmd_prep)

    p2 = sub.add_parser("draw")
    p2.add_argument("--image", required=True)
    p2.add_argument("--dets", required=True)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_draw)

    a = ap.parse_args()
    if getattr(a, "imgsz", None):
        IN_W = IN_H = a.imgsz
    if getattr(a, "model", ""):
        MODEL = Path(a.model)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
