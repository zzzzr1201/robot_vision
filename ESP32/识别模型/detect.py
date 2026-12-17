#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""detect.py —— 区域二识别：拍照 → 存卡 → 推理 → 画框 → 判左右。

模型（默认）：weight\\zone2_yolov8n_128_best.pt（这次重训的 YOLOv8n，2 类、imgsz 128）
板端模型     ：weight\\zone2_yolov8n_128_int8.tflite（同一份权重的全整数版）

三种用法
--------
1) 摄像头拍照（空格拍一张，q 退出）：
       python detect.py --source 0
2) 单张图 / 整个目录（目录默认只取最新一张 z*.jpg，加 --all 全跑）：
       python detect.py --source E:\\Robot_Vision_Redo_Debug\\web
       python detect.py --source shot.jpg --save-dir E:\\robot_vision\\runs\\detect
3) 和板端 int8 模型对分数（验证预处理/量化有没有跑偏）：
       python detect.py --source shot.jpg --parity

存盘规则和固件一致：原图写 <save-dir>\\raw\\z00000.jpg，画框图写 <save-dir>\\out\\z00000_pred.jpg。

和后处理对齐固件的点
--------------------
* letterbox：320×240 等比缩到 128×96，上下各补 16 行灰 114；
* 蓝 0.35 / 红 0.45 两个门限分开判；
* 判左右：蓝框中心 x < 画面中线算 Blue_L，否则 Blue_R；没蓝框 = None。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
W, H = 320, 240
IN = 128
PAD = (IN - IN * H // W) // 2          # 16
GRAY = 114
CONF_BLUE, CONF_RED = 0.35, 0.45

# 权重找法：先本目录（仓库里 detect.py 和 weight/ 同级），再开发目录 E:\robot_vision
PT_CANDIDATES = [
    HERE / "weight" / "zone2_yolov8n_128_best.pt",
    HERE / "weights" / "zone2_yolov8n_128_best.pt",
    Path(r"E:\robot_vision\weights\zone2_yolov8n_128_best.pt"),
    HERE / "识别模型" / "weight" / "best.pt",
]
TFLITE_CANDIDATES = [
    HERE / "weight" / "zone2_yolov8n_128_int8.tflite",
    HERE / "weights" / "zone2_yolov8n_128_int8.tflite",
    Path(r"E:\robot_vision\weights\zone2_yolov8n_128_int8.tflite"),
]


def first_existing(paths: list[Path]) -> Path | None:
    return next((p for p in paths if p.exists()), None)


DEFAULT_PT = first_existing(PT_CANDIDATES)
DEFAULT_TFLITE = first_existing(TFLITE_CANDIDATES)


def pick_model(path_arg: str | None) -> Path:
    if path_arg:
        p = Path(path_arg)
        if not p.exists():
            raise SystemExit(f"权重不存在: {p}")
        return p
    p = first_existing(PT_CANDIDATES)
    if p is None:
        raise SystemExit("找不到权重：先训练，或用 --model 指定 best.pt")
    return p


def rgb565_roundtrip(rgb: np.ndarray) -> np.ndarray:
    """模拟摄像头 RGB565：5/6/5 截位再按位复制回 8 位。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    r5, g6, b5 = r >> 3, g >> 2, b >> 3
    out = np.empty_like(rgb)
    out[..., 0] = (r5 << 3) | (r5 >> 2)
    out[..., 1] = (g6 << 2) | (g6 >> 4)
    out[..., 2] = (b5 << 3) | (b5 >> 2)
    return out


def letterbox_firmware(rgb: np.ndarray) -> np.ndarray:
    """固件 fillInput 的整数面积平均 + 上下灰边；返回 128×128 RGB（uint8）。

    与 zone2_detect.cpp 的 fillInput() 对齐：
      320×240 缩到 128×96，每个目标像素取它覆盖的源像素块求均值
      （5/6/5 位原值整数求和，再 *255//n//31、*255//n//63 扩张）；
      上下各补 PAD=16 行灰 114。
    """
    h, w = rgb.shape[:2]
    sh = IN * h // w
    r5 = rgb[..., 0] >> 3
    g6 = rgb[..., 1] >> 2
    b5 = rgb[..., 2] >> 3
    canvas = np.full((IN, IN, 3), GRAY, np.uint8)
    for y in range(sh):
        sy0, sy1 = y * h // sh, (y + 1) * h // sh
        for x in range(IN):
            sx0, sx1 = x * w // IN, (x + 1) * w // IN
            n = (sy1 - sy0) * (sx1 - sx0)
            R = int(r5[sy0:sy1, sx0:sx1].sum())
            G = int(g6[sy0:sy1, sx0:sx1].sum())
            B = int(b5[sy0:sy1, sx0:sx1].sum())
            canvas[PAD + y, x] = (R * 255 // n // 31,
                                  G * 255 // n // 63,
                                  B * 255 // n // 31)
    return canvas


def fw_scores(tflite_path: Path, rgb: np.ndarray) -> dict:
    """按固件完全一致的路径跑 int8 tflite，返回两类最高分与框。"""
    import tensorflow as tf

    it = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    is_, izp = float(inp["quantization"][0]), int(inp["quantization"][1])
    os_, ozp = float(out["quantization"][0]), int(out["quantization"][1])

    canvas = letterbox_firmware(rgb)
    q = np.clip(np.rint(canvas.astype(np.float32) / 255.0 / is_) + izp, -128, 127)
    it.set_tensor(inp["index"], q.astype(np.int8)[None])
    it.invoke()
    o = it.get_tensor(out["index"])[0].astype(np.float32)

    res = {}
    for name, row, thr in (("blue_zone", 4, CONF_BLUE), ("red_zone", 5, CONF_RED)):
        best = int(np.argmax(o[row]))
        score = (o[row, best] - ozp) * os_
        cx, cy, bw, bh = [(o[r, best] - ozp) * os_ for r in range(4)]
        x0, x1 = (cx - bw / 2) * W, (cx + bw / 2) * W
        y0 = ((cy - bh / 2) * IN - PAD) * H / (IN - 2 * PAD)
        y1 = ((cy + bh / 2) * IN - PAD) * H / (IN - 2 * PAD)
        res[name] = {"score": round(float(score), 4), "ok": bool(score >= thr),
                     "box": [round(float(x0)), round(float(y0)), round(float(x1)), round(float(y1))]}
    return res


def predict_pt(model, rgb: np.ndarray) -> list[dict]:
    """一次前向，按类门限过滤；返回 [{cls, conf, xyxy}]。

    注意：ultralytics 吃 ndarray 时按 **BGR** 解读，这里必须转一下，
    否则红蓝通道互换、两类框会整体错位（踩过一次）。
    """
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    r = model.predict(bgr, imgsz=IN, conf=min(CONF_BLUE, CONF_RED), iou=0.45,
                      max_det=10, verbose=False)[0]
    dets = []
    for b in r.boxes:
        name = r.names[int(b.cls)]
        conf = float(b.conf)
        if name == "blue_zone" and conf < CONF_BLUE:
            continue
        if name == "red_zone" and conf < CONF_RED:
            continue
        dets.append({"cls": name, "conf": round(conf, 4),
                     "xyxy": [round(float(v)) for v in b.xyxy[0]]})
    return dets


def draw(rgb: np.ndarray, dets: list[dict]) -> np.ndarray:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for d in dets:
        x0, y0, x1, y1 = d["xyxy"]
        color = (255, 0, 0) if d["cls"] == "blue_zone" else (0, 0, 255)   # BGR
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cv2.putText(img, f'{d["cls"]} {d["conf"]:.2f}', (max(0, x0), max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.line(img, (W // 2, 0), (W // 2, H), (0, 255, 255), 1)
    return img


def side_of(dets: list[dict], width: int) -> str:
    for d in dets:
        if d["cls"] == "blue_zone":
            cx = (d["xyxy"][0] + d["xyxy"][2]) / 2
            return "Blue_L" if cx < width / 2 else "Blue_R"
    return "None"


def handle_frame(model, rgb: np.ndarray, args, shot_no: int) -> dict:
    dets = predict_pt(model, rgb)
    side = side_of(dets, rgb.shape[1])
    out_dir = Path(args.save_dir) / "out"
    raw_dir = Path(args.save_dir) / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.keep_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(raw_dir / f"z{shot_no:05d}.jpg"),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    annotated = draw(rgb, dets)
    save_path = out_dir / f"z{shot_no:05d}_pred.jpg"
    cv2.imwrite(str(save_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])

    rec = {"shot": f"z{shot_no:05d}.jpg", "side": side, "dets": dets,
           "pred": str(save_path)}

    if args.parity:
        tfl = Path(args.tflite) if args.tflite else DEFAULT_TFLITE
        if tfl is None or not tfl.exists():
            raise SystemExit("配 --parity 需要板端 tflite：--tflite 指定路径")
        fw = fw_scores(tfl, rgb)
        rec["firmware_tflite"] = fw
        rec["parity"] = {
            n: {"pt": max([d["conf"] for d in dets if d["cls"] == n], default=0.0),
                "tflite": fw[n]["score"]}
            for n in ("blue_zone", "red_zone")
        }
    return rec


def run_image(model, path: Path, args, shot_no: int) -> int:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"[跳过] 读不到 {path}")
        return shot_no
    if bgr.shape[1] != W or bgr.shape[0] != H:
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if args.rgb565:
        rgb = rgb565_roundtrip(rgb)
    rec = handle_frame(model, rgb, args, shot_no)
    rec["source"] = str(path)
    print(json.dumps(rec, ensure_ascii=False))
    return shot_no + 1


def run_camera(model, index: int, args) -> int:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"打不开摄像头 {index}")
    print("摄像头已开：空格拍一张，q 退出")
    shot_no = args.start_no
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            cv2.imshow("capture  [SPACE]=shoot  [q]=quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 32:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (W, H))
                if args.rgb565:
                    rgb = rgb565_roundtrip(rgb)
                rec = handle_frame(model, rgb, args, shot_no)
                print(json.dumps(rec, ensure_ascii=False))
                cv2.imshow("result", draw(rgb, rec["dets"]))
                cv2.waitKey(300)
                shot_no += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return shot_no


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="区域二拍照 + 存卡 + 推理")
    ap.add_argument("--source", default="0",
                    help="摄像头序号（默认 0）| 图片路径 | 目录（取最新 z*.jpg）")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tflite", default=None, help="配 --parity 用，默认板端 int8")
    ap.add_argument("--save-dir", default=str(HERE / "runs" / "detect"))
    ap.add_argument("--all", action="store_true", help="目录模式下处理全部 z*.jpg")
    ap.add_argument("--keep-raw", action="store_true", default=True,
                    help="原图另存 raw/z00000.jpg（默认开，模拟存卡）")
    ap.add_argument("--no-raw", dest="keep_raw", action="store_false")
    ap.add_argument("--rgb565", action="store_true", default=True,
                    help="把输入压到 RGB565 再展开（默认开，模拟摄像头）")
    ap.add_argument("--no-565", dest="rgb565", action="store_false")
    ap.add_argument("--mirror", action="store_true", default=True, help="摄像头左右镜像，同固件")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--start-no", type=int, default=0)
    ap.add_argument("--parity", action="store_true", help="同时跑板端 tflite 对比分数")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    weights = pick_model(args.model)
    print(f"模型 : {weights}")
    model = YOLO(str(weights))

    src = args.source
    if src.isdigit():
        run_camera(model, int(src), args)
        return 0

    p = Path(src)
    if not p.exists():
        raise SystemExit(f"路径不存在: {p}")
    if p.is_dir():
        cands = sorted(p.glob("z*.jpg"))
        if not cands:
            raise SystemExit(f"{p} 里没有 z*.jpg")
        files = cands if args.all else [max(cands, key=lambda f: f.stat().st_mtime)]
    else:
        files = [p]

    shot_no = args.start_no
    for f in files:
        shot_no = run_image(model, f, args, shot_no)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
