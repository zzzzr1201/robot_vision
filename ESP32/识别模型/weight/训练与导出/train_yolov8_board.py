#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLOv8n @128 训练 + int8 tflite 导出 + 板端布局校验（区域二 蓝/红两类）。

为什么是 128：Robot_Vision_Redo 的固件 zone2_detect.cpp 明确按
输入 int8 [1,128,128,3]（scale=1/255, zp=-128）、输出 [1,6,336]
（336 = 16×16 + 8×8 + 4×4，行序 cx,cy,w,h,c0,c1）写死。换尺寸就要改固件。

用法（在 weight/训练与导出/ 下运行；数据集和预训练权重不在仓库里，用 --data/--base 指定）：
    python train.py --epochs 3 --tag probe                     # 先测速
    python train.py --epochs 80 --tag v8n128                   # 正式

产物：
    runs/zone2_<tag>/weights/best.pt
    zone2_yolov8n_128_int8.tflite
    docs/zone2_train_<tag>.json / .md
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"


def verify_tflite(path: Path, imgsz: int, nc: int) -> dict:
    """校验导出的 tflite 是否满足固件的硬假设。"""
    import numpy as np
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    info = {
        "file": str(path),
        "size_mb": round(path.stat().st_size / 1048576, 2),
        "input_shape": [int(x) for x in inp["shape"]],
        "input_dtype": str(np.dtype(inp["dtype"]).name),
        "input_scale": float(inp["quantization_scale"]),
        "input_zero_point": int(inp["quantization_zero_point"]),
        "output_shape": [int(x) for x in out["shape"]],
        "output_dtype": str(np.dtype(out["dtype"]).name),
        "output_scale": float(out["quantization_scale"]),
        "output_zero_point": int(out["quantization_zero_point"]),
    }

    anchors = (imgsz // 8) ** 2 + (imgsz // 16) ** 2 + (imgsz // 32) ** 2
    problems = []
    if info["input_shape"] != [1, imgsz, imgsz, 3]:
        problems.append(f"input_shape {info['input_shape']} != [1,{imgsz},{imgsz},3]")
    if info["output_shape"] != [1, 4 + nc, anchors]:
        problems.append(f"output_shape {info['output_shape']} != [1,{4 + nc},{anchors}]")
    info["anchors_expected"] = anchors
    info["problems"] = problems
    info["ok"] = not problems
    return info


def run_int8_sanity(tflite_path: Path, images: list[Path], imgsz: int, nc: int) -> dict:
    """按固件预处理（letterbox 灰边 114 + int8 量化）跑几张图，看两类最高分。"""
    import cv2
    import numpy as np
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    scale = float(inp["quantization_scale"])
    zp = int(inp["quantization_zero_point"])

    rows = []
    for img_path in images[:8]:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        ratio = min(imgsz / w, imgsz / h)
        nw, nh = int(round(w * ratio)), int(round(h * ratio))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        x = np.clip(np.rint(canvas.astype(np.float32) / 255.0 / scale) + zp, -128, 127)
        interp.set_tensor(inp["index"], x.astype(np.int8)[None])
        interp.invoke()
        o = interp.get_tensor(out["index"])[0].astype(np.float32)
        os_, ozp = float(out["quantization_scale"]), int(out["quantization_zero_point"])
        o = (o - ozp) * os_
        clsm = o[4:]
        rows.append({
            "image": img_path.name,
            "blue_max": round(float(clsm[0].max()), 3),
            "red_max": round(float(clsm[1].max()), 3),
        })
    return {"samples": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="YOLOv8n@128 训练+导出")
    ap.add_argument("--data", default=str(ROOT / "dataset" / "zone2_mix" / "data.yaml"))
    ap.add_argument("--base", default=str(ROOT / "yolo_debt" / "weights" / "yolov8n_hf.pt"))
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="v8n128")
    ap.add_argument("--resume", action="store_true", help="从 runs/zone2_<tag>/weights/last.pt 续训")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args(argv)

    data = Path(args.data).resolve()
    if not data.exists():
        raise SystemExit(f"data.yaml 不存在: {data}")

    from ultralytics import YOLO

    t0 = time.time()
    print(f"[train] data={data} base={args.base}\n"
          f"        imgsz={args.imgsz} epochs={args.epochs} batch={args.batch} device={args.device}",
          flush=True)
    last = RUNS / f"zone2_{args.tag}" / "weights" / "last.pt"
    if args.resume and last.exists():
        print(f"[resume] {last}", flush=True)
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(str(args.base))
        model.train(
            data=str(data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
            device=args.device, workers=args.workers, amp=False, plots=False,
            project=str(RUNS), name=f"zone2_{args.tag}", exist_ok=True,
            cache="ram", patience=max(20, args.epochs // 3),
        )
    train_s = time.time() - t0
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"[train] best -> {best}  ({train_s / 60:.1f} min)", flush=True)

    metrics = model.val(data=str(data), imgsz=args.imgsz, device=args.device,
                        plots=False, verbose=False)
    report = {
        "tag": args.tag, "data": str(data), "base": args.base,
        "imgsz": args.imgsz, "epochs": args.epochs, "batch": args.batch,
        "device": args.device, "train_minutes": round(train_s / 60, 1),
        "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "per_class_mAP50": [float(v) for v in getattr(metrics.box, "ap50", [])],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print("[val] " + json.dumps({k: report[k] for k in ("mAP50", "mAP50_95", "precision", "recall")},
                                ensure_ascii=False), flush=True)

    if not args.no_export:
        print("[export] int8 tflite ...", flush=True)
        p = YOLO(str(best)).export(format="tflite", imgsz=args.imgsz, int8=True,
                                   data=str(data))
        out_tfl = WEIGHTS / "zone2_yolov8n_128_int8.tflite"
        shutil.copy2(p, out_tfl)
        print(f"[export] {out_tfl} {out_tfl.stat().st_size} B", flush=True)
        report["tflite"] = str(out_tfl)
        report["tflite_check"] = verify_tflite(out_tfl, args.imgsz, nc=2)
        print("[check] " + json.dumps(report["tflite_check"], ensure_ascii=False), flush=True)
        val_imgs = sorted((data.parent / "images" / "val").glob("*"))[:8]
        report["int8_sanity"] = run_int8_sanity(out_tfl, val_imgs, args.imgsz, nc=2)
        print("[sanity] " + json.dumps(report["int8_sanity"], ensure_ascii=False), flush=True)

    DOCS.mkdir(parents=True, exist_ok=True)
    jp = DOCS / f"zone2_train_{args.tag}.json"
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    mp = DOCS / f"zone2_train_{args.tag}.md"
    lines = [
        f"# 区域二 YOLOv8n@{args.imgsz} 训练记录 · {args.tag}", "",
        f"- 时间：{report['timestamp']}",
        f"- 数据集：`{report['data']}`",
        f"- 基线：`{Path(args.base).name}`，imgsz {args.imgsz}，batch {args.batch}，"
        f"epochs {args.epochs}，device {args.device}",
        f"- 训练耗时：{report['train_minutes']} 分钟", "",
        "| 指标 | 值 |", "|---|---|",
        f"| mAP@50 | {report['mAP50']:.4f} |",
        f"| mAP@50-95 | {report['mAP50_95']:.4f} |",
        f"| Precision | {report['precision']:.4f} |",
        f"| Recall | {report['recall']:.4f} |",
        f"| 每类 mAP@50 | {report['per_class_mAP50']} |",
    ]
    if "tflite_check" in report:
        ck = report["tflite_check"]
        lines += ["", "## 板端布局校验", "",
                  f"- 文件：`{ck['file']}`（{ck['size_mb']} MB）",
                  f"- 输入：{ck['input_shape']} {ck['input_dtype']} "
                  f"scale={ck['input_scale']:.6f} zp={ck['input_zero_point']}",
                  f"- 输出：{ck['output_shape']} {ck['output_dtype']} "
                  f"scale={ck['output_scale']:.6f} zp={ck['output_zero_point']}",
                  f"- 结论：{'符合固件假设' if ck['ok'] else '不符合：' + '; '.join(ck['problems'])}"]
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] {mp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
