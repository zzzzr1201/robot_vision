#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""区域二红/蓝区检测：训练 + 导出板端 int8 模型。

一条命令跑完全链路：
    合成数据（synth_zone2.py）→ 训练 → 验证 → 导出 int8 tflite → 落到 weights/

用法：
    python train_zone2.py                       # 默认 320 输入、batch 8、60 epoch
    python train_zone2.py --epochs 3 --tag smoke  # 冒烟
    python train_zone2.py --real ..\\dataset\\zone2_real --epochs 120
        # --real 会把实拍数据一起混进来（实拍目录里要有 data.yaml，或 images/labels）

输出：
    D:\\robot_vision\\runs\\zone2_<tag>\\weights\\best.pt
    D:\\robot_vision\\weights\\zone2_int8.tflite        ← 上板用这个
    D:\\robot_vision\\docs\\zone2_train_report_<tag>.md ← 给答辩/量表用

注意（这台机器踩过的坑）：
  * ultralytics 必须 <= 8.4.82，8.4.83 起 Windows 上禁止 tflite 导出；
  * 显卡 MX250 只有 2GB，imgsz=320 时 batch 别超过 8；
  * 必须传绝对 project 路径，否则输出会跑到 Ultralytics 全局 runs_dir 里去。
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

ROOT = Path(__file__).resolve().parent.parent          # 工程根（不写死盘符，换机器直接用）
WEIGHTS = ROOT / "weights"
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"
BASE_MODEL = ROOT / "yolo_debt" / "weights" / "yolo11n.pt"


def merge_real(data_yaml: Path, real_dir: Path, out_dir: Path) -> Path:
    """把实拍数据并进合成数据集，生成一个混合 data.yaml。

    实拍目录结构要求：<real_dir>/images/{train,val} + <real_dir>/labels/{train,val}
    （用 esp32/collect 采完、autolabel 标完就是这个结构）
    """
    mixed = out_dir / "zone2_mixed"
    for part in ("train", "val"):
        (mixed / "images" / part).mkdir(parents=True, exist_ok=True)
        (mixed / "labels" / part).mkdir(parents=True, exist_ok=True)

    n_real = 0
    for part in ("train", "val"):
        for img in sorted((real_dir / "images" / part).glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lab = real_dir / "labels" / part / f"{img.stem}.txt"
            if not lab.exists():
                continue
            shutil.copy2(img, mixed / "images" / part / f"real_{img.name}")
            shutil.copy2(lab, mixed / "labels" / part / f"real_{img.stem}.txt")
            n_real += 1

    synth_root = data_yaml.parent
    for part in ("train", "val"):
        for img in sorted((synth_root / "images" / part).glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lab = synth_root / "labels" / part / f"{img.stem}.txt"
            if lab.exists():
                shutil.copy2(img, mixed / "images" / part / f"syn_{img.name}")
                shutil.copy2(lab, mixed / "labels" / part / f"syn_{img.stem}.txt")

    y = mixed / "data.yaml"
    y.write_text(
        f"path: {mixed.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: blue_zone\n  1: red_zone\n",
        encoding="utf-8")
    print(f"[mix] 实拍 {n_real} 张 + 合成，混合集 → {mixed}", flush=True)
    if n_real == 0:
        print("[mix] ⚠ 没找到任何实拍数据，纯合成训练（实测会掉点）", flush=True)
    return y


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="区域二训练 + 导出")
    ap.add_argument("--data", default=str(ROOT / "dataset" / "zone2" / "data.yaml"))
    ap.add_argument("--real", default="", help="实拍数据目录（可选）")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8, help="MX250 2GB 显存：320 输入最多 8")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args(argv)

    data = Path(args.data)
    if args.real:
        data = merge_real(data, Path(args.real), ROOT / "dataset")
    if not data.exists():
        raise SystemExit(f"data.yaml 不存在：{data}\n先跑 python synth_zone2.py --out ..\\dataset\\zone2")

    from ultralytics import YOLO

    t0 = time.time()
    print(f"[train] data={data}\n        imgsz={args.imgsz} batch={args.batch} epochs={args.epochs}",
          flush=True)
    model = YOLO(str(BASE_MODEL))
    model.train(
        data=str(data.resolve()), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        device=args.device, workers=args.workers, plots=False, verbose=False,
        project=str(RUNS), name=f"zone2_{args.tag}", exist_ok=True,
    )
    train_s = time.time() - t0

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"[train] best → {best}  ({train_s/60:.1f} 分钟)", flush=True)

    # 验证指标（答辩要写的东西）
    metrics = model.val(data=str(data.resolve()), imgsz=args.imgsz, device=args.device,
                        plots=False, verbose=False)
    report = {
        "tag": args.tag, "data": str(data), "imgsz": args.imgsz,
        "epochs": args.epochs, "batch": args.batch, "device": args.device,
        "train_minutes": round(train_s / 60, 1),
        "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "per_class_mAP50": [float(x) for x in (metrics.box.ap50 if hasattr(metrics.box, "ap50") else [])],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print("[val] " + json.dumps({k: report[k] for k in ("mAP50", "mAP50_95", "precision", "recall")},
                                ensure_ascii=False), flush=True)

    out_tflite = WEIGHTS / "zone2_int8.tflite"
    if not args.no_export:
        print("[export] 导出 int8 tflite ...", flush=True)
        p = YOLO(str(best)).export(format="tflite", imgsz=args.imgsz, int8=True,
                                   data=str(data.resolve()))
        shutil.copy2(p, out_tflite)
        report["tflite"] = str(out_tflite)
        report["tflite_mb"] = round(out_tflite.stat().st_size / 1048576, 2)
        print(f"[export] {out_tflite}  ({report['tflite_mb']} MB)", flush=True)

    DOCS.mkdir(parents=True, exist_ok=True)
    rp = DOCS / f"zone2_train_report_{args.tag}.md"
    rp.write_text(
        f"# 区域二训练记录 · {args.tag}\n\n"
        f"- 时间：{report['timestamp']}\n"
        f"- 数据集：`{report['data']}`\n"
        f"- 输入 {args.imgsz}×{args.imgsz}，batch {args.batch}，epochs {args.epochs}，device {args.device}\n"
        f"- 训练耗时：{report['train_minutes']} 分钟\n\n"
        "| 指标 | 值 |\n|---|---|\n"
        f"| mAP@50 | {report['mAP50']:.4f} |\n"
        f"| mAP@50-95 | {report['mAP50_95']:.4f} |\n"
        f"| Precision | {report['precision']:.4f} |\n"
        f"| Recall | {report['recall']:.4f} |\n"
        + (f"| 板端模型 | `{report.get('tflite')}` ({report.get('tflite_mb')} MB) |\n"
           if report.get("tflite") else "")
        + "\n> 合成数据上的指标不能当比赛成绩，实拍数据到位后必须重训并重测。\n",
        encoding="utf-8")
    (DOCS / f"zone2_train_{args.tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[report] {rp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
