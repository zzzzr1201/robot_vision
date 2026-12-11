#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「实拍 + 合成」整理成 Ultralytics 能直接吃的 YOLO 数据集。

    python prepare_dataset.py --out ../dataset/yolo \
        --synth ../dataset/synth \
        --real-images ../dataset/raw --real-labels ../dataset/labels_raw

输出结构：
    <out>/images/train/*.jpg   <out>/labels/train/*.txt
    <out>/images/val/*.jpg     <out>/labels/val/*.txt
    <out>/data.yaml
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def collect(img_dir: Path, lab_dir: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        lab = lab_dir / f"{img.stem}.txt"
        if not lab.exists():
            print(f"[warn] 缺标签，已跳过：{img.name}")
            continue
        pairs.append((img, lab))
    return pairs


def check_label(path: Path) -> tuple[int, list[str]]:
    """返回 (框数量, 问题列表)。"""
    problems = []
    n = 0
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"{path.name}:{ln} 字段数 {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"{path.name}:{ln} 不是数字")
            continue
        if cls != 0:
            problems.append(f"{path.name}:{ln} 类别 {cls} 不是 0")
        if any(v < 0 or v > 1 for v in vals):
            problems.append(f"{path.name}:{ln} 坐标超出 0~1")
        if vals[2] <= 0 or vals[3] <= 0:
            problems.append(f"{path.name}:{ln} 宽高 <= 0")
        n += 1
    return n, problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="生成 YOLO 数据集")
    p.add_argument("--out", required=True)
    p.add_argument("--synth", default="", help="合成数据目录（含 images/ 和 labels/）")
    p.add_argument("--real-images", default="")
    p.add_argument("--real-labels", default="")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--names", default="block")
    p.add_argument("--max-empty-ratio", type=float, default=0.15,
                   help="空标签（纯背景）图片占比上限，防止训练成“什么都看不见”")
    args = p.parse_args(argv)

    pairs: list[tuple[Path, Path, str]] = []
    if args.synth:
        s = Path(args.synth)
        for img, lab in collect(s / "images", s / "labels"):
            pairs.append((img, lab, "synth"))
    if args.real_images:
        ri = Path(args.real_images)
        rl = Path(args.real_labels) if args.real_labels else ri.parent / "labels_raw"
        for img, lab in collect(ri, rl):
            pairs.append((img, lab, "real"))

    if not pairs:
        raise SystemExit("没有找到任何图文对，检查 --synth / --real-images")

    # 校验标签
    bad = 0
    empty_idx = []
    for i, (_, lab, _) in enumerate(pairs):
        n, problems = check_label(lab)
        bad += len(problems)
        if n == 0:
            empty_idx.append(i)
        for msg in problems[:3]:
            print(f"[bad] {msg}")

    # 控制空标签比例
    if empty_idx and len(empty_idx) / len(pairs) > args.max_empty_ratio:
        keep = int(len(pairs) * args.max_empty_ratio) - (len(pairs) - len(empty_idx))
        keep = max(0, keep)
        drop = set(empty_idx[keep:])
        pairs = [p for i, p in enumerate(pairs) if i not in drop]
        print(f"[info] 空标签太多，随机丢弃 {len(drop)} 张纯背景")

    random.Random(args.seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    splits = {"val": pairs[:n_val], "train": pairs[n_val:]}

    out = Path(args.out)
    for part in ("train", "val"):
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)

    for part, items in splits.items():
        for img, lab, _src in items:
            shutil.copy2(img, out / "images" / part / img.name)
            shutil.copy2(lab, out / "labels" / part / lab.name)

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: {args.names}\n",
        encoding="utf-8",
    )

    n_real = sum(1 for _, _, s in pairs if s == "real")
    print("\n===== 数据集 =====")
    print(f"总计 {len(pairs)} 张（实拍 {n_real} / 合成 {len(pairs) - n_real}）")
    print(f"train {len(splits['train'])}  val {len(splits['val'])}")
    print(f"空标签 {len(empty_idx)} 张，标签问题 {bad} 条")
    print(f"data.yaml → {out / 'data.yaml'}")
    if n_real == 0:
        print("⚠ 全是合成数据：训出来的模型在真实相机上会掉点，务必补实拍")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
