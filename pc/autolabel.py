#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""自动预标注：用颜色基线给实拍帧打上初版 YOLO 标签，人工只改错的。

为什么这么做：
    手画 300 张框要两三个小时；颜色方案在"蓝底 + 木块"这种高对比场景准确率
    已经不错，先出一版框，再在 labelImg 里只改漏检/误检，能省 70% 时间。

用法：
    python autolabel.py --images ../dataset/raw --labels ../dataset/labels_raw \
                        --preview ../dataset/preview

输出：
    <labels>/img_00001.txt   YOLO 格式（cls cx cy w h，归一化）
    <preview>/img_00001.jpg  画好框的预览图，方便快速扫一眼
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vision_server import ColorDetector  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def to_yolo(box: dict, w: int, h: int) -> str:
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def draw(img, boxes) -> np.ndarray:
    vis = img.copy()
    for b in boxes:
        p1 = (int(b["x1"]), int(b["y1"]))
        p2 = (int(b["x2"]), int(b["y2"]))
        cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
        cv2.putText(vis, f"{b['conf']:.2f}", (p1[0], max(12, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="颜色基线自动预标注")
    p.add_argument("--images", required=True, help="实拍帧目录")
    p.add_argument("--labels", default="", help="输出标签目录，默认 <images>/../labels_raw")
    p.add_argument("--preview", default="", help="预览图目录，默认不生成")
    p.add_argument("--min-area", type=int, default=400)
    p.add_argument("--max-area", type=int, default=80000)
    args = p.parse_args(argv)

    src = Path(args.images)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMG_EXTS)
    if not files:
        raise SystemExit(f"{src} 里没有图片")

    lab_dir = Path(args.labels) if args.labels else src.parent / "labels_raw"
    lab_dir.mkdir(parents=True, exist_ok=True)
    prev_dir = Path(args.preview) if args.preview else None
    if prev_dir:
        prev_dir.mkdir(parents=True, exist_ok=True)

    det = ColorDetector(args.min_area, args.max_area)
    total_boxes = 0
    empty, skipped = 0, 0

    for i, f in enumerate(files, 1):
        img = cv2.imread(str(f))
        if img is None:
            skipped += 1
            continue
        h, w = img.shape[:2]
        boxes = det.detect(img)

        if not boxes:
            # 没有木块：保留空标签当负样本，但数量要控制，别把"漏检"学成"没有"
            (lab_dir / f"{f.stem}.txt").write_text("", encoding="utf-8")
            empty += 1
        else:
            lines = [to_yolo(b, w, h) for b in boxes]
            (lab_dir / f"{f.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            total_boxes += len(boxes)

        if prev_dir:
            ok, buf = cv2.imencode(".jpg", draw(img, boxes))
            if ok:
                buf.tofile(str(prev_dir / f"{f.stem}.jpg"))

        if i % 25 == 0:
            print(f"[auto] {i}/{len(files)}  累计框 {total_boxes}  空帧 {empty}", flush=True)

    print(f"\n完成：{len(files)} 张，框 {total_boxes} 个，空标签 {empty} 张，读失败 {skipped} 张")
    print(f"标签目录 {lab_dir}")
    if prev_dir:
        print(f"预览目录 {prev_dir}")
    print("提示：空标签那几张一定要抽检——如果画面里明明有木块却被判成空，"
          "说明颜色阈值没覆盖到，先调 ColorDetector 的 HSV 范围。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
