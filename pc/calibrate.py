#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""相机标定：把像素坐标映射成场地毫米坐标。

两种方式：

1) 四点标定（推荐，最省事）
   在场地四角各放一个明显的标记（或直接用蓝底四角），拍一张照片：
       python calibrate.py --image field.jpg --points "0,0 500,0 500,300 0,300"
   --points 是这 4 个点在**场地坐标**下的位置（mm，按你点选顺序）。
   点的时候从左下角开始逆时针：左下 → 右下 → 右上 → 左上。

2) 棋盘格标定
   打印 8x6 棋盘格（方格边长已知），拍一张：
       python calibrate.py --image board.jpg --chess 9 6 --square 25

输出的 calib.json 会被 vision_server.py 自动读取。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def order_quad(pts: np.ndarray) -> np.ndarray:
    """把 4 个点整理成 左下、右下、右上、左上 的顺序。"""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    # 左上 = x+y 最小，右下 = x+y 最大；右上 = x-y 最大，左下 = x-y 最小
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]
    # 转成 左下 → 右下 → 右上 → 左上
    return np.array([bl, br, tr, tl], dtype=np.float32)


def parse_points(text: str) -> np.ndarray:
    pairs = text.replace(";", " ").split()
    if len(pairs) != 4:
        raise SystemExit("--points 需要 4 个点，例如 \"0,0 500,0 500,300 0,300\"")
    out = []
    for p in pairs:
        x, y = p.split(",")
        out.append((float(x), float(y)))
    return np.array(out, dtype=np.float32)


def fit_homography(px: np.ndarray, mm: np.ndarray) -> np.ndarray:
    """px 顺序：左下/右下/右上/左上；mm 顺序：与 --points 一致。"""
    H, _ = cv2.findHomography(px.reshape(-1, 1, 2), mm.reshape(-1, 1, 2), 0)
    if H is None:
        raise SystemExit("单应矩阵计算失败，检查 4 个点是否共线")
    return H


def report_error(H: np.ndarray, px: np.ndarray, mm: np.ndarray) -> float:
    proj = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - mm, axis=1)
    print("映射误差（mm）：", np.round(err, 2))
    return float(np.sqrt((err ** 2).mean()))


def save(H: np.ndarray, px: np.ndarray, mm: np.ndarray, out: Path, note: str = "") -> None:
    data = {
        "H": H.tolist(),
        "points_px": px.tolist(),
        "points_mm": mm.tolist(),
        "note": note or "像素→场地毫米，原点在场地左下角，X 向右 Y 向前",
    }
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存 {out}")


def click_four(img: np.ndarray, points_mm: np.ndarray) -> np.ndarray:
    """在图上点 4 个角，顺序：左下 → 右下 → 右上 → 左上。"""
    pts: list[tuple[int, int]] = []
    win = "calibrate: click 4 corners (BL, BR, TR, TL), r to reset, q to quit"

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = img.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 6, (0, 0, 255), -1)
            cv2.putText(vis, str(i + 1), (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, np.int32)], False, (0, 255, 0), 2)
        cv2.putText(vis, f"clicked {len(pts)}/4  (BL,BR,TR,TL)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("已取消")
        if key == ord("r"):
            pts.clear()
        if len(pts) == 4:
            break

    cv2.destroyAllWindows()
    clicked = np.array(pts, dtype=np.float32)
    ordered = order_quad(clicked)
    return ordered, points_mm


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="像素→毫米 标定")
    p.add_argument("--image", required=True)
    p.add_argument("--points", default="0,0 500,0 500,300 0,300",
                   help="四个角在场地坐标下的位置（mm），顺序 左下 右下 右上 左上")
    p.add_argument("--chess", nargs=2, type=int, metavar=("COLS", "ROWS"),
                   help="棋盘格内角点数量，例如 9 6")
    p.add_argument("--square", type=float, default=25.0, help="棋盘格边长 mm")
    p.add_argument("--out", default="calib.json")
    p.add_argument("--no-gui", action="store_true", help="用 --points 无法点选时，直接读 4 点像素坐标")
    p.add_argument("--px", default="", help="配合 --no-gui：4 个像素点，如 \"120,380 520,375 515,90 125,95\"")
    args = p.parse_args(argv)

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"读不到图片: {args.image}")
    print(f"图像尺寸 {img.shape[1]}x{img.shape[0]}")

    if args.chess:
        cols, rows = args.chess
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if not found:
            raise SystemExit("没找到棋盘格，换个角度/增加对比度再试")
        corners = corners.reshape(-1, 2).astype(np.float32)
        # 取四个外角（顺序：左下、右下、右上、左上）
        idx = [0, cols - 1, cols * rows - 1, cols * (rows - 1)]
        px = np.array([corners[i] for i in idx], dtype=np.float32)
        # 棋盘格坐标：每个角一格
        mm = np.array([[0, 0], [(cols - 1) * args.square, 0],
                       [(cols - 1) * args.square, (rows - 1) * args.square],
                       [0, (rows - 1) * args.square]], dtype=np.float32)
        # 棋盘格原点在图像里通常在左上，这里按图像方向重排
        px = order_quad(px)
        # 角点顺序已由 order_quad() 统一，mm 顺序与之一一对应，这里不需要再按图像方向重排
        note = f"棋盘格 {cols}x{rows}, 边长 {args.square}mm"
    else:
        points_mm = parse_points(args.points)
        if args.no_gui:
            px = parse_points(args.px) if args.px else None
            if px is None:
                raise SystemExit("--no-gui 需要 --px \"x1,y1 x2,y2 x3,y3 x4,y4\"")
            px = order_quad(px)
        else:
            px, points_mm = click_four(img, points_mm)
        mm = points_mm
        note = "人工点选"

    H = fit_homography(px, mm)
    rms = report_error(H, px, mm)
    save(H, px, mm, Path(args.out), note)
    print(f"RMS 误差 {rms:.2f} mm")
    if rms > 10:
        print("⚠ 误差偏大：检查点选顺序（必须是 左下→右下→右上→左上）或相机是否移动过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
