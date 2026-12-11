#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sim_zone2_render.py —— 把闭环仿真的关键帧画成「模拟摄像头画面」

画的是针孔相机投影下的整块场地（白入口 + 红垫 + 蓝垫）+ 固件会输出的识别框。
不是拍照，是几何推演，用来预判「车走到某处时画面应该长什么样」。

用法：python pc/sim_zone2_render.py
输出：runs/sim_frames/*.png
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim_zone2_closedloop as sc
from PIL import Image, ImageDraw, ImageFont

OUT = Path(r"E:\robot_vision\runs\sim_frames")
SCALE = 2
W, H = sc.W_IMG * SCALE, sc.H_IMG * SCALE
PITCH = 20.0

COL_BG = (44, 44, 48)
COL_WHITE = (230, 230, 226)
COL_RED = (198, 66, 58)
COL_BLUE = (38, 108, 210)
COL_FRAME = (255, 72, 72)
COL_MID = (110, 214, 152)
COL_TEXT = (255, 255, 255)


def get_font(size: int):
    for candidate in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_region(draw, x0, y0, x1, y1, pose, fill):
    """把世界坐标矩形投影到画面并填充。"""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    plane = [sc.to_cam_plane(X, Y, pose) for X, Y in corners]
    p = PITCH * sc.D2R
    fy_min = (1.0 - 250.0 * math.sin(p)) / math.cos(p)
    poly = sc.clip_near(plane, fy_min)
    if len(poly) < 3:
        return
    pts = sc.project_poly(poly, PITCH, 250.0)
    if len(pts) < 3:
        return
    draw.polygon([(q[0] * SCALE, q[1] * SCALE) for q in pts], fill=fill)


def render_one(row, idx: int):
    pose = (row["cx"], row["cy"], row["cyaw"])
    obs = row["obs"]
    t_ms = row["t_ms"]

    img = Image.new("RGB", (W, H), COL_BG)
    draw = ImageDraw.Draw(img)

    # 远 → 近：白入口区、左垫（红）、右垫（蓝）
    draw_region(draw, 0, 0, sc.FIELD, sc.ENTRY_Y, pose, COL_WHITE)
    draw_region(draw, 0, sc.ENTRY_Y, sc.PAD_SIDE, sc.FIELD, pose, COL_RED)
    draw_region(draw, sc.PAD_SIDE, sc.ENTRY_Y, sc.FIELD, sc.FIELD, pose, COL_BLUE)

    # 固件输出的识别框
    if obs:
        draw.rectangle(
            [obs["left"] * W, obs["top"] * H, obs["right"] * W, obs["btm"] * H],
            outline=COL_FRAME, width=3)

    # 画面中线（e=0 参考）
    draw.line([(W // 2, 0), (W // 2, H)], fill=COL_MID, width=1)

    # 左上角信息面板
    f = get_font(17)
    lines = [
        f"t={t_ms/1000:5.1f}s  #{row['photo']}  {row['act']}",
        f"相机位姿 x={pose[0]:.0f} y={pose[1]:.0f} yaw={pose[2]:+.1f}",
    ]
    if obs:
        lines += [
            f"top={obs['top']:.2f}  btm={obs['btm']:.2f}  area={obs['area']:.2f}",
            f"e={obs['e']:+.2f}  yest={obs['yest']:+.0f}",
        ]
    else:
        lines.append("无检测框（obs=None）")

    panel_h = 24 * len(lines) + 8
    draw.rectangle([0, 0, 330, panel_h], fill=(0, 0, 0))
    for i, s in enumerate(lines):
        draw.text((8, 5 + i * 24), s, font=f, fill=COL_TEXT)

    path = OUT / f"{idx:02d}.png"
    img.save(path)
    return path


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = sc.run("right", PITCH, verbose=False)
    rows = res["rows"]
    if not rows:
        print("仿真没有产生任何一步，检查脚本")
        return 1

    made = []
    for i, row in enumerate(rows[:6]):
        made.append(render_one(row, i + 1))
        print(f"  写出 {made[-1]}")

    print(f"\n共 {len(made)} 张，终态 {res['state']}，总时长 {res['total_ms']/1000:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
