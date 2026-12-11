#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合成区域二场地数据集（红区 / 蓝区 两类）。

为什么要有它：区域二的实拍数据要等相机装到车上才能采，先把训练链路和
模型结构跑通，等实拍到位直接替换/混训。

原理：区域二的场地是一个平面（1500×1500 mm），相机看成针孔模型，
平面到图像就是一个单应矩阵 H。所以：
    1) 在场地坐标系里画好红/蓝/白色垫（含 20 mm 胶带边界）；
    2) 按相机位姿（高度/俯仰/偏航/横滚）算 H，用 warpPerspective 把平面图
       投到图像上；
    3) 把每个色垫的矩形四角按同一个 H 投影，裁到画面内就是 YOLO 标注框。

这样标注是几何精确的（不是人工标的），而且能自动生成红蓝互换、各种
光照和相机偏摆，比手标快得多。

用法：
    python synth_zone2.py --out ..\\dataset\\zone2 --count 1200 --seed 0
    python synth_zone2.py --out ..\\dataset\\zone2 --count 20 --preview ..\\dataset\\zone2_preview

    # 域随机化（默认全关，关着的时候输出与历史数据集逐字节一致）
    python synth_zone2.py --out ..\\dataset\\zone2_dr --count 1200 --dr
    python synth_zone2.py --out ..\\dataset\\zone2_dr_stain --count 200 --dr-stain 0.8

相机位姿参数（--cam-height / --cam-pitch / --cam-fov）现在是估算值，
等机械给出实际安装高度和俯仰角后改默认值即可（TODO(机械) M1/M2）。

域随机化（v2 新增，全部默认 0=关闭）
------------------------------------
六个开关，思路都是"把合成域往真实相机那边推一点"：

| 开关 | 模拟什么 | 在哪儿生效 |
|---|---|---|
| `--dr-stain` | 色垫污渍/磨损（柔和色斑，深=脏、浅=磨白） | 场地贴图（透视正确） |
| `--dr-seam` | 色垫拼缝 + 胶带接缝（细线、短条银胶带） | 场地贴图（透视正确） |
| `--dr-spec` | 地面/色垫反光高光斑（加性椭圆光斑） | 成像后 |
| `--dr-motion` | 运动模糊（长度上限 px，见下面推导） | 成像后 |
| `--dr-wb` | 色温偏移（偏黄/偏蓝整体色偏） | 成像后 |
| `--dr-far` | 远处细节压缩（上半画面降采样再上采样） | 成像后 |

**运动模糊长度怎么定的**（`--dr-motion 6` 的含义是"核长在 1~6 px 之间随机"）：
* OV3660 在 QVGA + 自动曝光下典型曝光 ≈ 1/30 s（33 ms）；
* 单帧 2.1 s（板端实测），按《已确认参数》待确认项 9 的车速上限估 0.3 m/帧
  → 0.143 m/s → 33 ms 内位移 4.7 mm；
* 250 mm 高 / 20° 俯角下画面底部 1 px ≈ 1.5 mm 地面位移 → 约 3 px；
* 再留一倍余量（转向时角速度会让边缘模糊更大）→ 上限 6 px。
  这几个数都是**估算**，`--dr-motion` 直接给 px，方便调整。

**关键设计：域随机化的随机数从一个独立的 `dr_rng` 里取**，它由位姿字符串的
CRC32 派生，不消耗主 `rng`。所以 `--dr` 开与关、或者只开某一个开关时，
**生成出来的位姿序列、标注、文件名完全一致**（同一 seed 下）——
这样才能做"同一位姿、只差成像"的配对对照实验。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

# ---------------------------------------------------------------- 场地常量（规则 V1.3）
FIELD_W = 1500.0          # mm，x 向右
FIELD_H = 1500.0          # mm，y 向前（入口边为 0）
SPLIT_Y = 750.0           # 入口区 / 判别区分界
PAD_W = 750.0             # 每个色垫 750×750
TAPE = 20.0               # 边界胶带宽度（规则 1.1）

CLASS_ID = {"blue_zone": 0, "red_zone": 1}

# 出生点：起始框横向居中，近边距入口边 75 mm；框 400（正文）/350（图纸）见方案文档
START_EDGE_GAP = 75.0
START_FRAME = 400.0

# ---------------------------------------------------------------- 相机（估算，待机械确认）
CAM_HEIGHT_MM = 250.0     # TODO(机械) M1：相机离地高度
CAM_PITCH_DEG = 20.0      # TODO(机械) M1：向下俯角
CAM_FOV_H_DEG = 65.0      # OV3660 大致水平视场
IMG_W, IMG_H = 640, 480   # 采集分辨率（VGA）；训练时再缩到 320


# ---------------------------------------------------------------- 域随机化（默认全关）
# 全部为 0 时，本文件的行为与 v1 逐字节一致（有自检：见 docs\域随机化对照记录.md）
DR_DEFAULTS = {
    "stain": 0.0,     # 色垫污渍/磨损强度 0~1
    "seam": 0.0,      # 拼缝 + 胶带接缝概率 0~1
    "spec": 0.0,      # 反光高光斑概率 0~1
    "motion": 0.0,    # 运动模糊核长上限（px，0=关）
    "wb": 0.0,        # 色温偏移幅度 0~1（1 ≈ ±600K 的观感）
    "far": 0.0,       # 远处细节压缩强度 0~1
}
DR_STRONG = {"stain": 0.9, "seam": 0.8, "spec": 0.7, "motion": 6.0, "wb": 0.8, "far": 0.9}


def dr_from_args(args) -> dict | None:
    """把命令行开关收成一个 dict；全 0（或全不传）→ None（= 完全走老路径）。"""
    dr = dict(DR_DEFAULTS)
    if getattr(args, "dr", False):
        dr.update(DR_STRONG)
    for k in DR_DEFAULTS:
        v = getattr(args, f"dr_{k}", None)
        if v is not None:
            dr[k] = float(v)
    return dr if any(v > 0 for v in dr.values()) else None


def dr_rng_for(pose: dict) -> random.Random:
    """域随机化专用的 RNG：只由位姿派生，**不消耗主 rng**。

    这样 --dr 开/关、单开某个开关时，位姿序列与标注完全一致，可以做配对对照。
    """
    key = "|".join(f"{pose[k]:.4f}" for k in
                   ("cam_x", "cam_y", "height", "pitch", "yaw", "roll")).encode()
    return random.Random(zlib.crc32(key))


def _paint_stains(img: np.ndarray, rng: random.Random, px_per_mm: float, strength: float) -> None:
    """色垫污渍 / 磨损：柔和的深色脏斑 + 浅色磨白斑（主要在判别区，入口区偶尔）。"""
    H, W = img.shape[:2]
    y_far = int((FIELD_H - SPLIT_Y) * px_per_mm)         # 判别区在贴图上半部分
    for dark in (True, False):
        c = np.array((38, 38, 42) if dark else (226, 228, 232), np.float32)
        layer = np.zeros((H, W), np.float32)
        for _ in range(rng.randint(3, 8)):
            if rng.random() < 0.8:
                cx, cy = rng.uniform(0, W), rng.uniform(0, max(1, y_far))
            else:
                cx, cy = rng.uniform(0, W), rng.uniform(max(1, y_far), H)
            ax = rng.uniform(25, 220) * px_per_mm
            ay = rng.uniform(20, 160) * px_per_mm
            cv2.ellipse(layer, (int(cx), int(cy)), (int(ax), int(ay)), rng.uniform(0, 180),
                        0, 360, rng.uniform(0.4, 1.0), -1)
        layer = cv2.GaussianBlur(layer, (0, 0), max(3.0, 10 * px_per_mm))
        a = np.clip(layer, 0, 1)[..., None] * (0.22 * strength)
        img[:] = np.clip(img.astype(np.float32) * (1 - a) + c * a, 0, 255).astype(np.uint8)


def _paint_seams(img: np.ndarray, rng: random.Random, px_per_mm: float, strength: float) -> None:
    """色垫拼缝（细深线）+ 胶带接缝（贴在边线上的短银条）。"""
    H, W = img.shape[:2]
    if rng.random() > strength:
        return
    y_split = int((FIELD_H - SPLIT_Y) * px_per_mm)
    for _ in range(rng.randint(1, 3)):                      # 拼缝：竖直方向为主
        x = rng.uniform(0.08, 0.92) * W
        cv2.line(img, (int(x), 0), (int(x + rng.uniform(-30, 30)), y_split),
                 (66, 66, 70), max(1, int(rng.uniform(1.0, 2.5) * px_per_mm)))
    for _ in range(rng.randint(1, 2)):                      # 拼缝：横向一条
        y = rng.uniform(0.1, 0.9) * y_split
        cv2.line(img, (0, int(y)), (W, int(y + rng.uniform(-20, 20))),
                 (70, 70, 74), max(1, int(rng.uniform(1.0, 2.0) * px_per_mm)))
    for _ in range(rng.randint(2, 5)):                      # 胶带接缝：短条银灰
        if rng.random() < 0.5:
            x = rng.uniform(0.1, 0.9) * W
            L = rng.uniform(30, 120) * px_per_mm
            cv2.line(img, (int(x), int(y_split - L / 2)), (int(x + rng.uniform(-8, 8)),
                                                          int(y_split + L / 2)),
                     (168, 172, 176), max(1, int(rng.uniform(2.0, 5.0) * px_per_mm)))
        else:
            y = rng.uniform(0.1, 0.95) * H
            L = rng.uniform(30, 120) * px_per_mm
            cv2.line(img, (int(rng.uniform(0, W)), int(y)),
                     (int(rng.uniform(0, W)) + int(L), int(y + rng.uniform(-6, 6))),
                     (172, 175, 180), max(1, int(rng.uniform(2.0, 5.0) * px_per_mm)))


def _add_specular(img: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    """地面/色垫反光：1~2 个加性椭圆高光斑（过曝到 255 的那种白斑）。"""
    if rng.random() > strength:
        return img
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    add = np.zeros((H, W), np.float32)
    for _ in range(rng.randint(1, 2)):
        cx, cy = rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.85) * H
        sx, sy = rng.uniform(0.04, 0.22) * W, rng.uniform(0.02, 0.10) * H
        add += rng.uniform(30, 85) * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    return np.clip(img.astype(np.float32) + add[..., None], 0, 255)


def _motion_blur(img: np.ndarray, rng: random.Random, max_len: float) -> np.ndarray:
    """运动模糊：画一条线当卷积核（长度 1~max_len px，方向以横向为主）。"""
    L = rng.uniform(1.0, max(1.01, max_len))
    if L < 1.3:
        return img
    ang = rng.choice([0.0, 0.0, 0.0, rng.uniform(-18, 18)])
    n = int(2 * math.ceil(L)) + 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx, dy = L * math.cos(math.radians(ang)) / 2, L * math.sin(math.radians(ang)) / 2
    cv2.line(k, (int(c - dx), int(c - dy)), (int(c + dx), int(c + dy)), 1.0, 1)
    s = float(k.sum())
    if s <= 0:
        return img
    return cv2.filter2D(img, -1, k / s)


def _apply_wb(img: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    """色温偏移：偏黄（R↑B↓）或偏蓝（B↑R↓），可叠加轻微绿/品红。"""
    if strength <= 0:
        return img
    k = rng.uniform(-1, 1) * strength
    g = np.array([1.0 - 0.20 * k, 1.0 - 0.03 * k, 1.0 + 0.20 * k], np.float32)   # BGR
    return np.clip(img.astype(np.float32) * g, 0, 255)


def _far_compress(img: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    """远处细节压缩：上半画面（远场）降采样再上采样，模拟远距离像素不足。

    真实相机是"越远的地面在内参下占的像素越少"；这里用一条竖直渐变
    （画面顶部强、y≈0.55H 以下不处理）近似，简单且方向正确。
    """
    H, W = img.shape[:2]
    k = rng.uniform(2.0, 4.0)
    small = cv2.resize(img, (max(1, int(W / k)), max(1, int(H / k))),
                       interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    ramp = np.clip((0.55 - np.linspace(0.0, 1.0, H)) / 0.55, 0.0, 1.0).astype(np.float32)
    a = (ramp[:, None] * strength)[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + up.astype(np.float32) * a, 0, 255)



# ---------------------------------------------------------------- 相机模型
def camera_homography(cam_xy, height, pitch_deg, yaw_deg, roll_deg, fov_h_deg, w, h):
    """场地平面(mm) → 图像(px) 的单应矩阵（3×3）。"""
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    # 相机三轴在世界系（X 右 / Y 前 / Z 上）下的方向
    zc = np.array([sy * cp, cy * cp, -sp])          # 前（朝下偏 pitch）
    xc = np.array([cy, -sy, 0.0])                    # 右
    yc = np.cross(zc, xc)                            # 下
    # 横滚：绕光轴转
    xc, yc = cr * xc + sr * yc, -sr * xc + cr * yc

    f = (w / 2.0) / math.tan(math.radians(fov_h_deg) / 2.0)
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])

    # 平面点 (X, Y, 0) 相对相机 (camx, camy, height) 的位移是
    #   d = (X-camx, Y-camy, -height)
    # 相机坐标 = M @ d（M 的三行就是相机的右/下/前三轴在世界系下的方向）
    M = np.stack([xc, yc, zc], axis=0)
    Mw = np.empty((3, 3))
    Mw[:, 0] = M[:, 0]
    Mw[:, 1] = M[:, 1]
    Mw[:, 2] = -height * M[:, 2] - cam_xy[0] * M[:, 0] - cam_xy[1] * M[:, 1]
    return K @ Mw


# ---------------------------------------------------------------- 场地贴图
def paint_field(red_left: bool, rng: random.Random, npr, px_per_mm: float = 1.0,
                color_jitter: float = 1.0, dr: dict | None = None,
                dr_rng: random.Random | None = None) -> np.ndarray:
    """在场地坐标系里画一张俯视贴图（y 轴向上 -> 图像行需要翻转）。

    dr 不为 None 时追加域随机化纹理（污渍/拼缝），它们画在贴图上，
    因此会跟着透视正确变形 —— 这是"贴图域"的随机化。
    dr_rng 与主 rng 分开，保证位姿序列不受开关影响。
    """
    W = int(FIELD_W * px_per_mm)
    H = int(FIELD_H * px_per_mm)
    img = np.full((H, W, 3), 235, np.uint8)          # 白底（入口区）

    def rect(x0, y0, x1, y1, bgr):
        p0 = (int(x0 * px_per_mm), int((FIELD_H - y1) * px_per_mm))
        p1 = (int(x1 * px_per_mm), int((FIELD_H - y0) * px_per_mm))
        cv2.rectangle(img, p0, p1, bgr, -1)

    # 色垫底色（BGR）：红垫、蓝垫，带随机偏色
    j = lambda v: max(0, min(255, int(v + rng.uniform(-1, 1) * 18 * color_jitter)))
    red = (j(70), j(70), j(210))        # BGR 偏红的粉
    blue = (j(205), j(150), j(110))     # BGR 偏蓝
    if red_left:
        rect(0, SPLIT_Y, PAD_W, FIELD_H, red)
        rect(PAD_W, SPLIT_Y, FIELD_W, FIELD_H, blue)
    else:
        rect(0, SPLIT_Y, PAD_W, FIELD_H, blue)
        rect(PAD_W, SPLIT_Y, FIELD_W, FIELD_H, red)

    # 胶带边界（深灰 20 mm）
    t = TAPE * px_per_mm
    cv2.line(img, (int(W / 2), int((FIELD_H - SPLIT_Y) * px_per_mm)),
             (int(W / 2), 0), (90, 90, 90), int(t))
    cv2.line(img, (0, int((FIELD_H - SPLIT_Y) * px_per_mm)),
             (W - 1, int((FIELD_H - SPLIT_Y) * px_per_mm)), (90, 90, 90), int(t))
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (90, 90, 90), int(t))

    # 布纹/污渍噪点（真色垫不是纯色）
    noise = npr.uniform(-14, 14, (H, W, 3))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # ---- 域随机化（贴图域）：污渍/磨损、拼缝与胶带接缝 ----
    if dr and dr_rng is not None:
        if dr.get("stain", 0) > 0:
            _paint_stains(img, dr_rng, px_per_mm, float(dr["stain"]))
        if dr.get("seam", 0) > 0:
            _paint_seams(img, dr_rng, px_per_mm, float(dr["seam"]))
    return img


def field_rects(red_left: bool):
    """返回 [(类名, x0, y0, x1, y1)]（场地 mm，y 向上）。"""
    if red_left:
        return [("red_zone", 0, SPLIT_Y, PAD_W, FIELD_H),
                ("blue_zone", PAD_W, SPLIT_Y, FIELD_W, FIELD_H)]
    return [("blue_zone", 0, SPLIT_Y, PAD_W, FIELD_H),
            ("red_zone", PAD_W, SPLIT_Y, FIELD_W, FIELD_H)]


# ---------------------------------------------------------------- 生成单张
def make_sample(rng: random.Random, cam_height, cam_pitch, cam_fov, ppx=1.0,
                dr: dict | None = None):
    """生成一张图 + 标注。dr=None 时行为与 v1 完全一致（含 RNG 消耗顺序）。"""
    red_left = rng.random() < 0.5

    # 相机位姿：在出生框内随机微动 + 姿态抖动
    cx = FIELD_W / 2 + rng.uniform(-60, 60)
    cy = START_EDGE_GAP + START_FRAME / 2 + rng.uniform(-40, 40)
    yaw = rng.uniform(-18, 18)               # 车头没对正
    pitch = cam_pitch + rng.uniform(-6, 6)
    roll = rng.uniform(-4, 4)
    h = cam_height + rng.uniform(-25, 25)

    Hm = camera_homography((cx, cy), h, pitch, yaw, roll, cam_fov, IMG_W, IMG_H)
    if not np.all(np.isfinite(Hm)):
        return None

    # 域随机化用的独立 RNG：只由位姿派生，不消耗主 rng（保证配对对照）
    dr_rng = dr_rng_for({"cam_x": cx, "cam_y": cy, "height": h, "pitch": pitch,
                         "yaw": yaw, "roll": roll}) if dr else None

    npr = np.random.default_rng(rng.getrandbits(32))
    field = paint_field(red_left, rng, npr, ppx, dr=dr, dr_rng=dr_rng)
    S = np.diag([1.0 / ppx, 1.0 / ppx, 1.0])       # 贴图 px → mm
    S[1, 2] = FIELD_H                               # 翻转 y：贴图行 0 是 y=+1500
    S[1, 1] = -1.0 / ppx
    Htot = Hm @ S
    try:
        img = cv2.warpPerspective(field, Htot, (IMG_W, IMG_H),
                                  flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
    except cv2.error:
        return None

    # 标注：把每个色垫的矩形四角投影，裁到画面内
    labels = []
    frame_poly = np.array([[0, 0], [IMG_W - 1, 0], [IMG_W - 1, IMG_H - 1], [0, IMG_H - 1]],
                          np.float32)
    for name, x0, y0, x1, y1 in field_rects(red_left):
        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        # 只保留相机前方的角点（w>0），否则投影无意义
        w = (Hm @ np.hstack([quad, np.ones((4, 1), np.float32)]).T)[2]
        if (w <= 1e-6).any():
            continue
        proj = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        if not np.isfinite(proj).all():
            continue
        # 只取真正落在画面里的部分，避免画外角点把框撑大
        area, inter = cv2.intersectConvexConvex(proj.reshape(-1, 1, 2), frame_poly.reshape(-1, 1, 2))
        if inter is None or area <= 0:
            continue
        inter = inter.reshape(-1, 2)
        xs, ys = inter[:, 0], inter[:, 1]
        bx0, bx1 = xs.min(), xs.max()
        by0, by1 = ys.min(), ys.max()
        if bx1 - bx0 < 8 or by1 - by0 < 8:
            continue
        if (bx1 - bx0) * (by1 - by0) / (IMG_W * IMG_H) < 0.02:
            continue
        if area / (IMG_W * IMG_H) < 0.01:      # 可见面积太小也不学
            continue
        labels.append((CLASS_ID[name],
                       (bx0 + bx1) / 2 / IMG_W, (by0 + by1) / 2 / IMG_H,
                       (bx1 - bx0) / IMG_W, (by1 - by0) / IMG_H))

    if not labels:
        return None

    # 成像效果：光照不均、暗角、模糊、噪声、JPEG 压缩
    gain = rng.uniform(0.65, 1.25)
    img = np.clip(img.astype(np.float32) * gain, 0, 255)
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    r2 = ((xx - IMG_W / 2) ** 2 + (yy - IMG_H / 2) ** 2) / (IMG_W * IMG_H)
    vign = 1.0 - rng.uniform(0.0, 0.35) * r2
    shade = np.float32(1.0) - rng.uniform(0.0, 0.25) * (yy / IMG_H) * rng.choice([1, -1])
    img = img * vign[..., None] * shade[..., None]

    # ---- 域随机化（成像域）：反光高光、运动模糊、色温、远处细节压缩 ----
    if dr and dr_rng is not None:
        if dr.get("spec", 0) > 0:
            img = _add_specular(img, dr_rng, float(dr["spec"]))
        if dr.get("motion", 0) > 0:
            img = _motion_blur(np.clip(img, 0, 255).astype(np.uint8), dr_rng,
                               float(dr["motion"])).astype(np.float32)
        if dr.get("wb", 0) > 0:
            img = _apply_wb(img, dr_rng, float(dr["wb"]))
        if dr.get("far", 0) > 0:
            img = _far_compress(np.clip(img, 0, 255).astype(np.uint8), dr_rng,
                                float(dr["far"])).astype(np.float32)

    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (k, k), 0).astype(np.float32)
    img = np.clip(img + npr.normal(0, rng.uniform(1.5, 5.0), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        q = rng.randint(55, 90)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, labels


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="合成区域二数据集")
    ap.add_argument("--out", required=True, help="输出目录（生成 images/ labels/）")
    ap.add_argument("--count", type=int, default=1200)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cam-height", type=float, default=CAM_HEIGHT_MM)
    ap.add_argument("--cam-pitch", type=float, default=CAM_PITCH_DEG)
    ap.add_argument("--cam-fov", type=float, default=CAM_FOV_H_DEG)
    ap.add_argument("--preview", default="", help="另存带框预览图的目录")
    # ---- 域随机化开关（默认全关；关着时输出与历史数据集逐字节一致）----
    ap.add_argument("--dr", action="store_true",
                    help="打开全部域随机化（= stain 0.9 / seam 0.8 / spec 0.7 / "
                         "motion 6 / wb 0.8 / far 0.9）")
    ap.add_argument("--dr-stain", type=float, default=None, help="色垫污渍磨损强度 0~1")
    ap.add_argument("--dr-seam", type=float, default=None, help="拼缝+胶带接缝概率 0~1")
    ap.add_argument("--dr-spec", type=float, default=None, help="反光高光斑概率 0~1")
    ap.add_argument("--dr-motion", type=float, default=None, help="运动模糊核长上限 px")
    ap.add_argument("--dr-wb", type=float, default=None, help="色温偏移幅度 0~1")
    ap.add_argument("--dr-far", type=float, default=None, help="远处细节压缩强度 0~1")
    ap.add_argument("--dr-preview-dir", default="",
                    help="另存域随机化前后对比图（只影响预览，不影响数据集）")
    args = ap.parse_args(argv)

    dr = dr_from_args(args)
    out = Path(args.out)
    rng = random.Random(args.seed)
    n_val = int(args.count * args.val_ratio)
    total = {"train": 0, "val": 0}
    keep = {"train": 0, "val": 0}
    if dr:
        print(f"[dr] 域随机化开启：{ {k: v for k, v in dr.items() if v > 0} }")

    for part in ("train", "val"):
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
    if args.preview:
        Path(args.preview).mkdir(parents=True, exist_ok=True)

    want = {"val": n_val, "train": args.count - n_val}
    for part in ("val", "train"):
        tries = 0
        while keep[part] < want[part] and tries < want[part] * 20:
            tries += 1
            r = make_sample(rng, args.cam_height, args.cam_pitch, args.cam_fov, dr=dr)
            if r is None:
                continue
            img, labels = r
            stem = f"{part}_{keep[part]:06d}"
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                continue
            buf.tofile(str(out / "images" / part / f"{stem}.jpg"))   # 中文路径安全
            with open(out / "labels" / part / f"{stem}.txt", "w", encoding="utf-8") as fh:
                for c, cx, cy, w, h in labels:
                    fh.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            keep[part] += 1
            if args.preview and keep[part] <= 12:
                vis = img.copy()
                for c, cx, cy, w, h in labels:
                    x0 = int((cx - w / 2) * IMG_W); y0 = int((cy - h / 2) * IMG_H)
                    x1 = int((cx + w / 2) * IMG_W); y1 = int((cy + h / 2) * IMG_H)
                    col = (255, 128, 0) if c == 0 else (0, 0, 255)   # 蓝=橙框 红=红框
                    cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
                    cv2.putText(vis, "blue" if c == 0 else "red", (x0, max(12, y0 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                ok2, buf2 = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok2:
                    buf2.tofile(str(Path(args.preview) / f"{stem}.jpg"))
        total[part] = want[part]

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: blue_zone\n  1: red_zone\n",
        encoding="utf-8")
    (out / "synth_meta.json").write_text(json.dumps({
        "seed": args.seed, "count": args.count,
        "cam_height_mm": args.cam_height, "cam_pitch_deg": args.cam_pitch,
        "cam_fov_h_deg": args.cam_fov,
        "domain_random": dr if dr else "off",
        "note": "相机参数为估算值，待机械确认后重生成",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("===== 合成数据集 =====")
    print(f"train {keep['train']}  val {keep['val']}")
    print(f"data.yaml → {out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
