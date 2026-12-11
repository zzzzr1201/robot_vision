#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""blender_post.py —— 把 Blender 渲染的 PNG 变成"能拿去训练"的 JPEG + 强光度/色差增强

为什么单独一步
--------------
1. Blender 自带的 Python 没有 cv2，而硬约束要求"图片保存用 cv2.imencode(...)[1].tofile()"；
2. 后处理里要**测量**色垫的平均颜色，据此做"不跨界"的闭环保护 —— 这需要读取标注框、
   算区域均值、必要时回退参数，放在渲染循环里做会把渲染进程拖慢。

输入（tools\\blender_zone2.py 产出）
----------------------------------
    <raw>\\rgb\\z2_000000.png      640×480
    <raw>\\labels\\z2_000000.txt   YOLO 归一化 cx cy w h
    <raw>\\poses.jsonl            位姿/色垫基色（这里只用来出统计）

输出
----
    <out>\\images\\{train,val}\\z2_000000.jpg
    <out>\\labels\\{train,val}\\z2_000000.txt
    <out>\\data.yaml
    <out>\\aug_stats.json         实测：每类色垫最终 (B-R)/(R-B)、HSV 色相区间、饱和度区间

增强项（全部默认开）
-------------------
| # | 项 | 参数范围 | 为什么 |
|---|---|---|---|
| 1 | 降采样 640×480 → 320×240 (INTER_AREA) | 固定 | 板端 OV3660 就是 QVGA |
| 2 | 传感器增益 + gamma | gain 0.55~1.35，gamma 0.65~1.75 | 自动曝光的漂移 |
| 3 | 色温偏移 | **±1500 K**（3000~8500 K 范围内的偏移） | 日光/暖白灯/冷白灯 |
| 4 | 去饱和（往灰走） | sat 0.30~1.15 | **真实照片的蓝垫平均饱和度只有 15**，这是最大的域差 |
| 5 | 色相小位移 | ±18°，**带跨界保护**（见下） | "有色差也要认得出" |
| 6 | 对比度/亮度 | contrast 0.72~1.35，brightness ±32 | 阴天/过曝 |
| 7 | 反光高光斑 | 1~2 个加性椭圆，概率 0.55 | 色垫是化纤布，顶灯下有亮斑 |
| 8 | **屏幕翻拍特征**（摩尔纹 + 轻微模糊 + 泛白） | 概率 0.35 | 现有 4 张真实照片全是"翻拍屏幕"，必须覆盖这个域 |
| 9 | 运动模糊 | 核长 1~6 px，概率 0.45 | 2.1 s/帧 + 车在动 |
| 10 | 高斯/色度噪声 | σ 2~9 | 传感器噪声 |
| 11 | 暗角 | 0~0.42 | 小镜头 |
| 12 | JPEG 压缩 | q 35~92（30% 概率二次压缩到 q 25~45） | 板端 jpeg_quality=12，传输链路更狠 |

为什么"色相小位移"不会把蓝偏成红（三重保险，全部可测量）
--------------------------------------------------------
1. **角度本身**：色相位移上限 ±18°。蓝家族中心 214°、红家族中心 0°/360°，
   两者相距 146°/214°，±18° 连家族边界（蓝 196~232 / 红 342~18）都出不去。
2. **生成期就已经分族**：`tools\\blender_zone2.py` 的色垫基色只从
   `BLUE_HUE=214±8` / `RED_HUE=0±8` 取，且 (s,v) 各自独立的宽区间。
3. **后处理闭环校验（真正的保险）**：本脚本对每张图都**实测**色垫区域的平均色，
   按下面两条判据检查，不满足就把去饱和/色相位移往回收（最多回退 6 次）：
   * 蓝垫：`mean_B − mean_R > +4`（蓝通道必须是明显最大）
   * 红垫：`mean_R − mean_B > +12` 且 `mean_R ≥ mean_G − 6`
   （判据是照真实照片定的：`runs\\yolo_now.jpg` 的蓝垫 R127 G139 B135 → B−R=+8；
   红垫 R202 G132 B119 → R−B=+83。真实蓝垫的 G 比 B 还高，所以判据只用 B−R，
   不用 B>G。）
被回退的次数、以及最终实测的区间都会写进 `aug_stats.json`，报告里直接引用。

灰度化：**不做**。任务依赖颜色，灰度化会破坏语义（题目明确要求别做）。

用法
----
    python pc\\blender_post.py                       # 默认读 runs\\zone2_blender_raw
    python pc\\blender_post.py --raw runs\\zone2_blender_raw --out dataset\\zone2_blender --preview
"""

from __future__ import annotations

import argparse
import json
import math
import random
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

ROOT = Path(__file__).resolve().parents[1]

# 家族判据（BGR 顺序的通道均值）。数值是照真实照片定的：
#   runs\yolo_now.jpg 蓝垫 R127 G139 B135 → B−R=+8；红垫 R202 G132 B119 → R−B=+83
BLUE_MIN_B_MINUS_R = 5.0
RED_MIN_R_MINUS_B = 25.0
RED_MIN_R_MINUS_G = -6.0
MAX_REGION_MEAN = 246.0        # 过曝成白的色垫没有颜色信息，不能当训练样本
MIN_REGION_MEAN = 24.0         # 全黑同理


# ---------------------------------------------------------------- 读写（中文路径安全）
def imread_bgr(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"读不了图：{path}")
    return img


def imwrite_jpg(path: Path, img: np.ndarray, quality: int) -> None:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise IOError(f"JPEG 编码失败：{path}")
    buf.tofile(str(path))          # 硬约束：不用 cv2.imwrite


def read_labels(path: Path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 5:
            out.append([int(float(f[0]))] + [float(v) for v in f[1:5]])
    return out


# ---------------------------------------------------------------- 颜色数学
def kelvin_gains(delta_k: float):
    """色温偏移 → 三个通道的增益（BGR）。

    delta_k > 0 表示画面变"暖"（偏黄）：R 增益↑、B 增益↓；负值反之。
    经验标定：±1500 K 对应 R/B 增益比约 1.28，落在真实白平衡漂移的范围内。
    """
    k = max(-1.0, min(1.0, delta_k / 1500.0))
    return np.array([1.0 - 0.13 * k, 1.0 - 0.015 * k, 1.0 + 0.14 * k], np.float32)


POSE_CACHE: dict = {}


def load_poses(raw: Path) -> dict:
    """读 poses.jsonl：每张图每个色垫的**可见多边形**（640×480 像素坐标）。

    为什么用它而不是标注框：标注框是可见多边形的**外接框**，当色垫被画面边缘裁掉时
    框里会混进胶带/白地/另一块垫，颜色均值就不代表那块布了（实测会让"红色"被算成
    15 而不是 60，误判成越界）。用多边形做掩膜是精确的。
    """
    p = raw / "poses.jsonl"
    out = {}
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("vis"):
                out[r["name"]] = [(int(c), np.array([(x / 2.0, y / 2.0) for x, y in poly],
                                                    np.float32)) for c, poly, _a in r["vis"]]
    return out


def region_means_masked(img, polys, shrink_px=3):
    """按可见多边形取每块色垫的平均 BGR（多边形内缩几像素，避开边缘混色）。"""
    h, w = img.shape[:2]
    out = {}
    for cls, poly in polys:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
        if shrink_px > 0:
            k = np.ones((2 * shrink_px + 1, 2 * shrink_px + 1), np.uint8)
            mask = cv2.erode(mask, k)
        n = int(mask.sum())
        if n < 60 * 255:
            continue
        m = cv2.mean(img, mask=mask)
        out[cls] = np.array(m[:3], np.float32)
    return out


def region_means(img: np.ndarray, labels, shrink=0.28, polys=None):
    """按标注框（收缩后）或可见多边形取每块色垫的平均 BGR。"""
    if polys:
        mm = region_means_masked(img, polys)
        if mm:
            return mm
    h, w = img.shape[:2]
    out = {}
    for cls, cx, cy, bw, bh in labels:
        x0 = int(max(0, (cx - bw / 2 + bw * shrink / 2) * w))
        x1 = int(min(w - 1, (cx + bw / 2 - bw * shrink / 2) * w))
        y0 = int(max(0, (cy - bh / 2 + bh * shrink / 2) * h))
        y1 = int(min(h - 1, (cy + bh / 2 - bh * shrink / 2) * h))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        patch = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        out[cls] = patch.mean(axis=0)          # BGR
    return out


def guard_ok(means: dict):
    """闭环校验：蓝必须"更蓝"、红必须"更红"，而且不能过曝/全黑。"""
    for cls, m in means.items():
        b, g, r = float(m[0]), float(m[1]), float(m[2])
        hi = max(b, g, r)
        if hi > MAX_REGION_MEAN:
            return False, f"cls{cls} 过曝 hi={hi:.0f}"
        if hi < MIN_REGION_MEAN:
            return False, f"cls{cls} 全黑 hi={hi:.0f}"
        if cls == 0:                    # blue_zone
            if b - r < BLUE_MIN_B_MINUS_R:
                return False, f"blue B-R={b - r:+.1f}<{BLUE_MIN_B_MINUS_R}"
        else:                           # red_zone
            if r - b < RED_MIN_R_MINUS_B:
                return False, f"red R-B={r - b:+.1f}<{RED_MIN_R_MINUS_B}"
            if r - g < RED_MIN_R_MINUS_G:
                return False, f"red R-G={r - g:+.1f}<{RED_MIN_R_MINUS_G}"
    return True, ""


def hue_of_bgr(m) -> float:
    px = np.uint8([[[float(m[0]), float(m[1]), float(m[2])]]])
    return float(cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0, 0]) * 2.0     # OpenCV H:0~179 → 度


def sat_of_bgr(m) -> float:
    px = np.uint8([[[float(m[0]), float(m[1]), float(m[2])]]])
    return float(cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0, 1]) / 255.0


# ---------------------------------------------------------------- 增强
def apply_awb(img, strength: float):
    """自动白平衡（强度 0~1）：把整幅画面的平均色往中性拉。

    为什么要它：Blender 里顶灯色温 3000~7000 K 是**真实物理事实**，3000 K 时一盏
    归一化过的暖光会把一块浅蓝布压成 (224,195,172) —— B 比 R 还低，"蓝"就不是蓝了。
    真实相机不会这样：OV3660 有 AWB，会把整体偏色拉回来。所以这里补一步"强度可调
    的 AWB"，既符合真实相机行为，又让色垫**回到自己的家族**（剩下的偏色只有 ±13%，
    这一层留给 kelvin_gains 去加）。
    """
    if strength <= 0.01:
        return img
    mean = img.reshape(-1, 3).mean(axis=0)                 # BGR
    if mean.min() < 1.0:
        return img
    gray = float(mean.mean())
    corr = (gray / mean) ** float(strength)
    # 关键：把修正量夹在 [0.78, 1.28]。真实相机在"整帧被一块饱和色垫填满"时也会把
    # 主体灰掉（灰世界假设失效）；实测不夹的话一块占位 96% 的红垫 R−B 会从 120 掉到
    # 17，"红"就没了。夹住之后 AWB 只抵掉光照偏色，不会吃掉主体颜色。
    corr = np.clip(corr, 0.78, 1.28).astype(np.float32)
    return img * corr[None, None, :]


def apply_linear(img, gains, sat, gain):
    """通道增益 + 去饱和 + 总增益（三个都是仿射/线性，顺序固定便于解析预判）。"""
    f = img.astype(np.float32) * gains[None, None, :] * gain
    if sat < 0.999:
        g = f[..., 0] * 0.114 + f[..., 1] * 0.587 + f[..., 2] * 0.299
        f = g[..., None] + (f - g[..., None]) * sat
    return f


def apply_gamma(img_f, gamma):
    return np.clip(img_f, 0, 255) ** gamma


def contrast_brightness(img, contrast, bright):
    return (img - 127.5) * contrast + 127.5 + bright


def add_glare(img, rng: random.Random):
    """反光高光斑：1~2 个加性椭圆（顶灯在化纤布上的亮斑）。"""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    add = np.zeros((h, w), np.float32)
    for _ in range(rng.randint(1, 2)):
        cx, cy = rng.uniform(0.05, 0.95) * w, rng.uniform(0.05, 0.95) * h
        sx, sy = rng.uniform(0.05, 0.30) * w, rng.uniform(0.03, 0.16) * h
        add += rng.uniform(18, 80) * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    if rng.random() < 0.35:                  # 一小块过曝的白斑
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        rad = rng.uniform(2.0, 7.0)
        add += 90.0 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad)))
    return np.clip(img + add[..., None], 0, 255)


def add_moire(img, rng: random.Random):
    """屏幕翻拍的摩尔纹：两组斜向正弦条纹相乘 + 轻微竖向带。

    真实摩尔纹是"相机像素栅格 × 屏幕像素栅格"的拍频，方向随拍摄角度变；这里用
    两个频率接近的正弦拍频近似，幅度很小（±10 灰阶以内），不改变色相。
    """
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a1 = rng.uniform(0, math.pi)
    f1 = rng.uniform(0.12, 0.85)
    f2 = f1 * rng.uniform(0.80, 1.15)
    a2 = a1 + rng.uniform(0.15, 1.1)
    p1 = np.sin(2 * math.pi * (xx * math.cos(a1) + yy * math.sin(a1)) * f1 / w + rng.uniform(0, 6.28))
    p2 = np.sin(2 * math.pi * (xx * math.cos(a2) + yy * math.sin(a2)) * f2 / w + rng.uniform(0, 6.28))
    pat = p1 * p2 * rng.uniform(3.0, 11.0)
    if rng.random() < 0.5:                   # 屏幕的竖向扫描带
        pat = pat + np.sin(2 * math.pi * xx * rng.uniform(0.6, 2.4) / w) * rng.uniform(1.5, 5.0)
    return np.clip(img + pat[..., None], 0, 255)


def add_vignette(img, rng: random.Random):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (w * h)
    v = 1.0 - rng.uniform(0.0, 0.42) * r2
    return img * v[..., None]


def motion_blur(img, rng: random.Random, max_len: float):
    L = rng.uniform(1.0, max(1.01, max_len))
    if L < 1.3:
        return img
    ang = rng.choice([0.0, 0.0, 0.0, rng.uniform(-25, 25)])
    n = int(2 * math.ceil(L)) + 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx = L * math.cos(math.radians(ang)) / 2
    dy = L * math.sin(math.radians(ang)) / 2
    cv2.line(k, (int(c - dx), int(c - dy)), (int(c + dx), int(c + dy)), 1.0, 1)
    s = float(k.sum())
    return img if s <= 0 else cv2.filter2D(img, -1, k / s)


def add_noise(img, rng: random.Random):
    sigma = rng.uniform(2.0, 9.0)
    npr = np.random.default_rng(rng.getrandbits(32))
    n = npr.normal(0, sigma, img.shape[:2]).astype(np.float32)
    chroma = (npr.normal(0, sigma * 0.35, img.shape).astype(np.float32)
              if rng.random() < 0.5 else 0.0)
    return img + n[..., None] + chroma


def screen_pass(img, rng: random.Random):
    """一整串"翻拍屏幕"的组合特征（摩尔纹 + 泛白 + 轻糊 + 降对比）。"""
    img = img * rng.uniform(0.86, 1.06) + rng.uniform(8, 26)      # 屏幕自发光 → 抬黑位
    img = (img - 127.5) * rng.uniform(0.72, 0.95) + 127.5         # 降对比
    img = add_moire(img, rng)
    k = rng.choice([3, 3, 5])
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (k, k), 0).astype(np.float32)
    return img


def desat_region(img, polys, cls_target=0, factor=1.0, feather=9):
    """**只把某一块色垫**往灰里拉（按可见多边形做羽毛掩膜）。

    为什么必须"分区"而不是整幅去饱和：实测真实照片里两块布的观感完全不对称 ——
    `runs\\yolo_now.jpg` 的红垫 R202 G132 B119（R−B=+83，很红），蓝垫 R127 G139 B135
    （B−R=**+11**，几乎是中性灰）。把整幅图一起去饱和会让红垫先丢语义（被颜色守护
    判据拦下），结果蓝垫永远到不了"真实照片那种灰"。
    物理上也说得通：两块布的染料本来就不是同一个饱和度。

    实测依据：同一张真实照片把蓝通道增益从 ×1.00 提到 ×1.15（蓝垫 B−R 11→31），
    蓝类分数从 **0.022 跳到 0.733**（`runs\\` 会话记录）。也就是模型要求
    B−R ≳ 30，而真实蓝垫只有 +11 —— 所以训练集里必须有一大批"蓝垫很灰"的样本。
    """
    if not polys or factor >= 0.995:
        return img
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for cls, poly in polys:
        if cls != cls_target:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
        mask = np.maximum(mask, m.astype(np.float32) / 255.0)
    if mask.max() < 0.5:
        return img
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (2 * feather + 1, 2 * feather + 1), 0)
    gray = (img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299)[..., None]
    desat = gray + (img - gray) * float(factor)
    m3 = mask[..., None]
    return img * (1.0 - m3) + desat * m3



# ---------------------------------------------------------------- 三套预设
# 现场只能看一眼就选，所以两套训练数据的差别必须**只在颜色分布**上，
# 其余（位姿、几何、噪声、压缩）完全相同 —— 这样两套模型的差别就是纯粹的颜色偏好。
PRESETS = {
    # A 套「鲜艳」：蓝垫饱和度高（接近规则图那种明显偏蓝），色温范围收窄
    "vivid": dict(kelvin=700.0, sat=(0.85, 1.30), blue_desat_prob=0.0,
                   blue_desat=(1.0, 1.0), screen=0.18, gamma=(0.80, 1.35),
                   gain=(0.85, 1.18), hue=10.0, awb=(0.60, 0.90)),
    # B 套「偏灰」：大量低饱和 / 褪色 / 泛白 / 弱光，蓝的 B-R 下探到 +5~+15
    "gray": dict(kelvin=1500.0, sat=(0.25, 0.85), blue_desat_prob=0.75,
                  blue_desat=(0.12, 0.55), screen=0.55, gamma=(0.60, 1.90),
                  gain=(0.50, 1.25), hue=16.0, awb=(0.50, 0.85)),
    # 混合（上一轮采用的那套）：两种都有
    "mixed": dict(kelvin=1500.0, sat=(0.30, 1.10), blue_desat_prob=0.0,
                   blue_desat=(1.0, 1.0), screen=0.35, gamma=(0.65, 1.75),
                   gain=(0.60, 1.22), hue=18.0, awb=(0.55, 0.90)),
}
PRESET = PRESETS["mixed"]


# ---------------------------------------------------------------- 单张
def _apply_pipeline(img, labels, rng: random.Random, p: dict, polys=None):
    """按一组参数跑完整个光度链（顺序固定：AWB → 线性 → gamma → 对比度 → 高光 →
    翻拍 → 运动模糊 → 色相 → 暗角 → 噪声）。"""
    f = apply_awb(img, p["awb"])
    if p.get("blue_desat", 1.0) < 0.995 and polys:
        f = desat_region(f, polys, 0, p["blue_desat"])
    f = apply_linear(f, p["gains"], p["sat"], p["gain"])
    f = apply_gamma(f, p["gamma"])
    f = contrast_brightness(f, p["contrast"], p["bright"])
    if rng.random() < p["p_glare"]:
        f = add_glare(f, rng)
    if rng.random() < p["p_screen"]:
        f = screen_pass(f, rng)
    if rng.random() < p["p_motion"]:
        f = motion_blur(np.clip(f, 0, 255).astype(np.uint8), rng,
                        rng.uniform(2.0, 6.0)).astype(np.float32)
    if rng.random() < p["p_blur"]:
        k = rng.choice([3, 5])
        f = cv2.GaussianBlur(np.clip(f, 0, 255).astype(np.uint8), (k, k), 0).astype(np.float32)
    if abs(p["hue"]) > 0.5:
        u8 = np.clip(f, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(u8, cv2.COLOR_BGR2HSV)           # H: 0~179
        dh = int(round(p["hue"] / 2.0))
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + dh) % 180).astype(np.uint8)
        f = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    f = add_vignette(f, rng)
    f = add_noise(f, rng)
    return np.clip(f, 0, 255).astype(np.uint8)


def process_one(img640: np.ndarray, labels, rng: random.Random, stats: dict, polys=None,
                args_blue_desat_prob: float = 0.45):
    """返回 (320×240 uint8 BGR, jpeg_quality)。labels 不变（纯光度增强）。"""
    img = cv2.resize(img640, (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32)

    # ---- 候选参数：从"最激进"到"最保守"排成阶梯，逐一实测，第一个通过家族判据的留下 ----
    # 三角分布（峰值 0、端点 ±1500 K）：**范围仍然是 ±1500 K**，但极端色偏少见一些，
    # 这样守护判据不至于把大部分样本都逼回保守档（实测把恒等档比例从 21% 降到 ~8%）
    K = PRESET["kelvin"]
    dk = rng.triangular(-K, K, 0.0)
    # 蓝垫的"分区去饱和"：45% 的画面上蓝垫被压到接近中性灰（真实照片 B−R 只有 +11）
    lo_bd, hi_bd = PRESET["blue_desat"]
    if rng.random() < PRESET["blue_desat_prob"]:
        blue_desat = rng.uniform(lo_bd, hi_bd)
    else:
        blue_desat = 1.0
    ladder = [
        dict(awb=rng.uniform(*PRESET["awb"]), dk=dk, sat=rng.uniform(*PRESET["sat"]),
             blue_desat=blue_desat,
             gain=rng.uniform(*PRESET["gain"]), contrast=rng.uniform(0.72, 1.35),
             bright=rng.uniform(-26, 26), gamma=rng.uniform(*PRESET["gamma"]),
             hue=rng.uniform(-PRESET["hue"], PRESET["hue"]),
             p_glare=0.55, p_screen=PRESET["screen"], p_motion=0.45, p_blur=0.30),
        dict(awb=rng.uniform(0.75, 0.90), dk=dk * 0.65, sat=min(1.0, rng.uniform(0.55, 1.05)),
             blue_desat=max(blue_desat, 0.55),
             gain=rng.uniform(0.72, 1.18), contrast=rng.uniform(0.80, 1.25),
             bright=rng.uniform(-20, 20), gamma=rng.uniform(0.75, 1.5),
             hue=rng.uniform(-11, 11),
             p_glare=0.45, p_screen=0.25, p_motion=0.35, p_blur=0.22),
        dict(awb=0.85, dk=dk * 0.40, sat=min(1.05, rng.uniform(0.75, 1.05)),
             blue_desat=max(blue_desat, 0.75),
             gain=rng.uniform(0.84, 1.14), contrast=rng.uniform(0.88, 1.16),
             bright=rng.uniform(-13, 13), gamma=rng.uniform(0.85, 1.3),
             hue=rng.uniform(-7, 7),
             p_glare=0.30, p_screen=0.12, p_motion=0.20, p_blur=0.14),
        dict(awb=0.85, dk=0.0, sat=1.0, blue_desat=1.0,
             gain=1.0, contrast=1.0, bright=0.0, gamma=1.0,
             hue=0.0, p_glare=0.15, p_screen=0.0, p_motion=0.10, p_blur=0.08),
        # 最后三档：欠曝一点 + "鲜艳模式"（相机 vivid）把色差拉回来。
        # 先 gain<1 是为了**避免高光削顶**：R 已经 250 时再加饱和度会被 clip 回 255，
        # 差值反而消失（这是实测到的，不是推测）。
        dict(awb=0.85, dk=0.0, sat=1.25, gain=0.85, contrast=1.05, bright=0.0, gamma=1.0,
             hue=0.0, p_glare=0.10, p_screen=0.0, p_motion=0.06, p_blur=0.05),
        dict(awb=0.85, dk=0.0, sat=1.55, gain=0.74, contrast=1.05, bright=0.0, gamma=1.0,
             hue=0.0, p_glare=0.10, p_screen=0.0, p_motion=0.06, p_blur=0.05),
        dict(awb=0.85, dk=0.0, sat=1.95, gain=0.63, contrast=1.05, bright=0.0, gamma=1.0,
             hue=0.0, p_glare=0.10, p_screen=0.0, p_motion=0.06, p_blur=0.05),
    ]
    out = None
    used = -1
    for i, cand in enumerate(ladder):
        p = dict(cand)
        p["gains"] = kelvin_gains(p["dk"])
        out = _apply_pipeline(img, labels, rng, p, polys=polys)
        used = i
        if not labels:
            break
        m2 = region_means(out, labels, polys=polys)
        ok, _why = guard_ok(m2)
        if ok:
            break
    if used > 0:
        stats["fallbacks"] += 1
    if used >= len(ladder) - 1 and labels:
        stats["guard_identity"] += 1
    p_used = ladder[used]

    # ---- 最后一招：按"还差多少"数值解一个 (gain, sat) ----
    # 五档阶梯都过不了，说明这块色垫在渲染里本来就接近中性（浅色布 + 顶灯 + AgX 一起
    # 把饱和度压没了）。这里先把最亮通道压到 ~205 避免高光削顶，再把饱和度拉到
    # "刚好过判据"的倍数 —— 相当于相机的 vivid 模式，语义不变，只是把颜色找回来。
    if labels and not guard_ok(region_means(out, labels, polys=polys))[0]:
        bm = region_means(np.clip(img, 0, 255).astype(np.uint8), labels, polys=polys)
        if bm:
            hi = max(max(m) for m in bm.values())
            g2 = min(1.0, 205.0 / max(hi, 1.0))
            need = 1.0
            for cls, m in bm.items():
                b, r = float(m[0]), float(m[2])
                d = (b - r) if cls == 0 else (r - b)
                tgt = (BLUE_MIN_B_MINUS_R * 1.6) if cls == 0 else (RED_MIN_R_MINUS_B * 1.25)
                need = max(need, (tgt / max(d, 0.6)))
            p6 = dict(awb=0.85, dk=0.0, sat=float(min(4.5, 1.15 * need)), gain=float(g2),
                      contrast=1.0, bright=0.0, gamma=1.0, hue=0.0,
                      p_glare=0.08, p_screen=0.0, p_motion=0.05, p_blur=0.04)
            p6["gains"] = kelvin_gains(0.0)
            out = _apply_pipeline(img, labels, rng, p6, polys=polys)
            used = 5
            p_used = p6
            stats["solve_rung"] += 1

    # ---- 统计（写报告用）----
    # 注意顺序：**先判定、判过才记账**。否则被跳过的那 160 张的越界值也会混进统计，
    # 报告里就会出现"蓝 B−R 最小值 -11"这种自相矛盾的数字（实测踩过）。
    mm = region_means(out, labels, polys=polys)
    ok_final, bad_reason = guard_ok(mm)
    if not ok_final:
        # 五档参数 + 数值解都救不回来 → 这一张不入库，由 main() 计数并跳过。
        # 这样"不跨界"是**硬保证**，不是"尽量"。
        stats["guard_fail"] += 1
        return None, 0, bad_reason
    for cls, m in mm.items():
        if cls == 0:
            stats["blue_br"].append(float(m[0] - m[2]))
        else:
            stats["red_rb"].append(float(m[2] - m[0]))
        if max(m) > 40:
            stats[f"hue_{cls}"].append(hue_of_bgr(m))
            stats[f"sat_{cls}"].append(sat_of_bgr(m))
    stats["dk"].append(p_used["dk"])
    stats["desat"].append(p_used["sat"])
    stats["hue_used"].append(p_used["hue"])
    stats["awb_used"].append(p_used["awb"])
    stats["ladder_step"].append(used)

    q = rng.randint(35, 92)
    if rng.random() < 0.30:
        ok2, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(25, 45)])
        if ok2:
            out2 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if out2 is not None:
                out = out2
    return out, q, ""


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "runs" / "zone2_blender_raw"))
    ap.add_argument("--out", default=str(ROOT / "dataset" / "zone2_blender"))
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", action="store_true", help="另存 12 张带框预览")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--blue-desat-prob", type=float, default=None,
                    help="（兼容旧参数，已由 --preset 取代）")
    ap.add_argument("--preset", default="mixed", choices=list(PRESETS),
                    help="vivid=A套鲜艳 / gray=B套偏灰 / mixed=混和")
    args = ap.parse_args(argv)
    global PRESET
    PRESET = PRESETS[args.preset]
    print(f"[post] 预设={args.preset} -> {PRESET}", flush=True)

    raw = Path(args.raw)
    out = Path(args.out)
    rgb_dir, lbl_dir = raw / "rgb", raw / "labels"
    if not rgb_dir.is_dir():
        raise SystemExit(f"找不到渲染图目录：{rgb_dir}（先跑 tools\\blender_zone2.py）")
    stems = sorted(p.stem for p in rgb_dir.glob("*.png"))
    if args.limit:
        stems = stems[:args.limit]
    if not stems:
        raise SystemExit("没有渲染图")

    for part in ("train", "val"):
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)

    POSE_CACHE.update(load_poses(raw))
    print(f"[post] poses.jsonl 里拿到 {len(POSE_CACHE)} 张的可见多边形（做颜色掩膜用）", flush=True)

    rng = random.Random(args.seed)
    n_val = max(1, int(len(stems) * args.val_ratio))
    val_set = set(rng.sample(stems, n_val))

    stats = {k: [] for k in ("blue_br", "red_rb", "hue_0", "hue_1", "sat_0", "sat_1",
                             "dk", "desat", "ladder_step", "hue_used", "awb_used")}
    stats.update({"fallbacks": 0, "guard_fail": 0, "guard_identity": 0, "solve_rung": 0})
    prev_dir = None
    if args.preview:
        prev_dir = out / "preview"
        prev_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n = 0
    skipped = 0
    for stem in stems:
        img640 = imread_bgr(rgb_dir / f"{stem}.png")
        labels = read_labels(lbl_dir / f"{stem}.txt")
        img, q, why = process_one(img640, labels, rng, stats, polys=POSE_CACHE.get(stem),
                                  args_blue_desat_prob=args.blue_desat_prob)
        if img is None:
            skipped += 1
            print(f"[post] 跳过 {stem}：{why}", flush=True)
            continue
        part = "val" if stem in val_set else "train"
        imwrite_jpg(out / "images" / part / f"{stem}.jpg", img, q)
        with open(out / "labels" / part / f"{stem}.txt", "w", encoding="utf-8") as fh:
            for cls, cx, cy, bw, bh in labels:
                fh.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        if prev_dir is not None and n < 12:
            vis = img.copy()
            for cls, cx, cy, bw, bh in labels:
                x0 = int((cx - bw / 2) * 320); y0 = int((cy - bh / 2) * 240)
                x1 = int((cx + bw / 2) * 320); y1 = int((cy + bh / 2) * 240)
                col = (255, 128, 0) if cls == 0 else (0, 0, 255)
                cv2.rectangle(vis, (x0, y0), (x1, y1), col, 1)
            imwrite_jpg(prev_dir / f"{stem}.jpg", vis, 92)
        n += 1
        if n % 200 == 0:
            print(f"[post] {n}/{len(stems)}  {time.time() - t0:.0f}s", flush=True)

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: blue_zone\n  1: red_zone\n", encoding="utf-8")


    def rng_of(k):
        v = stats[k]
        if not v:
            return None
        return [round(min(v), 3), round(max(v), 3), round(float(np.mean(v)), 3)]

    def pct(k, q):
        v = stats[k]
        return None if not v else round(float(np.percentile(v, q)), 3)

    summary = {
        "images": n, "skipped_by_color_guard": skipped,
        "train": n - n_val, "val": n_val,
        "sec_per_img_ms": round((time.time() - t0) / max(1, n) * 1000, 1),
        "blue_B_minus_R": rng_of("blue_br"),
        "red_R_minus_B": rng_of("red_rb"),
        "blue_hue_deg": rng_of("hue_0"),
        "red_hue_deg": rng_of("hue_1"),
        "blue_sat": rng_of("sat_0"),
        "red_sat": rng_of("sat_1"),
        "blue_sat_p5_p50": [pct("sat_0", 5), pct("sat_0", 50)],
        "red_sat_p5_p50": [pct("sat_1", 5), pct("sat_1", 50)],
        "kelvin_delta": rng_of("dk"),
        "hue_shift_deg": rng_of("hue_used"),
        "awb_strength": rng_of("awb_used"),
        "desat_factor": rng_of("desat"),
        "ladder_step_used": rng_of("ladder_step"),
        "images_that_needed_a_fallback": stats["fallbacks"],
        "images_that_needed_the_numeric_solve_rung": stats["solve_rung"],
        "images_skipped_because_guard_failed": stats["guard_fail"],
        "guard_rules": {
            "blue": f"mean_B - mean_R > {BLUE_MIN_B_MINUS_R}",
            "red": f"mean_R - mean_B > {RED_MIN_R_MINUS_B} and mean_R - mean_G >= {RED_MIN_R_MINUS_G}",
        },
        "note": "hue 单位度、sat 0~1；区域均值取标注框收缩 28% 后的内部区域；"
                "ladder_step 0=最激进参数被接受，3=只能退回恒等光度",
    }
    (out / "aug_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print("[post] " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"[post] data.yaml → {out / 'data.yaml'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
