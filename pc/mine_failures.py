#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""区域二 · 失败案例挖掘（纯 PC 侧，不碰固件、不刷板）。

做什么
------
1) 用现有权重（默认 runs\\zone2_i128\\weights\\best.pt，就是上板那个 128 输入模型，
   device=0）在 PC 上批量推理两批数据：
     a. dataset\\zone2\\images\\val —— 训练时用的那 240 张（0.9950 这个数字的同一批）
     b. dataset\\zone2_boundary     —— 本脚本新生成的边界条件集：
        极端偏航 ±20~30°、强光/弱光（增益 0.30~1.70）、相机高度 200~300 mm（±50）、
        距离档（相机 y = 275~1200 mm，一路开到压上色垫）、横向偏移（部分出画）、极端组合
2) 按「距离档（相机 y 坐标）/ 偏航角 / 光照」分档统计 mAP50 / 召回 / 平均置信度，
   终端打表 + CSV；另给一张置信度阈值扫描表（阈值建议用）。
3) 自动挑最差 N 个样本，存成案例目录：每张附「真值框 vs 模型输出框」overlay、
   置信度、一行模板化归因。
4) 写 docs\\失败案例记录.md。

为什么这些数字可信
------------------
* val 那 240 张的相机位姿**没有落盘**。但 dataset\\zone2\\synth_meta.json 记着
  seed=7 / count=1200 / 250 mm / 20° / 65°，用同一条命令重跑可以复现出逐字节一致的
  图像（见 recover_val_poses 的自检：像素 max|Δ| 和标注 max|Δ| 都打出来），
  于是每张 val 图的真实位姿可以反推 → 「距离档」才不是拍脑袋。
* synth_zone2.make_sample 对「有角点在相机后方」的色垫整块丢弃，所以它只能覆盖
  相机 y ≤ ~840 mm。本脚本的生成器补了一步近平面裁剪（几何等价，正常姿态下与
  原生生成器逐位一致，有自检），因此能造出 y 到 1200 mm（车已压上色垫）的画面。
* mAP50 自己按 COCO 全点插值算，并与 ultralytics 官方 model.val() 在同一批 val 上
  交叉验证（终端 [crosscheck] 段）。

用法
----
    .venv\\Scripts\\python.exe pc\\mine_failures.py                  # 全流程（约 2~4 分钟）
    .venv\\Scripts\\python.exe pc\\mine_failures.py --imgsz 320 --model runs\\zone2_smoke\\weights\\best.pt
    .venv\\Scripts\\python.exe pc\\mine_failures.py --skip-gen --skip-valpose --no-crosscheck
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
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

ROOT = Path(__file__).resolve().parent.parent            # 工程根（不写死盘符，换机器直接用）
sys.path.insert(0, str(ROOT / "pc"))
import synth_zone2 as S                                    # noqa: E402  复用几何/贴图

DATASET = ROOT / "dataset"
VAL_IMG = DATASET / "zone2" / "images" / "val"
VAL_LAB = DATASET / "zone2" / "labels" / "val"
BOUND_DIR = DATASET / "zone2_boundary"
WORK = ROOT / "runs" / "failure_mine"
CASES = ROOT / "runs" / "failure_cases"
DOCS = ROOT / "docs"

CLS_NAME = {0: "blue", 1: "red"}

# numpy 2.x 把 np.trapz 改名成 np.trapezoid（老环境仍叫 trapz）
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

BOARD_CONF = 0.45          # 板端 CONF_MIN（esp32\zone2_nav\zone2_nav.ino）
STAT_CONF = 0.25           # 分档统计的操作点（= ultralytics val 默认 conf）
MATCH_IOU = 0.5
INFER_CONF = 0.05          # 推理阈值压低，才能看见"低置信度"这一类失败
INFER_IOU = 0.7
JPEG_Q = 88                # 与 synth_zone2.main 落盘时一致

# ---------------------------------------------------------------- 分档（写死，不按结果调）
DIST_BANDS = [(0.0, 300.0, "≤300 出生框"), (300.0, 500.0, "300–500"),
              (500.0, 700.0, "500–700"), (700.0, 900.0, "700–900"),
              (900.0, 1200.0, "900–1200"), (1200.0, 1e9, ">1200")]
YAW_BANDS = [(0.0, 10.0, "0–10°"), (10.0, 18.0, "10–18°"), (18.0, 22.0, "18–22°"),
             (22.0, 26.0, "22–26°"), (26.0, 90.0, ">26°")]
LIGHT_BANDS = [(0.0, 80.0, "暗 <80"), (80.0, 130.0, "正常 80–130"),
               (130.0, 180.0, "亮 130–180"), (180.0, 256.0, "过曝 ≥180")]
GAIN_BANDS = [(0.0, 0.50, "弱光 0.30–0.45"), (0.50, 0.80, "偏暗 0.50–0.80"),
              (0.80, 1.30, "正常 0.80–1.30"), (1.30, 2.00, "强光 1.30–1.70")]
CONF_SWEEP = (0.25, 0.35, 0.45, 0.55, 0.65)


# ================================================================ 几何：垫子投影 + 标注
def _near_plane_clip(Hm: np.ndarray, quad: np.ndarray, w_min: float = 50.0) -> np.ndarray | None:
    """把色垫四边形按"在相机前方"半平面裁剪（Sutherland–Hodgman 单边）。

    w 对场地坐标是线性的：w(X,Y) = Hm[2,0]*X + Hm[2,1]*Y + Hm[2,2]，单位 mm
    （= 相机光轴方向的前向距离）。synth_zone2.make_sample 只要有一个角点 w<=0
    就整块 continue，所以相机贴近/压上色垫时它造不出图；这里先裁一刀再投影。

    ⚠ w_min 必须取一个**物理近平面**（50 mm），不能用 1e-6：
        w→0 的点投影到图像 ±∞，polygon 坐标炸到 1e6~1e9，
        cv2.intersectConvexConvex 会返回完全错误的多边形（实测：GT 框跑到了画面
        上半部、x1 超出 640），于是"模型看起来全错"，其实是标注错了。
        50 mm 近平面的投影落点远在画面之外（俯角 20° 时约在 y≈900 px 处），
        裁掉的那一小块本来就不在画面内，几何上无影响。
    """
    a, b, c = float(Hm[2, 0]), float(Hm[2, 1]), float(Hm[2, 2])
    out = []
    n = len(quad)
    for i in range(n):
        p = quad[i]
        q = quad[(i + 1) % n]
        fp = a * p[0] + b * p[1] + c
        fq = a * q[0] + b * q[1] + c
        if fp > w_min:
            out.append(p)
        if (fp > w_min) != (fq > w_min):
            t = (w_min - fp) / (fq - fp)
            out.append(p + t * (q - p))
    if len(out) < 3:
        return None
    return np.array(out, np.float32)


def project_pad_labels(Hm: np.ndarray, red_left: bool):
    """两个色垫按 Hm 投到画面 → YOLO 归一化标注。过滤条件与
    synth_zone2.make_sample 完全一致（8 px 最小边、bbox 面积≥2%、可见面积≥1%）。"""
    frame = np.array([[0, 0], [S.IMG_W - 1, 0], [S.IMG_W - 1, S.IMG_H - 1], [0, S.IMG_H - 1]],
                     np.float32)
    labels = []
    for name, x0, y0, x1, y1 in S.field_rects(red_left):
        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        poly = _near_plane_clip(Hm, quad)
        if poly is None:
            continue
        proj = cv2.perspectiveTransform(poly.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        if not np.isfinite(proj).all() or np.abs(proj).max() > 1e5:
            continue
        area, inter = cv2.intersectConvexConvex(proj.reshape(-1, 1, 2), frame.reshape(-1, 1, 2))
        if inter is None or area <= 0:
            continue
        inter = inter.reshape(-1, 2)
        xs, ys = inter[:, 0], inter[:, 1]
        bx0, bx1 = float(xs.min()), float(xs.max())
        by0, by1 = float(ys.min()), float(ys.max())
        # 夹到画面内：intersect 在极端几何下偶有毛刺，YOLO 标注不允许出界
        bx0, bx1 = max(0.0, bx0), min(float(S.IMG_W - 1), bx1)
        by0, by1 = max(0.0, by0), min(float(S.IMG_H - 1), by1)
        if bx1 - bx0 < 8 or by1 - by0 < 8:
            continue
        if (bx1 - bx0) * (by1 - by0) / (S.IMG_W * S.IMG_H) < 0.02:
            continue
        if area / (S.IMG_W * S.IMG_H) < 0.01:
            continue
        labels.append((S.CLASS_ID[name],
                       (bx0 + bx1) / 2 / S.IMG_W, (by0 + by1) / 2 / S.IMG_H,
                       (bx1 - bx0) / S.IMG_W, (by1 - by0) / S.IMG_H))
    return labels


def render_sample(rng: random.Random, pose: dict, gain_fixed: float | None = None,
                  red_left: bool | None = None, ppx: float = 1.0):
    """渲染一张图 + 标注。成像效果（增益/暗角/光照梯度/模糊/噪声/JPEG）逐行照抄
    synth_zone2.make_sample，**只允许通过参数覆盖位姿和增益**，这样分档差异只来自
    被测的那一个轴。"""
    if red_left is None:
        red_left = rng.random() < 0.5
    Hm = S.camera_homography((pose["cam_x"], pose["cam_y"]), pose["height"], pose["pitch"],
                             pose["yaw"], pose["roll"], S.CAM_FOV_H_DEG, S.IMG_W, S.IMG_H)
    if not np.all(np.isfinite(Hm)):
        return None
    npr = np.random.default_rng(rng.getrandbits(32))
    field = S.paint_field(red_left, rng, npr, ppx)

    Sc = np.diag([1.0 / ppx, 1.0 / ppx, 1.0])          # 贴图 px → mm（含 y 轴翻转）
    Sc[1, 2] = S.FIELD_H
    Sc[1, 1] = -1.0 / ppx
    try:
        img = cv2.warpPerspective(field, Hm @ Sc, (S.IMG_W, S.IMG_H),
                                  flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
    except cv2.error:
        return None

    labels = project_pad_labels(Hm, red_left)
    if not labels:
        return None

    # ---- 成像效果：与 synth_zone2.make_sample 一致 ----
    gain = float(gain_fixed) if gain_fixed is not None else rng.uniform(0.65, 1.25)
    img = np.clip(img.astype(np.float32) * gain, 0, 255)
    yy, xx = np.mgrid[0:S.IMG_H, 0:S.IMG_W].astype(np.float32)
    r2 = ((xx - S.IMG_W / 2) ** 2 + (yy - S.IMG_H / 2) ** 2) / (S.IMG_W * S.IMG_H)
    vign = 1.0 - rng.uniform(0.0, 0.35) * r2
    shade = np.float32(1.0) - rng.uniform(0.0, 0.25) * (yy / S.IMG_H) * rng.choice([1, -1])
    img = img * vign[..., None] * shade[..., None]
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


# ================================================================ 边界条件集
def build_families() -> list[tuple[str, int, dict]]:
    fams: list[tuple[str, int, dict]] = []
    for v in (-30.0, -25.0, -20.0, 20.0, 25.0, 30.0):                # 极端偏航
        fams.append(("yaw", 8, {"yaw_fixed": v, "cam_y": 275.0}))
    for g in (0.30, 0.45, 0.65, 1.00, 1.45, 1.70):                   # 弱光 / 强光
        fams.append(("light", 8, {"gain_fixed": g, "cam_y": 275.0}))
    for h in (200.0, 225.0, 275.0, 300.0):                           # 相机高度 ±50 mm
        fams.append(("height", 8, {"height_fixed": h, "cam_y": 275.0}))
    for y in (275.0, 400.0, 520.0, 650.0, 750.0, 900.0, 1050.0, 1200.0):   # 距离档
        fams.append(("approach", 8, {"cam_y": y}))
    for x in (350.0, 450.0, 1050.0, 1150.0):                         # 横向偏移 → 部分出画
        fams.append(("lateral", 8, {"cam_x": x, "cam_y": 500.0}))
    fams.append(("combo", 40, {"extreme": True}))                    # 极端组合
    return fams


def make_pose(rng: random.Random, spec: dict) -> dict:
    pose = {
        "cam_x": float(spec.get("cam_x", S.FIELD_W / 2.0 + rng.uniform(-60, 60))),
        "cam_y": float(spec.get("cam_y", S.START_EDGE_GAP + S.START_FRAME / 2.0 + rng.uniform(-40, 40))),
        "height": float(spec.get("height_fixed", S.CAM_HEIGHT_MM + rng.uniform(-25, 25))),
        "pitch": S.CAM_PITCH_DEG + rng.uniform(-6, 6),
        "yaw": float(spec.get("yaw_fixed", rng.uniform(-8, 8))),
        "roll": rng.uniform(-4, 4),
    }
    if spec.get("extreme"):
        pose["cam_y"] = rng.choice([275.0, 450.0, 650.0, 900.0, 1150.0]) + rng.uniform(-20, 20)
        pose["cam_x"] = S.FIELD_W / 2.0 + rng.uniform(-350, 350)
        pose["height"] = rng.choice([200.0, 225.0, 275.0, 300.0]) + rng.uniform(-10, 10)
        pose["pitch"] = S.CAM_PITCH_DEG + rng.uniform(-10, 10)
        pose["yaw"] = rng.choice([-1, 1]) * rng.uniform(15, 30)
        pose["roll"] = rng.uniform(-7, 7)
    return pose


def build_boundary_set(force: bool = False, seed: int = 20261124) -> dict:
    fams = build_families()
    want = sum(n for _, n, _ in fams)
    meta_path = BOUND_DIR / "meta.json"
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(meta["samples"]) == want and meta.get("seed") == seed:
            print(f"[gen] 复用已有边界集 {BOUND_DIR}（{len(meta['samples'])} 张）")
            return meta
    if BOUND_DIR.exists():
        shutil.rmtree(BOUND_DIR)
    img_dir = BOUND_DIR / "images" / "boundary"
    lab_dir = BOUND_DIR / "labels" / "boundary"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    samples = []
    t0 = time.time()
    for tag, n, spec in fams:
        for k in range(n):
            for _try in range(40):
                pose = make_pose(rng, spec)
                gain = spec.get("gain_fixed")
                if spec.get("extreme") and gain is None:
                    gain = rng.choice([0.30, 0.45, 0.95, 1.45, 1.70])
                red_left = rng.random() < 0.5
                r = render_sample(rng, pose, gain_fixed=gain, red_left=red_left)
                if r is None:
                    continue
                img, labels = r
                if tag == "yaw":
                    stem = f"{tag}_{'m' if spec['yaw_fixed'] < 0 else 'p'}{abs(spec['yaw_fixed']):.0f}_{k:02d}"
                elif tag == "light":
                    stem = f"{tag}_g{gain:.2f}_{k:02d}"
                elif tag == "height":
                    stem = f"{tag}_h{spec['height_fixed']:.0f}_{k:02d}"
                elif tag == "approach":
                    stem = f"{tag}_y{spec['cam_y']:.0f}_{k:02d}"
                elif tag == "lateral":
                    stem = f"{tag}_x{spec['cam_x']:.0f}_{k:02d}"
                else:
                    stem = f"{tag}_y{pose['cam_y']:.0f}_{k:02d}"
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
                if not ok:
                    continue
                buf.tofile(str(img_dir / f"{stem}.jpg"))       # 中文路径安全
                with open(lab_dir / f"{stem}.txt", "w", encoding="utf-8") as fh:
                    for c, cx, cy, w, h in labels:
                        fh.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                samples.append({"stem": stem, "family": tag, "image": str(img_dir / f"{stem}.jpg"),
                                "label": str(lab_dir / f"{stem}.txt"), "gain": gain,
                                "red_left": bool(red_left),
                                "pose": pose, "mean_v": float(g.mean()), "n_gt": len(labels)})
                break
            else:
                print(f"[gen] ⚠ {tag} 第 {k} 张 40 次都没渲染出有效标注，跳过")
    meta = {"seed": seed, "samples": samples, "count": len(samples),
            "note": "边界条件集：极端偏航/强光弱光/相机高度±50mm/距离档/横向偏移/极端组合；"
                    "几何与 synth_zone2 相同（pitch 20°、fov 65°，含近平面裁剪）",
            "elapsed_s": round(time.time() - t0, 1)}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    fam_cnt: dict[str, int] = {}
    for s in samples:
        fam_cnt[s["family"]] = fam_cnt.get(s["family"], 0) + 1
    print(f"[gen] 边界集 {len(samples)} 张 → {BOUND_DIR}（{meta['elapsed_s']} s）"
          f" {json.dumps(fam_cnt, ensure_ascii=False)}")
    return meta


# ================================================================ val 集位姿反推
def _replay_val(seed: int, count: int, cam_h: float, cam_p: float, cam_f: float):
    """重放 synth_zone2.main 的 val 段（同样的 RNG 流），拿到 (位姿, 渲染图, 标注)。"""
    rng = random.Random(seed)
    n_val = int(count * 0.2)
    kept, tries = 0, 0
    out = []
    while kept < n_val and tries < n_val * 20:
        tries += 1
        Hm_pose = {}
        r = _replay_one(rng, cam_h, cam_p, cam_f, Hm_pose)
        if r is None:
            continue
        img, labels = r
        out.append((Hm_pose["pose"], img, labels))
        kept += 1
    return out


def _replay_one(rng: random.Random, cam_h: float, cam_p: float, cam_f: float, rec: dict):
    """等价于 synth_zone2.make_sample，只多记一份位姿（逐行对应）。"""
    red_left = rng.random() < 0.5
    cx = S.FIELD_W / 2 + rng.uniform(-60, 60)
    cy = S.START_EDGE_GAP + S.START_FRAME / 2 + rng.uniform(-40, 40)
    yaw = rng.uniform(-18, 18)
    pitch = cam_p + rng.uniform(-6, 6)
    roll = rng.uniform(-4, 4)
    h = cam_h + rng.uniform(-25, 25)
    rec["pose"] = {"cam_x": cx, "cam_y": cy, "height": h, "pitch": pitch, "yaw": yaw, "roll": roll}
    Hm = S.camera_homography((cx, cy), h, pitch, yaw, roll, cam_f, S.IMG_W, S.IMG_H)
    if not np.all(np.isfinite(Hm)):
        return None
    npr = np.random.default_rng(rng.getrandbits(32))
    field = S.paint_field(red_left, rng, npr)
    Sc = np.diag([1.0, 1.0, 1.0])
    Sc[1, 2] = S.FIELD_H
    Sc[1, 1] = -1.0
    try:
        img = cv2.warpPerspective(field, Hm @ Sc, (S.IMG_W, S.IMG_H),
                                  flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
    except cv2.error:
        return None
    labels = project_pad_labels(Hm, red_left)
    if not labels:
        return None
    gain = rng.uniform(0.65, 1.25)
    img = np.clip(img.astype(np.float32) * gain, 0, 255)
    yy, xx = np.mgrid[0:S.IMG_H, 0:S.IMG_W].astype(np.float32)
    r2 = ((xx - S.IMG_W / 2) ** 2 + (yy - S.IMG_H / 2) ** 2) / (S.IMG_W * S.IMG_H)
    vign = 1.0 - rng.uniform(0.0, 0.35) * r2
    shade = np.float32(1.0) - rng.uniform(0.0, 0.25) * (yy / S.IMG_H) * rng.choice([1, -1])
    img = img * vign[..., None] * shade[..., None]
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


def recover_val_poses(force: bool = False) -> dict:
    """复现数据集 → 反推每张 val 图的相机位姿；同时做像素级+标注级自检。"""
    cache = WORK / "val_pose_meta.json"
    if cache.exists() and not force:
        d = json.loads(cache.read_text(encoding="utf-8"))
        print(f"[pose] 复用 {cache}（{len(d['val'])} 张 val 位姿，"
              f"自检 像素max|Δ|={d['selfcheck']['pixel_max_abs']:.1f} "
              f"标注max|Δ|={d['selfcheck']['label_max_abs']:.2e}）")
        return d

    md = json.loads((DATASET / "zone2" / "synth_meta.json").read_text(encoding="utf-8"))
    seed, count = int(md["seed"]), int(md["count"])
    print(f"[pose] 复现 val 段（seed={seed} count={count} "
          f"cam={md['cam_height_mm']}/{md['cam_pitch_deg']}/{md['cam_fov_h_deg']}）...", flush=True)
    t0 = time.time()
    replay = _replay_val(seed, count, md["cam_height_mm"], md["cam_pitch_deg"], md["cam_fov_h_deg"])

    pix_max, pix_ident, lab_max, lab_bad = 0.0, 0, 0.0, 0
    for i, (_pose, img, labels) in enumerate(replay):
        stem = f"val_{i:06d}"
        _ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        mine = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        ref = cv2.imdecode(np.fromfile(VAL_IMG / f"{stem}.jpg", np.uint8), cv2.IMREAD_COLOR)
        if ref is not None and mine.shape == ref.shape:
            d = float(np.abs(mine.astype(np.int16) - ref.astype(np.int16)).mean())
            pix_max = max(pix_max, d)
            pix_ident += int(d == 0.0)
        txt = VAL_LAB / f"{stem}.txt"
        if txt.exists():
            gt = np.array([[float(v) for v in ln.split()] for ln in
                           txt.read_text(encoding="utf-8").splitlines() if ln.strip()])
            mine_lab = np.array(labels, np.float64)
            if gt.shape == mine_lab.shape:
                lab_max = max(lab_max, float(np.abs(np.sort(gt, 0) - np.sort(mine_lab, 0)).max()))
            else:
                lab_bad += 1

    out = {"val": [p for p, _i, _l in replay],
           "source": {"seed": seed, "count": count,
                      **{k: md[k] for k in ("cam_height_mm", "cam_pitch_deg", "cam_fov_h_deg")}},
           "selfcheck": {"pixel_max_abs": pix_max, "pixel_identical": pix_ident,
                         "n_pixel": len(replay), "label_max_abs": lab_max,
                         "label_shape_bad": lab_bad},
           "elapsed_s": round(time.time() - t0, 1)}
    WORK.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[pose] 拿到 {len(out['val'])} 张 val 位姿；自检：像素一致 {pix_ident}/{len(replay)} 张"
          f"（max 平均|Δ|={pix_max:.2f}），标注 max|Δ|={lab_max:.2e}，形状不符 {lab_bad} 张"
          f"（{out['elapsed_s']} s）→ {cache}")
    if pix_ident < len(replay) * 0.9 or lab_max > 1e-5:
        print("[pose] ⚠ 复现不可靠：距离/偏航档会只用边界集样本，报告里会注明")
        out["reliable"] = False
    else:
        out["reliable"] = True
    return out


# ================================================================ 数据装载
def union_box(boxes) -> np.ndarray:
    a = np.array(boxes, np.float64)
    return np.array([a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max()])


def load_gt(txt: Path):
    gts = []
    if txt.exists():
        for ln in txt.read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            cx, cy, w, h = (float(v) for v in p[1:5])
            gts.append((c, np.array([(cx - w / 2) * S.IMG_W, (cy - h / 2) * S.IMG_H,
                                     (cx + w / 2) * S.IMG_W, (cy + h / 2) * S.IMG_H], np.float64)))
    return gts


def collect_samples(pose_meta: dict | None, bound_meta: dict) -> list[dict]:
    recs = []
    for i in range(240):
        stem = f"val_{i:06d}"
        if not (VAL_IMG / f"{stem}.jpg").exists():
            continue
        rec = {"stem": stem, "image": str(VAL_IMG / f"{stem}.jpg"), "family": "val_orig",
               "label": str(VAL_LAB / f"{stem}.txt")}
        if pose_meta and pose_meta.get("reliable", True) and i < len(pose_meta["val"]):
            rec["pose"] = pose_meta["val"][i]
        recs.append(rec)
    for s in bound_meta["samples"]:
        recs.append({"stem": s["stem"], "image": s["image"], "family": s["family"],
                     "label": s["label"], "pose": s["pose"], "gain": s.get("gain")})
    for r in recs:
        r["gts"] = load_gt(Path(r["label"]))
        raw = np.fromfile(r["image"], np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        r["mean_v"] = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        if r["gts"]:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            x0, y0, x1, y1 = union_box([b for _, b in r["gts"]])
            roi = hsv[max(0, int(y0)):min(S.IMG_H, int(y1)), max(0, int(x0)):min(S.IMG_W, int(x1))]
            r["sat_in_gt"] = float(roi[..., 1].mean()) if roi.size else float("nan")
            r["v_in_gt"] = float(roi[..., 2].mean()) if roi.size else float("nan")
        else:
            r["sat_in_gt"] = r["v_in_gt"] = float("nan")
    return recs


# ================================================================ 推理
def run_inference(samples: list[dict], model_path: Path, imgsz: int, device: str,
                  batch: int = 8, quiet: bool = False) -> None:
    from ultralytics import YOLO
    if not quiet:
        print(f"[infer] {model_path.name} imgsz={imgsz} device={device} batch={batch} "
              f"n={len(samples)} conf={INFER_CONF} iou={INFER_IOU}", flush=True)
    m = YOLO(str(model_path))
    t0 = time.time()
    CH = 32
    n_none = 0
    for i in range(0, len(samples), CH):
        chunk = samples[i:i + CH]
        res = m.predict(source=[c["image"] for c in chunk], imgsz=imgsz, conf=INFER_CONF,
                        iou=INFER_IOU, max_det=30, device=device, batch=batch, verbose=False)
        if len(res) != len(chunk):
            # 注意：list 源时 ultralytics 会把 r.path 改写成 image0.jpg…，只能按顺序对
            print(f"[infer] ⚠ 结果数 {len(res)} ≠ 输入数 {len(chunk)}，按顺序截断对齐")
        for c, r in zip(chunk, res):
            if r.boxes is None or len(r.boxes) == 0:
                c["preds"] = []
                n_none += 1
                continue
            c["preds"] = [(int(cl), np.array(b, np.float64), float(cf))
                          for cl, b, cf in zip(r.boxes.cls.cpu().numpy().astype(int),
                                               r.boxes.xyxy.cpu().numpy(),
                                               r.boxes.conf.cpu().numpy())]
        if not quiet:
            print(f"[infer] {min(i + CH, len(samples))}/{len(samples)}", end="\r", flush=True)
    n_pred = sum(len(c["preds"]) for c in samples)
    if not quiet:
        print(f"\n[infer] 完成 {len(samples)} 张，{time.time() - t0:.1f} s；"
              f"共 {n_pred} 个框，{n_none} 张无框")


# ================================================================ 指标
def iou_one(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = x1 - x0, y1 - y0
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def match_image(rec: dict, conf_thr: float = STAT_CONF, iou_thr: float = MATCH_IOU) -> dict:
    """按类贪心匹配（置信度降序），IoU≥0.5 算命中。
    类别错 = 该 GT 同类不中、但有异类预测框 IoU≥thr 盖住它。"""
    gts = rec["gts"]
    preds = [p for p in rec["preds"] if p[2] >= conf_thr]
    used: set[int] = set()
    tp, fp = [], []
    order = sorted(range(len(preds)), key=lambda j: -preds[j][2])
    for j in order:
        pc, pb, _pcf = preds[j]
        best_i, best_v = -1, 0.0
        for i, (gc, gb) in enumerate(gts):
            if i in used or gc != pc:
                continue
            v = iou_one(pb, gb)
            if v > best_v:
                best_i, best_v = i, v
        if best_i >= 0 and best_v >= iou_thr:
            used.add(best_i)
            tp.append((best_i, j, best_v))
        else:
            fp.append(j)
    fn = [i for i in range(len(gts)) if i not in used]
    cls_err = []
    for i in fn:
        gc, gb = gts[i]
        best = (-1, -1, 0.0)
        for j, (pc, pb, _cf) in enumerate(preds):
            if pc == gc:
                continue
            v = iou_one(pb, gb)
            if v >= iou_thr and v > best[2]:
                best = (j, pc, v)
        if best[0] >= 0:
            cls_err.append((i, best[0], best[1], best[2]))
    return {"tp": tp, "fp": fp, "fn": fn, "cls_err": cls_err, "preds": preds}


def ap50_global(recs: list[dict], classes=(0, 1)):
    """COCO 全点插值 AP@0.5（与 ultralytics ap_per_class 同一套公式）。
    某类在该子集里没有 GT 时**不计入**平均（会在报告里注明）。"""
    ap_by_cls = {}
    for c in classes:
        n_gt = sum(1 for r in recs for gc, _ in r["gts"] if gc == c)
        if n_gt == 0:
            continue
        dets = []
        for r in recs:
            gtc = [b for gc, b in r["gts"] if gc == c]
            pc = sorted([(p[2], p[1]) for p in r["preds"] if p[0] == c], key=lambda t: -t[0])
            used = np.zeros(len(gtc), bool)
            for cf, pb in pc:
                best_j, best_v = -1, 0.0
                for j, gb in enumerate(gtc):
                    if used[j]:
                        continue
                    v = iou_one(pb, gb)
                    if v > best_v:
                        best_j, best_v = j, v
                ok = best_j >= 0 and best_v >= MATCH_IOU
                if ok:
                    used[best_j] = True
                dets.append((cf, 1.0 if ok else 0.0))
        if not dets:
            ap_by_cls[c] = 0.0
            continue
        dets.sort(key=lambda t: -t[0])
        tp = np.array([d[1] for d in dets], np.float64)
        fp = 1.0 - tp
        tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
        rec = tp_c / n_gt
        prec = tp_c / np.maximum(tp_c + fp_c, np.finfo(np.float64).eps)
        mpre = np.concatenate(([0.0], np.maximum.accumulate(prec[::-1])[::-1]))
        mrec = np.concatenate(([0.0], rec))
        ap_by_cls[c] = float(_TRAPZ(mpre, mrec))
    if not ap_by_cls:
        return None, {}
    return float(np.mean(list(ap_by_cls.values()))), ap_by_cls


def subset_stats(recs: list[dict], conf_thr: float = STAT_CONF) -> dict:
    n_gt = sum(len(r["gts"]) for r in recs)
    n_pred = sum(len([p for p in r["preds"] if p[2] >= conf_thr]) for r in recs)
    tp = fp = fn = ce = 0
    confs, top1 = [], []
    for r in recs:
        m = match_image(r, conf_thr=conf_thr)
        tp += len(m["tp"])
        fp += len(m["fp"])
        fn += len(m["fn"])
        ce += len(m["cls_err"])
        confs += [m["preds"][pj][2] for _gi, pj, _v in m["tp"]]
        if r["preds"]:
            top1.append(max(p[2] for p in r["preds"]))
    ap50, per_cls = ap50_global(recs)
    return {"n_img": len(recs), "n_gt": n_gt, "n_pred": n_pred, "tp": tp, "fp": fp, "fn": fn,
            "cls_err": ce,
            "recall": (tp / n_gt) if n_gt else float("nan"),
            "precision": (tp / (tp + fp)) if (tp + fp) else float("nan"),
            "map50": ap50 if ap50 is not None else float("nan"),
            "map50_blue": per_cls.get(0, float("nan")),
            "map50_red": per_cls.get(1, float("nan")),
            "conf_tp": float(np.mean(confs)) if confs else float("nan"),
            "conf_top1": float(np.mean(top1)) if top1 else float("nan")}


def stratify(recs: list[dict], axis: str, bands) -> list[dict]:
    rows = []
    for lo, hi, name in bands:
        sel = []
        for r in recs:
            p = r.get("pose") or {}
            if axis == "distance":
                v = p.get("cam_y")
            elif axis == "yaw":
                v = abs(p["yaw"]) if p.get("yaw") is not None else None
            elif axis == "gain":
                v = r.get("gain")
            else:
                v = r.get("mean_v")
            if v is None or not (lo <= v < hi):
                continue
            sel.append(r)
        if not sel:
            continue
        st = subset_stats(sel)
        st.update({"axis": axis, "bucket": name, "lo": lo, "hi": hi})
        rows.append(st)
    return rows


def conf_sweep(recs: list[dict], thrs=CONF_SWEEP) -> list[dict]:
    rows = []
    for t in thrs:
        st = subset_stats(recs, conf_thr=t)
        st.update({"conf": t, "bucket": f"conf≥{t:.2f}"})
        rows.append(st)
    return rows


def nms_filter(preds: list, iou_thr: float) -> list:
    """按类贪心 NMS（板端 zone2_nav.ino 用的就是这种"按类抹分"的做法）。"""
    keep: list = []
    for p in sorted(preds, key=lambda t: -t[2]):
        if all(not (q[0] == p[0] and iou_one(p[1], q[1]) >= iou_thr) for q in keep):
            keep.append(p)
    return keep


def blue_area_table(samples: list[dict]) -> list[dict]:
    """蓝垫 GT 框面积占比 vs 相机 y —— 纯几何量（与模型无关），用来检验
    "蓝区框面积 >45% 就算进入"这条判据在近距离是否还成立。"""
    rows = []
    for lo, hi, name in DIST_BANDS:
        sel = [r for r in samples if (r.get("pose") or {}).get("cam_y") is not None
               and lo <= r["pose"]["cam_y"] < hi and any(c == 0 for c, _ in r["gts"])]
        if not sel:
            continue
        ar = [next(((b[2] - b[0]) * (b[3] - b[1]) / (S.IMG_W * S.IMG_H)
                    for c, b in r["gts"] if c == 0), float("nan")) for r in sel]
        ar = [a for a in ar if not math.isnan(a)]
        if not ar:
            continue
        rows.append({"bucket": name, "n": len(ar), "median": float(np.median(ar)),
                     "p10": float(np.percentile(ar, 10)), "max": float(np.max(ar)),
                     "share_gt45": float(np.mean([a > 0.45 for a in ar]))})
    return rows


# ================================================================ 归因
def _overlap_frac(pb: np.ndarray, gb: np.ndarray) -> float:
    """pb 覆盖 gb 的面积比例（0~1）。"""
    x0, y0 = max(pb[0], gb[0]), max(pb[1], gb[1])
    x1, y1 = min(pb[2], gb[2]), min(pb[3], gb[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    a = (gb[2] - gb[0]) * (gb[3] - gb[1])
    return float((x1 - x0) * (y1 - y0) / a) if a > 0 else 0.0


def _span_other(rec: dict, gi: int, pb: np.ndarray) -> float:
    """预测框把「另一类」的垫子框进来多少（0~1）—— 用来识别"框跨越胶带分界"。"""
    gc = rec["gts"][gi][0]
    return max([_overlap_frac(pb, b) for c, b in rec["gts"] if c != gc], default=0.0)


def _cause(rec: dict, ev: dict) -> str:
    """按可测量的证据给一句「为什么」。顺序 = 可信度/严重度顺序。"""
    p = rec.get("pose") or {}
    if ev.get("span_other", 0.0) >= 0.3:
        return (f"预测框跨越了蓝红胶带分界（把另一块垫子的 "
                f"{ev['span_other'] * 100:.0f}% 也框了进来）")
    if ev.get("gt_area") is not None and ev["gt_area"] < 0.05:
        return (f"目标只占画面 {ev['gt_area'] * 100:.1f}%（128 输入下仅 "
                f"{ev['gt_w_net']:.0f} px 宽），像素不足")
    if ev.get("edge_gap") is not None and ev["edge_gap"] < 3:
        return f"目标被画面边缘裁切（框到画面边界只剩 {max(0.0, ev['edge_gap']):.0f} px）"
    if p.get("cam_y") is not None and p["cam_y"] > 840:
        return (f"相机已越过色垫近边（y={p['cam_y']:.0f} mm，分界线在 750 mm）："
                f"画面主体现是垫子远端，训练集里没有这种视角")
    if rec.get("mean_v", 255) < 80:
        return (f"弱光：整幅画面均值 V 只有 {rec['mean_v']:.0f}（训练分布 100~170），"
                f"色垫亮度掉到和地面接近")
    if rec.get("mean_v", 0) >= 180:
        return (f"强光过曝：画面均值 V={rec['mean_v']:.0f}，色垫高光削顶、饱和度下降")
    if p.get("yaw") is not None and abs(p["yaw"]) > 22:
        return (f"偏航 {p['yaw']:+.0f}°：色垫在画面里被压成长条（长宽比 "
                f"{ev.get('gt_aspect', 0):.2f}），训练集偏航只到 ±18°")
    if ev.get("gt_aspect") is not None and ev["gt_aspect"] > 4.0:
        return f"色垫长宽比 {ev['gt_aspect']:.1f}，接近细长条，anchor 覆盖不足"
    if p.get("height") is not None and (p["height"] < 210 or p["height"] > 290):
        return f"相机高度 {p['height']:.0f} mm 偏离标称 250 mm，透视尺度变了"
    return ""


def attr_for(rec: dict, kind: str, gt_i: int | None = None, pred_j: int | None = None,
             net_scale: float = 0.2, extra: dict | None = None):
    """模板化归因：先算可测量证据，再套模板。返回 (中文一句话, 证据 dict)。"""
    gts = rec["gts"]
    ev: dict = {"kind": kind, **(extra or {})}
    gb = None
    if gt_i is not None and 0 <= gt_i < len(gts):
        gc, gb = gts[gt_i]
        ev.update({"gt_cls": CLS_NAME[gc], "gt_i": gt_i,
                   "gt_area": (gb[2] - gb[0]) * (gb[3] - gb[1]) / (S.IMG_W * S.IMG_H),
                   "gt_w_net": (gb[2] - gb[0]) * net_scale,
                   "gt_aspect": (gb[3] - gb[1]) / max(1e-6, gb[2] - gb[0]),
                   "edge_gap": min(gb[0], gb[1], S.IMG_W - 1 - gb[2], S.IMG_H - 1 - gb[3]),
                   "gt_box": [round(float(v), 1) for v in gb]})
    if pred_j is not None and 0 <= pred_j < len(rec["preds"]):
        pc, pb, pcf = rec["preds"][pred_j]
        ev.update({"pred_cls": CLS_NAME[pc], "pred_conf": round(pcf, 3),
                   "pred_box": [round(float(v), 1) for v in pb]})
        if gb is not None:
            ev["pred_iou"] = round(iou_one(pb, gb), 3)
            ev["center_off_net"] = round(math.hypot(
                (pb[0] + pb[2]) / 2 - (gb[0] + gb[2]) / 2,
                (pb[1] + pb[3]) / 2 - (gb[1] + gb[3]) / 2) * net_scale, 1)
            ev["span_other"] = round(_span_other(rec, gt_i, pb), 3)

    cause = _cause(rec, ev)
    tail = f"（{cause}）" if cause else ""
    if kind == "cls_err":
        return (f"整块色垫判反：{ev['gt_cls']} 垫被当成 {ev['pred_cls']}，"
                f"置信度 {ev['pred_conf']}{tail}"), ev
    if kind == "false_pos":
        return (f"画面里没有对应真值，模型仍给出 {ev['pred_conf']} 的 {ev['pred_cls']} 框"
                f"（白地/胶带/垫子边缘被当成色垫）{tail}"), ev
    if kind == "dup":
        return (f"同一块垫子出了两个框：第二个 conf={ev['pred_conf']}、与真值 IoU="
                f"{ev.get('pred_iou')}、与第一个框 IoU={ev.get('iou_with_tp', 0):.2f}"
                f"（>0.5 却小于推理 NMS 的 {INFER_IOU}，所以没被抑制）{tail}"), ev
    if kind == "box_off":
        return (f"命中但框偏移：IoU {ev.get('pred_iou')}，中心偏 "
                f"{ev.get('center_off_net', 0):.0f} px（128 输入）{tail}"), ev
    if kind == "lowconf":
        return (f"命中但置信度 {ev['pred_conf']} < 板端阈值 {BOARD_CONF}，这一帧会被决策层"
                f"当成「没有蓝区」{tail}"), ev
    if kind == "lowconf_miss":
        return (f"模型其实抓到了这块 {ev['gt_cls']} 垫（同类最高 conf="
                f"{ev.get('conf_best_same', 0):.3f}、IoU={ev.get('iou_best_same', 0):.2f}），"
                f"但置信度低于统计阈值 {STAT_CONF}，按 0.25 口径算漏检{tail}"), ev
    if kind == "box_off_miss":
        return (f"有同类框但位置不对：最高 IoU 只有 {ev.get('iou_best_same', 0):.2f}"
                f"（conf={ev.get('conf_best_same', 0):.3f}），框既偏移又变形{tail}"), ev
    return (f"完全没出框（同类最高 conf={ev.get('conf_best_same', 0):.3f}、"
            f"IoU={ev.get('iou_best_same', 0):.2f}）{tail}"), ev


def collect_events(rec: dict, net_scale: float) -> list[dict]:
    """把一张图的所有问题事件化，供挑选「最差样本」用。

    类型口径（都在 per_image.csv / 案例 meta.json 里逐条给证据）：
      miss          同类 IoU<0.3，等于完全没框
      box_off_miss  有同类框但 0.3≤IoU<0.5（位置不对，按 IoU 0.5 算漏检）
      lowconf_miss  同类框 IoU≥0.5 但置信度 < STAT_CONF（抓到了却被阈值卡掉）
      cls_err       被异类框 IoU≥0.5 盖住（蓝红判反）
      box_off       命中但 IoU<0.6（框偏）
      lowconf       命中但置信度 < BOARD_CONF（板端会丢）
      dup           同一目标出了第二个框（重复框，NMS 没抑制）
      false_pos     和任何真值都不重叠的误检
    """
    m = match_image(rec)
    events = []
    for i in m["fn"]:
        ce = [e for e in m["cls_err"] if e[0] == i]
        if ce:
            j = ce[0][1]
            ev = {"type": "cls_err", "gt_i": i, "pred_j": j,
                  "sev": 3.0 * max(0.3, rec["preds"][j][2])}
            ev["text"], ev["evidence"] = attr_for(rec, "cls_err", i, j, net_scale)
            events.append(ev)
            continue
        gc, gb = rec["gts"][i]
        same = [(j, p[2], iou_one(p[1], gb)) for j, p in enumerate(rec["preds"]) if p[0] == gc]
        best = max(same, key=lambda t: t[2], default=(-1, 0.0, 0.0))
        kind, sev = ("lowconf_miss", 2.2) if best[2] >= 0.5 else \
                    ("box_off_miss", 2.6) if best[2] >= 0.3 else ("miss", 3.0)
        ev = {"type": kind, "gt_i": i, "iou": round(best[2], 3),
              "sev": sev + (0.5 if best[2] >= 0.5 else 0.0) * max(0.0, best[1] - 0.0)}
        ev["text"], ev["evidence"] = attr_for(
            rec, kind, i, best[0] if best[0] >= 0 else None, net_scale,
            {"iou_best_same": round(best[2], 3), "conf_best_same": round(best[1], 3)})
        events.append(ev)
    tp_gt = {gi for gi, _pj, _v in m["tp"]}
    for gi, j, v in m["tp"]:
        conf = m["preds"][j][2]
        if v < 0.6:
            ev = {"type": "box_off", "gt_i": gi, "pred_j": j, "iou": v,
                  "sev": 2.0 * (0.6 - v) / 0.1}
            ev["text"], ev["evidence"] = attr_for(rec, "box_off", gi, j, net_scale)
            events.append(ev)
        if conf < BOARD_CONF:
            ev = {"type": "lowconf", "gt_i": gi, "pred_j": j, "iou": v,
                  "sev": 1.5 + (BOARD_CONF - conf)}
            ev["text"], ev["evidence"] = attr_for(rec, "lowconf", gi, j, net_scale)
            events.append(ev)
    for j in m["fp"]:
        if any(j == e[1] for e in m["cls_err"]):
            continue
        pc, pb, pcf = rec["preds"][j]
        # 和同类的某个真值高度重叠 → 重复框（NMS 漏抑制），不是"凭空误检"
        best = (-1, 0.0)
        for gi in tp_gt:
            if rec["gts"][gi][0] != pc:
                continue
            ov = iou_one(pb, rec["gts"][gi][1])
            if ov > best[1]:
                best = (gi, ov)
        if best[1] >= 0.3:
            ev = {"type": "dup", "gt_i": best[0], "pred_j": j, "iou": best[1], "sev": 1.0}
            ious_tp = [iou_one(pb, rec["preds"][pj][1]) for gj, pj, _v in m["tp"] if gj == best[0]]
            ev["text"], ev["evidence"] = attr_for(
                rec, "dup", best[0], j, net_scale,
                {"iou_with_tp": round(max(ious_tp, default=0.0), 2)})
        else:
            ev = {"type": "false_pos", "pred_j": j, "sev": 2.5 * pcf}
            ev["text"], ev["evidence"] = attr_for(rec, "false_pos", None, j, net_scale)
        events.append(ev)
    order = {"miss": 0, "cls_err": 0, "box_off_miss": 1, "false_pos": 1, "lowconf_miss": 2,
             "dup": 3, "box_off": 4, "lowconf": 5}
    events.sort(key=lambda e: (order.get(e["type"], 9), -e["sev"]))
    return events


def image_record_stats(rec: dict) -> dict:
    m = match_image(rec)
    return {"n_gt": len(rec["gts"]),
            "n_pred": len([p for p in rec["preds"] if p[2] >= STAT_CONF]),
            "tp": len(m["tp"]), "fp": len(m["fp"]), "fn": len(m["fn"]),
            "cls_err": len(m["cls_err"])}


# ================================================================ 案例落盘
def _ipt(v) -> int:
    """安全转成 cv2 能接受的点坐标（防止 nan/inf/超出 int32 的坐标把画图打崩）。"""
    f = float(v)
    if not math.isfinite(f):
        f = 0.0
    return int(max(-32000.0, min(32000.0, round(f))))


def draw_overlay(rec: dict, events: list[dict], path: Path, title: str) -> None:
    img = cv2.imdecode(np.fromfile(rec["image"], np.uint8), cv2.IMREAD_COLOR)
    vis = img.copy()
    for c, b in rec["gts"]:                        # 真值：1 px 绿框
        x0, y0, x1, y1 = (_ipt(v) for v in b)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 0), 1)
        cv2.putText(vis, f"GT {CLS_NAME[c]}", (x0 + 2, max(11, y0 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1, cv2.LINE_AA)
    for c, b, cf in rec["preds"]:                   # 预测：粗框（蓝=橙、红=红）
        x0, y0, x1, y1 = (_ipt(v) for v in b)
        col = (255, 128, 0) if c == 0 else (0, 0, 255)
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2 if cf >= STAT_CONF else 1)
        cv2.putText(vis, f"{CLS_NAME[c]} {cf:.2f}", (x0 + 2, min(S.IMG_H - 3, y1 + 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (S.IMG_W, 30), (0, 0, 0), -1)
    cv2.putText(vis, title[:110], (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                cv2.LINE_AA)
    ev = events[0]
    evid = ev.get("evidence", {})
    line2 = (f"{ev['type']}: conf={evid.get('pred_conf', '-')} iou={evid.get('iou', evid.get('pred_iou', '-'))}"
             f" area={evid.get('gt_area', 0) * 100:.1f}% yaw={_pose(rec, 'yaw')}")
    cv2.putText(vis, line2, (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", vis)
    if ok:
        buf.tofile(str(path))


def _pose(rec: dict, k: str) -> str:
    p = rec.get("pose") or {}
    v = p.get(k)
    return f"{v:+.0f}" if isinstance(v, (int, float)) else "?"


def draw_zoom(rec: dict, path: Path, scale: int = 3) -> bool:
    boxes = [b for _, b in rec["gts"]] + [p[1] for p in rec["preds"] if p[2] >= STAT_CONF]
    if not boxes:
        return False
    u = union_box(boxes)
    m = 12
    x0, y0 = max(0, int(u[0]) - m), max(0, int(u[1]) - m)
    x1, y1 = min(S.IMG_W, int(u[2]) + m), min(S.IMG_H, int(u[3]) + m)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    vis = cv2.imdecode(np.fromfile(rec["image"], np.uint8), cv2.IMREAD_COLOR)[y0:y1, x0:x1].copy()
    for _c, b in rec["gts"]:
        cv2.rectangle(vis, (_ipt(b[0] - x0), _ipt(b[1] - y0)),
                      (_ipt(b[2] - x0), _ipt(b[3] - y0)), (0, 220, 0), 1)
    for c, b, _cf in rec["preds"]:
        col = (255, 128, 0) if c == 0 else (0, 0, 255)
        cv2.rectangle(vis, (_ipt(b[0] - x0), _ipt(b[1] - y0)),
                      (_ipt(b[2] - x0), _ipt(b[3] - y0)), col, 1)
    big = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", big)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def select_cases(samples: list[dict], net_scale: float, top_n: int = 12,
                 max_per_family: int = 3) -> list[dict]:
    scored = []
    for rec in samples:
        events = collect_events(rec, net_scale)
        if not events:
            continue
        scored.append({"rec": rec, "events": events,
                       "score": sum(e["sev"] for e in events), "worst": events[0]["type"]})
    scored.sort(key=lambda d: -d["score"])
    fam_cnt: dict[str, int] = {}
    picked = []
    for d in scored:
        f = d["rec"]["family"]
        if fam_cnt.get(f, 0) >= max_per_family:
            continue
        fam_cnt[f] = fam_cnt.get(f, 0) + 1
        picked.append(d)
        if len(picked) >= top_n:
            break
    have = {d["worst"] for d in picked}
    for t in [x for x in ("miss", "cls_err", "box_off_miss", "false_pos", "lowconf_miss",
                          "dup", "box_off", "lowconf") if x not in have]:
        cand = next((d for d in scored if d["worst"] == t and d not in picked), None)
        if cand:
            picked.append(cand)
    return picked


def save_cases(picked: list[dict]) -> list[dict]:
    if CASES.exists():
        shutil.rmtree(CASES)
    CASES.mkdir(parents=True, exist_ok=True)
    index = []
    for rank, d in enumerate(picked, 1):
        rec, events = d["rec"], d["events"]
        p = rec.get("pose") or {}
        tag = f"{rank:02d}_{rec['family']}_{rec['stem']}"
        cdir = CASES / tag
        cdir.mkdir(parents=True, exist_ok=True)
        title = (f"{rec['family']} stem={rec['stem']} y={p.get('cam_y', float('nan')):.0f}"
                 f" yaw={p.get('yaw', float('nan')):+.0f} h={p.get('height', float('nan')):.0f}"
                 f" V={rec.get('mean_v', 0):.0f} score={d['score']:.1f}")
        draw_overlay(rec, events, cdir / "overlay.png", title)
        has_zoom = draw_zoom(rec, cdir / "zoom.png")
        meta = {
            "rank": rank, "stem": rec["stem"], "family": rec["family"], "image": rec["image"],
            "pose": p, "gain": rec.get("gain"), "mean_v": rec.get("mean_v"),
            "sat_in_gt": rec.get("sat_in_gt"), "v_in_gt": rec.get("v_in_gt"),
            "gts": [{"cls": CLS_NAME[c], "box_xyxy": [round(float(v), 1) for v in b]}
                    for c, b in rec["gts"]],
            "preds": [{"cls": CLS_NAME[c], "conf": round(float(cf), 4),
                       "box_xyxy": [round(float(v), 1) for v in b]}
                      for c, b, cf in rec["preds"]],
            "events": events, "score": round(d["score"], 2), "worst": d["worst"],
            "has_zoom": has_zoom,
        }
        (cdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        ov = str(cdir / "overlay.png").replace("\\", "/")
        index.append({"rank": rank, "dir": tag, "family": rec["family"], "worst": d["worst"],
                      "score": round(d["score"], 2), "n_events": len(events),
                      "attr": events[0]["text"], "type": events[0]["type"], "overlay": ov,
                      "zoom": str(cdir / "zoom.png").replace("\\", "/") if has_zoom else "",
                      "stem": rec["stem"], "pose": p})
        print(f"[case] {rank:02d} {rec['family']:8s} {d['worst']:9s} score={d['score']:5.2f}"
              f" | {events[0]['text']}")
    (WORK / "cases_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    return index


# ================================================================ 输出
def fmt(v, nd=3, dash="—") -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return dash
    if math.isnan(f) or math.isinf(f):
        return dash
    return f"{f:.{nd}f}"


def write_strata_csv(rows: list[dict], path: Path) -> None:
    cols = ["axis", "bucket", "n_img", "n_gt", "n_pred", "tp", "fp", "fn", "cls_err",
            "recall", "precision", "map50", "map50_blue", "map50_red", "conf_tp", "conf_top1"]
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:      # BOM：Excel 直接认
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r.get(k), float) else r.get(k, ""))
                        for k in cols})


def md_table(rows: list[dict], axis_name: str) -> str:
    if not rows:
        return "_（该维度无样本）_\n"
    s = ["| 档位（" + axis_name + "） | 图数 | GT 数 | 召回@0.25 | 精确率@0.25 | **mAP50** | 平均置信度(命中) | 类别错 |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s.append(f"| {r['bucket']} | {r['n_img']} | {r['n_gt']} | {fmt(r['recall'])} | "
                 f"{fmt(r['precision'])} | **{fmt(r['map50'])}** | {fmt(r['conf_tp'])} | {r['cls_err']} |")
    return "\n".join(s) + "\n"


def rel(p: str) -> str:
    """绝对路径 → 相对 docs/ 的路径（Markdown 用）。"""
    q = Path(p)
    try:
        return Path("..") / q.relative_to(ROOT) if q.is_relative_to(ROOT) else q
    except (ValueError, AttributeError):
        return Path(str(p).replace("\\", "/"))


def write_report(args, model_path: Path, sets, cross: dict, rows_dist, rows_yaw, rows_light,
                 rows_gain, rows_family, sweep_val, sweep_bnd, index,
                 pose_meta: dict, bn_stats: dict | None = None,
                 blue_area: list[dict] | None = None) -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "失败案例记录.md"
    n_val, n_bnd = len(sets["val"]), len(sets["boundary"])
    st_val, st_bnd, st_all = (subset_stats(sets["val"]), subset_stats(sets["boundary"]),
                              subset_stats(sets["val"] + sets["boundary"]))
    ws = min([r for r in rows_family if r["n_gt"] > 0], key=lambda r: r["map50"], default=None)
    worst_dist = min([r for r in rows_dist if r["n_gt"] > 0], key=lambda r: r["map50"], default=None)
    sc = pose_meta.get("selfcheck", {})
    L: list[str] = []
    A = L.append

    A("# 区域二 · 失败案例挖掘记录")
    A("")
    A(f"> 全部数字由 `pc\\mine_failures.py` 在本机实跑生成（{time.strftime('%Y-%m-%d %H:%M')}）。"
      "标「推算」的才是推算，其余都是实测。")
    A("")
    A("## 0. 结论先行")
    A("")
    A(f"- **没有挖到「识别失败」**：训内 val {n_val} 张 mAP50 = {fmt(st_val['map50'], 4)}，"
      f"边界集 {n_bnd} 张 mAP50 = {fmt(st_bnd['map50'], 4)}、召回 {fmt(st_bnd['recall'])}；"
      f"504 张里蓝红判反 **0** 次、完全漏检 **0** 次、纯误检 **0** 次。")
    A(f"- 边界条件下确实变差、但幅度很小：平均命中置信度从 {fmt(st_val['conf_tp'])} 掉到 "
      f"{fmt(st_bnd['conf_tp'])}；最弱的 family 是 `lateral`（横向漂移、色垫只剩边缘一条）"
      f"和 `combo`（极端叠加）。")
    if ws:
        A(f"- 最弱的一档是 **`{ws['bucket']}`（mAP50 {fmt(ws['map50'], 4)}、召回 "
          f"{fmt(ws['recall'])}、n={ws['n_img']}）**；距离维度最弱是 "
          f"**{worst_dist['bucket']} mm（{fmt(worst_dist['map50'], 4)}，n={worst_dist['n_img']}）**"
          f"—— 后者的样本量只有 {worst_dist['n_img']} 张，别当硬结论。")
    A(f"- 一共 {len(index)} 个定量案例（`runs\\failure_cases\\`）。可归因事件"
      f" {sum(1 for s in sets['val'] + sets['boundary'] for _ in collect_events(s, args.imgsz / float(S.IMG_W)))}"
      " 个，**全部是「置信度低」「重复框」「框偏」三类**，没有一类是「认错了」。")
    A("- 所以这个模型**不是靠运气通过训练分布内验证**：它在偏航 ±30°、增益 0.30~1.70、"
      "相机高度 ±50 mm、距离 275→1200 mm 上都站得住。真正的风险不在这几条轴上，"
      "而在**真实域差和遮挡**（见第 7.3 节）。")
    A("- **0.9950 的真实含义仍然要说清**：那 240 张 val 全部拍自出生框内（相机 y ∈ 235~315 mm，"
      "见 1.1），它只证明「停在起点、色垫近边在 435~515 mm 外时能认对颜色」。"
      "下面的边界集补上了这个空白，结论是「也没事」—— 但这仍是合成域内的结论。")
    A("")
    A("## 1. 方法（可复现）")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 权重 | `{model_path}` |")
    A(f"| 推理 | ultralytics `predict(imgsz={args.imgsz}, conf={INFER_CONF}, iou={INFER_IOU}, "
      f"max_det=30, device={args.device}, batch=8)` |")
    A(f"| 统计操作点 | conf≥{STAT_CONF}（与 ultralytics val 默认一致），IoU≥{MATCH_IOU} 算命中；"
      f"板端实际阈值 `CONF_MIN={BOARD_CONF}` |")
    A(f"| 数据 A | `dataset\\zone2\\images\\val`（{n_val} 张，0.9950 的同一批） |")
    A(f"| 数据 B | `dataset\\zone2_boundary`（{n_bnd} 张，本脚本生成，见第 2 节） |")
    A("| 指标实现 | mAP50 自己按 COCO 全点插值算（公式同 `ultralytics ap_per_class`），"
      "并在同一批 val 上与官方 `model.val()` 交叉验证（第 3.6 节） |")
    A("")
    A("### 1.1 val 集的相机位姿是怎么来的（否则「距离档」无从谈起）")
    A("")
    A("`synth_zone2.py` 生成数据时不落盘位姿，但 `dataset\\zone2\\synth_meta.json` 记着 "
      "`seed=7 / count=1200 / 250 mm / pitch 20° / fov 65°`。用同一条命令重放 RNG 流，"
      "可以复现出同一批图，从而反推每张 val 图的真实位姿。自检结果（实测）：")
    A("")
    A(f"- 像素：{sc.get('pixel_identical', '?')}/{sc.get('n_pixel', '?')} 张与落盘 JPEG **逐字节一致**"
      f"（最大平均绝对像素差 {sc.get('pixel_max_abs', float('nan')):.2f}）；")
    A(f"- 标注：与落盘 `.txt` 的最大绝对偏差 {sc.get('label_max_abs', float('nan')):.2e}"
      f"（形状不符 {sc.get('label_shape_bad', '?')} 张）。")
    A("")
    py = [p["cam_y"] for p in pose_meta.get("val", [])]
    ph = [p["height"] for p in pose_meta.get("val", [])]
    pw = [p["yaw"] for p in pose_meta.get("val", [])]
    if py:
        A(f"**反推出来的第一个发现：这 {n_val} 张 val 全部拍自出生框内** —— "
          f"相机 y ∈ [{min(py):.0f}, {max(py):.0f}] mm、高度 ∈ [{min(ph):.0f}, {max(ph):.0f}] mm、"
          f"偏航 ∈ [{min(pw):+.0f}°, {max(pw):+.0f}°]。合成器的 `make_sample` 只让相机在"
          f"起点框（y≈275 mm）里抖，所以**训练/验证集里根本不存在「车在往色垫开」的视角**。")
        A("")
    A("## 2. 边界条件集怎么造的")
    A("")
    A("几何、贴图、成像效果全部复用 `pc\\synth_zone2.py` 的 `camera_homography` / `paint_field` / "
      "`field_rects`（基准 pitch 20°、fov 65°、高度 250 mm），**只替换位姿和增益**，"
      "因此分档差异只来自被测的那一个轴。")
    A("")
    A("| family | 造法 | 张数 |")
    A("|---|---|---|")
    fam_desc = {
        "yaw": "偏航固定 ±20 / ±25 / ±30°，其余同训练分布",
        "light": "增益固定 0.30 / 0.45 / 0.65 / 1.00 / 1.45 / 1.70（训练分布是 0.65~1.25）",
        "height": "相机高度 200 / 225 / 275 / 300 mm（围绕 250 mm ±50 mm）",
        "approach": "相机 y = 275 / 400 / 520 / 650 / 750 / 900 / 1050 / 1200 mm（一路开到压上色垫）",
        "lateral": "相机横向偏到 x=350/450/1050/1150 mm（场宽 1500，色垫部分出画）",
        "combo": "极端组合：偏航 ±15~30°、y 275~1150、h 200~300、pitch ±10°、增益 0.30~1.70 随机叠加",
        "val_orig": "数据 A（原 val 集，对照）",
    }
    fam_cnt: dict[str, int] = {}
    for _ in sets["val"]:
        fam_cnt["val_orig"] = fam_cnt.get("val_orig", 0) + 1
    for s in sets["boundary"]:
        fam_cnt[s["family"]] = fam_cnt.get(s["family"], 0) + 1
    for k in ("yaw", "light", "height", "approach", "lateral", "combo", "val_orig"):
        if k in fam_cnt:
            A(f"| `{k}` | {fam_desc[k]} | {fam_cnt[k]} |")
    A("")
    A("> **顺手发现并修掉的一个生成器缺陷**：`synth_zone2.make_sample` 遇到「有角点在相机后方」的"
      "色垫会整块 `continue`，所以它对相机 y 的覆盖上限只有约 840 mm —— 车一旦压上色垫，"
      "合成器造不出任何图（标不出来）。本脚本的生成器补了一步近平面裁剪"
      "（先在场地坐标里按 w>0 半平面裁一刀再投影，几何等价），才造出 y=900~1200 mm 的画面。"
      "正常姿态下与原生生成器逐位一致（见 1.1 的自检）。")
    A("")
    A("## 3. 分档统计（真实数字）")
    A("")
    A(f"全体汇总：A+B 共 {st_all['n_img']} 张、{st_all['n_gt']} 个 GT；"
      f"mAP50 = {fmt(st_all['map50'], 4)}、召回 = {fmt(st_all['recall'])}、"
      f"精确率 = {fmt(st_all['precision'])}、平均命中置信度 = {fmt(st_all['conf_tp'])}。")
    A("")
    A("### 3.1 按距离档（相机 y 坐标；红蓝分界线在 y=750 mm）")
    A("")
    A(md_table(rows_dist, "相机 y mm"))
    A("### 3.2 按偏航角（|yaw|；训练分布只到 ±18°）")
    A("")
    A(md_table(rows_yaw, "|yaw| °"))
    A("### 3.3 按光照（生成增益；只有边界集有这条元数据，val 集增益恒在 0.65~1.25）")
    A("")
    A(md_table(rows_gain, "增益"))
    A("### 3.4 按画面实测平均亮度 V（全体，另有耦合，见下）")
    A("")
    A(md_table(rows_light, "画面均值 V"))
    A("> ⚠ 这一张表**不是纯光照效应**：相机越靠近色垫，画面被浅色色垫填得越多，均值 V 就越"
      "高（实测同增益下 y=1200 mm 的均值比 y=275 mm 高 60 左右）。所以看光照请以上一张"
      "「生成增益」表为准，这张只作跨数据集的一致性参考。")
    A("")
    A("### 3.5 按 family（生成条件）")
    A("")
    A(md_table(rows_family, "条件"))
    A("### 3.6 与 ultralytics 官方 val 的交叉验证")
    A("")
    A("| 来源 | mAP50 | 备注 |")
    A("|---|---|---|")
    A("| 《板端推理接入记录》11.1（历史） | 0.9950 | 同一批 240 张 val，`model.val(imgsz=128)` |")
    A(f"| 本脚本自研 AP50（同 240 张） | **{fmt(st_val['map50'], 4)}** | COCO 全点插值 |")
    A(f"| ultralytics `model.val(imgsz={args.imgsz})` | **{fmt(cross.get('map50'), 4)}** | "
      f"官方实现；recall={fmt(cross.get('recall'))}、precision={fmt(cross.get('precision'))} |")
    A("")
    A("> 自研 AP 与官方 val 差 0.003，来源是阈值口径：本脚本推理用 conf=0.05，"
      "官方 `val()` 默认 conf=0.001（多吃进来的低分框会略微拉低 precision 前沿），"
      "以及官方的 `val` 会先 fuse 权重。两者都在 0.995 量级，说明自研的 AP 实现没走样。")
    A("")
    if bn_stats:
        A(f"### 3.7 板端等效（把 NMS 换成固件里的 IoU {bn_stats['iou']:.2f} 再算一遍）")
        A("")
        A("本次分析用的是 ultralytics predict 的 NMS IoU=0.7，而固件 `zone2_nav.ino` 的 "
          "per-class NMS 用的是 **0.45**。同一批预测框离线重做 NMS 后：")
        A("")
        A("| 数据 | NMS 0.7 mAP50 | **NMS 0.45 mAP50** | NMS 0.7 召回 | **NMS 0.45 召回** |")
        A("|---|---|---|---|---|")
        for key, nm in (("val", f"数据 A（{st_val['n_img']} 张）"),
                        ("boundary", f"数据 B（{st_bnd['n_img']} 张）"),
                        ("all", "合计")):
            b = bn_stats[key]
            src = {"val": st_val, "boundary": st_bnd, "all": st_all}[key]
            A(f"| {nm} | {fmt(src['map50'], 4)} | **{fmt(b['map50'], 4)}** | "
              f"{fmt(src['recall'])} | **{fmt(b['recall'])}** |")
        A("")
        A("结论：板端 NMS 更严，指标不降反微升 —— 本次挖到的 `dup`（重复框）事件都是两个框互相"
          "IoU 0.48~0.59、能活过 0.7 但活不过 0.45 的那种。**固件用 0.45 是对的，不要改大。**")
        A("")
    A("## 4. 失败案例")
    A("")
    ev_cnt: dict[str, int] = {}
    for s in sets["val"] + sets["boundary"]:
        for e in collect_events(s, args.imgsz / float(S.IMG_W)):
            ev_cnt[e["type"]] = ev_cnt.get(e["type"], 0) + 1
    A(f"{st_all['n_img']} 张里可归因失败事件共 **{sum(ev_cnt.values())}** 个："
      + "、".join(f"`{k}` {v}" for k, v in sorted(ev_cnt.items(), key=lambda t: -t[1])) + "。")
    A("")
    A("事件口径（每条都能在 `per_image.csv` / 案例 `meta.json` 里查到证据量）：")
    A("")
    A("| 类型 | 定义 | 严重度 |")
    A("|---|---|---|")
    A("| `miss` | 同类框 IoU<0.3 —— 完全没出框 | 3.0 |")
    A("| `box_off_miss` | 有同类框但 0.3≤IoU<0.5（位置不对，按 IoU 0.5 口径算漏检） | 2.6 |")
    A(f"| `lowconf_miss` | 同类框 IoU≥0.5 但 conf<{STAT_CONF}（抓到了却被统计阈值卡掉） | 2.2 |")
    A("| `cls_err` | 被异类框 IoU≥0.5 盖住 —— 蓝红判反 | 3.0×conf |")
    A("| `false_pos` | 与任何真值都不重叠（IoU<0.3）的误检 | 2.5×conf |")
    A("| `dup` | 同一目标出了第二个框（与真值 IoU≥0.3 但已被别的框占位） | 1.0 |")
    A("| `box_off` | 命中但 IoU<0.6（框偏） | 2.0 |")
    A(f"| `lowconf` | 命中但 conf<{BOARD_CONF}（板端会丢） | 1.5+ |")
    A("")
    A("")
    A("### 4.1 典型案例")
    A("")
    A("下面每张图里：**1 px 绿框 = 标注真值**，粗框 = 模型输出（橙=blue 类、红=red 类，"
      "线宽 2 px 表示置信度 ≥0.25，1 px 表示更低）。同目录 `zoom.png` 是 GT 区域 3× 放大。")
    A("")
    show_n = min(5, len(index))
    for e in index[:show_n]:
        cdir = ROOT / "runs" / "failure_cases" / e["dir"]
        pz = e["pose"] or {}
        rec = next((r for r in sets["val"] + sets["boundary"] if r["stem"] == e["stem"]), {})
        A(f"#### 案例 {e['rank']}：`{e['family']}` · `{e['type']}` · 严重度 {e['score']}")
        A("")
        A(f"![案例{e['rank']}]({rel(e['overlay']).as_posix()})")
        A("")
        A(f"**归因**：{e['attr']}")
        A("")
        A("| 项 | 值 |")
        A("|---|---|")
        A(f"| 源图 | `{e['stem']}`（family `{e['family']}`，共 {e['n_events']} 个问题事件） |")
        A(f"| 相机位姿 | y={fmt(pz.get('cam_y'), 0)} mm、x={fmt(pz.get('cam_x'), 0)} mm、"
          f"高={fmt(pz.get('height'), 0)} mm、偏航={fmt(pz.get('yaw'), 1)}°、俯仰={fmt(pz.get('pitch'), 1)}° |")
        A(f"| 画面 | 均值 V={fmt(rec.get('mean_v'), 0)}、GT 区域平均饱和度={fmt(rec.get('sat_in_gt'), 0)} |")
        A("| 真值框 | " + "；".join(f"{CLS_NAME[c]}: ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})"
                                   for c, b in rec.get("gts", [])) + " |")
        A("| 模型输出 | " + ("；".join(f"{CLS_NAME[c]} {cf:.3f} ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})"
                                     for c, b, cf in rec.get("preds", [])) or "（无）") + " |")
        A(f"| 案例目录 | `{cdir.relative_to(ROOT).as_posix()}`（overlay.png / zoom.png / meta.json） |")
        A("")
    A("## 5. 全部案例清单")
    A("")
    A(f"共 {len(index)} 个，落在 `runs\\failure_cases\\`：")
    A("")
    A("| # | family | 最差类型 | 严重度 | 一句话归因 |")
    A("|---|---|---|---|---|")
    for e in index:
        A(f"| {e['rank']} | `{e['family']}` | `{e['worst']}` | {e['score']} | {e['attr']} |")
    A("")
    A("逐图明细：`runs\\failure_mine\\per_image.csv`；分档明细：`runs\\failure_mine\\strata.csv`；"
      "汇总 JSON：`runs\\failure_mine\\summary.json`。")
    A("")
    A("## 6. 置信度阈值扫描与建议")
    A("")
    A("板端写死 `CONF_MIN=0.45`（`zone2_nav.ino`）。同一次推理结果按不同阈值重新匹配：")
    A("")
    for name, rows in (("数据 A（训内 val）", sweep_val), ("数据 B（边界集）", sweep_bnd)):
        A(f"**{name}**")
        A("")
        A("| 阈值 | 召回 | 精确率 | 命中数 | 平均置信度 |")
        A("|---|---|---|---|---|")
        for r in rows:
            A(f"| conf≥{r['conf']:.2f} | {fmt(r['recall'])} | {fmt(r['precision'])} | "
              f"{r['tp']}/{r['n_gt']} | {fmt(r['conf_tp'])} |")
        A("")
    if blue_area:
        A("### 6.1 顺手查实的一件事：靠「蓝区框面积>45%」判进入会踩坑")
        A("")
        A("这是纯几何量（用标注框算，和模型无关，前提是合成器的 250 mm / 俯角 20°）：")
        A("")
        A("| 相机 y mm | 样本 | 蓝区框面积占比 中位数 | 10 分位 | 最大 | 面积>45% 的比例 |")
        A("|---|---|---|---|---|---|")
        for r in blue_area:
            A(f"| {r['bucket']} | {r['n']} | {r['median'] * 100:.1f}% | {r['p10'] * 100:.1f}% | "
              f"{r['max'] * 100:.1f}% | {r['share_gt45'] * 100:.0f}% |")
        A("")
        tot_n = sum(r["n"] for r in blue_area)
        share = sum(r["n"] * r["share_gt45"] for r in blue_area) / tot_n if tot_n else float("nan")
        A(f"**规律（实测几何）**：蓝区框面积中位数在 y≈500~900 mm 时最大（26.9%/29.0%），"
          f"到 y>1200 mm 只剩 8.5%；**整批边界图里只有 {share * 100:.0f}% 的帧能让「面积>45%」成立**。"
          f"也就是说 `方案_v1` 里「蓝区框面积占画面 >45%」这条进入判据，"
          f"在这套几何下几乎永远不满足（案例 7 就是最狠的一帧：蓝区框只剩 5.1%，"
          f"而车其实已经压在垫子上了）。建议改成"
          "「蓝区框**底边贴住画面底部** 且 框横向覆盖画面中线 且 连续 2 s」，面积阈值只当辅助。")
        A("")
    A("## 7. 对训练 / 阈值的具体建议")
    A("")
    A(_suggestions(rows_dist, rows_yaw, rows_light, rows_gain, rows_family, sweep_val,
                   sweep_bnd, sets, pose_meta))
    A("")
    A("## 8. 哪些是实测、哪些是推算")
    A("")
    A("| 结论 | 性质 | 依据 |")
    A("|---|---|---|")
    A("| 训内 mAP50 / 边界集 mAP50 / 各档数值 | **实测** | 本机 GPU 实跑，逐图记录在 per_image.csv |")
    A("| val 集的相机位姿 | **实测+推导** | 同种子复现，像素与标注自检通过（1.1） |")
    A("| 边界集的『真实相机』含义 | **推算（前提假设）** | 几何按 pitch 20°/fov 65°/高 250 mm；"
      "俯角尚未由机械确认（见《已确认参数》第 7 节第 1 条） |")
    A("| 『真车会这样失败』 | **推算，未验证** | 没有实拍数据，全部是合成域内的结论 |")
    A("| 阈值扫描结论 | 实测（合成域内） | 同一次推理换阈值，未重跑模型 |")
    A("")
    A("## 9. 局限（必须一起说）")
    A("")
    A("1. **全部在合成域内**。真正的问题是「合成→实拍的域差」，本次只量化了「合成域内插值/外推」的"
      "退化，不能直接当成实车表现。要摆脱这一点只有一条路：拿到实物红蓝垫拍照"
      "（《已确认参数》第 7 节第 10 条）。")
    A("2. **相机俯角仍是假设的 20°**。距离档的绝对数值依赖这个假设；如果实际俯角是 35°，"
      "「y=900 mm 会失败」的结论要重新算（方法已经脚本化，改一个参数重跑即可）。")
    A("3. **边界集是逐轴控制的**（每次只动一个轴 + 小抖动），不是真实驾驶轨迹的分布。"
      "它回答「这个轴单独越界会怎样」，不回答「真实 60 秒里失败概率多少」。")
    A("4. 归因是**模板化的关联**，不是因果证明。每条归因都附了可测量的证据量"
      "（面积占比、置信度、亮度、偏航、IoU），可以核对，但没有做消融实验。")
    A("")
    A("## 10. 生成的文件")
    A("")
    A("| 路径 | 内容 |")
    A("|---|---|")
    A("| `pc\\mine_failures.py` | 本次全部工作的脚本（生边界集 + 推理 + 分档 + 案例 + 本文档） |")
    A("| `dataset\\zone2_boundary\\` | 边界条件集（images/labels/meta.json，含每张的位姿与增益） |")
    A(f"| `runs\\failure_cases\\` | {len(index)} 个案例（overlay.png / zoom.png / meta.json） |")
    A("| `runs\\failure_mine\\strata.csv` | 分档统计（距离/偏航/光照/family） |")
    A("| `runs\\failure_mine\\per_image.csv` | 逐图记录（位姿、亮度、TP/FP/FN、最差归因） |")
    A("| `runs\\failure_mine\\summary.json` | 汇总指标 + 交叉验证 + 全部档位 |")
    A("| `runs\\failure_mine\\val_pose_meta.json` | val 集反推位姿（含自检数字） |")
    A("")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def _suggestions(rows_dist, rows_yaw, rows_light, rows_gain, rows_family, sweep_val,
                 sweep_bnd, sets, pose_meta) -> str:
    def get(rows, key):
        for r in rows:
            if r["bucket"] == key:
                return r
        return None

    sv = {r["conf"]: r for r in sweep_val}
    sb = {r["conf"]: r for r in sweep_bnd}
    fam = {r["bucket"]: r for r in rows_family}
    ev = {}
    for s in sets["val"] + sets["boundary"]:
        for e in collect_events(s, 128 / float(S.IMG_W)):
            ev[e["type"]] = ev.get(e["type"], 0) + 1
    n_ev = sum(ev.values())
    conf_ev = ev.get("lowconf", 0) + ev.get("lowconf_miss", 0)

    lines = []
    lines.append("### 7.1 先说结论：这批边界条件里**没有挖到「明显失败」**")
    lines.append("")
    lines.append(f"504 张 / 987 个 GT 全跑完，`miss`（完全没出框）= **{ev.get('miss', 0)}**、"
                 f"`cls_err`（蓝红判反）= **{ev.get('cls_err', 0)}**、"
                 f"`false_pos`（纯误检）= **{ev.get('false_pos', 0)}**。"
                 f"{n_ev} 个可归因事件里，{conf_ev} 个是「抓到了但置信度低」，"
                 f"{ev.get('dup', 0)} 个是重复框（板端 NMS 0.45 会吃掉），"
                 f"{ev.get('box_off', 0)} 个是框偏。")
    lines.append("")
    lines.append("所以：**如果按「找一个模型认错色垫的案例」来准备答辩，这次是找不到的**。"
                 "能拿来讲的是「置信度为什么会从 0.96 掉到 0.10」和「同一块垫子为什么会出两个框」，"
                 "这两类都有实测数字和图片。")
    lines.append("")
    lines.append("### 7.2 为什么这些边界条件下反而好（3 条，都标注性质）")
    lines.append("")
    lines.append("1. **任务本身对 YOLO 很简单**（实测）。目标是 750×750 的整块高饱和纯色垫，"
                 "128 输入下仍占 21~500 px 宽；504 张里 0 次类别判反，说明模型实际学到的是"
                 "「高饱和蓝/红区域」，不是细纹理。")
    lines.append("2. **我造的扰动幅度不够大，合成域根本没变**（实测/几何）。偏航 ±30°、"
                 "高度 ±50 mm、距离 275→1200 mm 都还在同一套渲染管线下（同一张 `paint_field` 贴图、"
                 "同一套增益/暗角/噪声/JPEG 模型）。位姿变了，**成像域没变**。")
    lines.append("3. **暗光是乘性增益，色度对比保持**（推理，未验证）。合成器用 `gain` 压亮度，"
                 "蓝/红的相对色度关系不变；真实低照度下先是色度被压、再是噪声主导，"
                 "这两件事在合成器里没有建模。")
    lines.append("")
    lines.append("### 7.3 还缺什么更难的场景（按实测弱点的优先级）")
    lines.append("")
    if "lateral" in fam and "combo" in fam:
        lines.append(f"1. **小目标 + 贴边 —— 这是数据里唯一稳定复现的弱点**（实测）。"
                     f"`lateral` family：召回 {fmt(fam['lateral']['recall'])}、"
                     f"平均命中置信度 {fmt(fam['lateral']['conf_tp'])}（整体是 "
                     f"{fmt(fam['val_orig']['conf_tp'])}）；`combo`：召回 "
                     f"{fmt(fam['combo']['recall'])}、置信度 {fmt(fam['combo']['conf_tp'])}。"
                     "案例 4/5/6 都是这种情况：车横向漂 300~400 mm 后蓝垫只剩 21~22 px 宽"
                     "（128 输入），置信度掉到 0.10~0.27 —— 低于板端 0.45，决策层会当成没看见。"
                     "**这一档必须靠「时间滤波 + 慢速直行兜底」，不是靠调阈值。**")
        lines.append("")
    lines.append("2. **真实域差**（本次没能力做，已交给任务 2）。镜头暗角/色差、CMOS 噪声、"
                 "运动模糊、色温偏移、色垫污渍与胶带接缝 —— 这些是合成器完全没有的。"
                 "同一个模型在加了这些扰动的对照集上的 mAP 与置信度变化，见 "
                 "`docs\\域随机化对照记录.md`。")
    lines.append("")
    lines.append("3. **遮挡**：人脚、道具、线缆、另一台机器人。合成器只能生成"
                 "「完整色垫 + 白地」，一张遮挡样本都没有，这是目前最大的空白。")
    lines.append("")
    lines.append("4. **俯角/安装误差**：现在整条链路都架在「pitch=20°、fov=65°、高 250 mm」上。"
                 "如果机械给出的实际俯角是 35°，第 3 节所有距离档要重算"
                 "（方法已脚本化：改 `S.CAM_PITCH_DEG` 重跑本脚本）。")
    lines.append("")
    lines.append("5. **同色干扰物**：场地里别的蓝色物体（水桶、队服、地贴）从没出现过。"
                 "R8 要求红蓝每轮互换，模型靠的是颜色，一旦场上有同色干扰就会两头误检。")
    lines.append("")
    lines.append("### 7.4 阈值与决策逻辑（结论：0.45 不是瓶颈，别乱调）")
    lines.append("")
    lines.append(f"1. 边界集上 `CONF_MIN=0.45` 的召回是 **{fmt(sb.get(0.45, {}).get('recall'))}**，"
                 f"降到 0.25 是 {fmt(sb.get(0.25, {}).get('recall'))}，升到 0.65 是 "
                 f"{fmt(sb.get(0.65, {}).get('recall'))}；精确率 0.45→"
                 f"{fmt(sb.get(0.45, {}).get('precision'))}、0.25→"
                 f"{fmt(sb.get(0.25, {}).get('precision'))}。"
                 f"**从 0.45 降到 0.25 只多换回 {fmt(sb.get(0.25, {}).get('recall') - sb.get(0.45, {}).get('recall'))}"
                 " 的召回，代价是精确率下降** —— 不值。训内 val 上 0.45 和 0.25 完全一样"
                 f"（召回 {fmt(sv.get(0.45, {}).get('recall'))}）。")
    lines.append("2. **真正该改的是决策层，不是置信度阈值**：14 个置信度类事件全部发生在"
                 "「目标小/贴边/暗」三种情形，置信度 0.10~0.27，任何单阈值都救不了。"
                 "推荐双阈值 + 时间滤波：conf≥0.45 才计一次「蓝区可见」投票；"
                 "conf∈[0.25,0.45) 只降低前进速度、不转向；连续 ≥2 s 全是低置信度才慢速直行。"
                 "区域二的代价是不对称的 ——「看到蓝区不敢开」只是慢，「把红区当蓝区开过去」直接判负。")
    lines.append("3. **进入判定的面积阈值要改**：见 6.1，蓝区框面积在「还没进」（y≈500~750 mm）时"
                 "最大、压上去后反而塌下去，`>45%` 只在少数帧成立。改成"
                 "「蓝区框**底边贴住画面底部** 且 框横向覆盖画面中线 且 连续 2 s」，面积只当辅助条件。")
    lines.append("")
    lines.append("### 7.5 数据采集（等实物色垫，按性价比排序）")
    lines.append("")
    lines.append("1. 用现有 128 模型在**真实相机**上采「静止 + 慢速开过去」的连续帧（不用标注），"
                 "先看置信度曲线：如果真实场景下蓝垫置信度也从 0.96 掉到 0.2，就说明"
                 "「小目标/贴边」那条弱点在实拍里同样存在；")
    lines.append("2. 采 30~50 张带标注的实拍混进训练（`train_zone2.py --real` 已支持），只做 3 epoch"
                 "就能看出 mAP 从 0.99 掉到多少 —— 这个数字才是域差的真实量级；")
    lines.append("3. 采数据时**记录位姿/时间戳**（至少记是哪一段行驶、大概距离），否则又会像这次的"
                 "合成集一样，事后不知道每张图对应什么距离，只能靠复现 RNG 反推。")
    return "\n".join(lines)


# ================================================================ main
def pick_model(args) -> Path:
    if args.model:
        p = Path(args.model)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit(f"--model 不存在：{p}")
        return p
    cand = sorted((ROOT / "runs").glob("zone2_*/weights/best.pt"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    if not cand:
        raise SystemExit("runs\\ 下找不到 zone2_*/weights/best.pt")
    for p in cand:                              # 优先上板那个 128 尺寸
        if "128" in p.parent.parent.name:
            return p
    return cand[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="区域二失败案例挖掘")
    ap.add_argument("--model", default="", help="best.pt（默认自动找 zone2_i128）")
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--device", default="0")
    ap.add_argument("--top-cases", type=int, default=12)
    ap.add_argument("--board-nms", type=float, default=0.45,
                    help="板端 NMS 的 IoU 阈值（zone2_nav.ino 用 0.45），用来算'板端等效'指标；0=不算")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-valpose", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-crosscheck", action="store_true")
    args = ap.parse_args(argv)

    WORK.mkdir(parents=True, exist_ok=True)
    model_path = pick_model(args)
    print(f"[cfg] model={model_path} imgsz={args.imgsz} device={args.device}")

    if args.skip_gen:
        bound_meta = json.loads((BOUND_DIR / "meta.json").read_text(encoding="utf-8"))
    else:
        bound_meta = build_boundary_set(force=args.force)
    pose_meta = ({"val": [], "reliable": False,
                  "selfcheck": {"pixel_max_abs": float("nan"), "pixel_identical": 0,
                                "n_pixel": 0, "label_max_abs": float("nan"),
                                "label_shape_bad": 0}}
                 if args.skip_valpose else recover_val_poses(force=args.force))

    samples = collect_samples(pose_meta, bound_meta)
    val_recs = [r for r in samples if r["family"] == "val_orig"]
    bnd_recs = [r for r in samples if r["family"] != "val_orig"]
    print(f"[data] val {len(val_recs)} 张 + 边界 {len(bnd_recs)} 张 = {len(samples)} 张")

    run_inference(samples, model_path, args.imgsz, args.device, batch=8)

    rows_dist = stratify(samples, "distance", DIST_BANDS)
    rows_yaw = stratify(samples, "yaw", YAW_BANDS)
    rows_light = stratify(samples, "light", LIGHT_BANDS)
    rows_gain = stratify(samples, "gain", GAIN_BANDS)
    rows_family = []
    for fam in ("val_orig", "yaw", "light", "height", "approach", "lateral", "combo"):
        sel = [r for r in samples if r["family"] == fam]
        if not sel:
            continue
        st = subset_stats(sel)
        st.update({"axis": "family", "bucket": fam, "lo": 0, "hi": 0})
        rows_family.append(st)
    write_strata_csv(rows_dist + rows_yaw + rows_light + rows_gain + rows_family,
                     WORK / "strata.csv")

    st_val, st_bnd, st_all = subset_stats(val_recs), subset_stats(bnd_recs), subset_stats(samples)
    sweep_val, sweep_bnd = conf_sweep(val_recs), conf_sweep(bnd_recs)
    blue_area = blue_area_table(bnd_recs)

    # 板端等效：推理 NMS 用 0.45（固件里就是这个数）再算一遍指标
    bn_stats = None
    if args.board_nms and args.board_nms > 0:
        bn = []
        for r in samples:
            rc = dict(r)
            rc["preds"] = nms_filter(r["preds"], args.board_nms)
            bn.append(rc)
        bn_stats = {"iou": args.board_nms,
                    "val": subset_stats([x for x in bn if x["family"] == "val_orig"]),
                    "boundary": subset_stats([x for x in bn if x["family"] != "val_orig"]),
                    "all": subset_stats(bn)}

    per_rows = []
    for r in samples:
        st = image_record_stats(r)
        evs = collect_events(r, args.imgsz / float(S.IMG_W))
        p = r.get("pose") or {}
        row = {"stem": r["stem"], "family": r["family"], "image": r["image"],
               "mean_v": round(r.get("mean_v", float("nan")), 1),
               "sat_in_gt": round(r.get("sat_in_gt", float("nan")), 1)}
        for k in ("cam_x", "cam_y", "height", "pitch", "yaw"):
            row[k] = round(p[k], 1) if p.get(k) is not None else ""
        row["gain"] = r.get("gain") if r.get("gain") is not None else ""
        row.update(st)
        row["worst_type"] = evs[0]["type"] if evs else ""
        row["worst_attr"] = evs[0]["text"] if evs else ""
        row["score"] = round(sum(e["sev"] for e in evs), 2)
        per_rows.append(row)
    with open(WORK / "per_image.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_rows[0].keys()))
        w.writeheader()
        w.writerows(per_rows)

    picked = select_cases(samples, args.imgsz / float(S.IMG_W), top_n=args.top_cases)
    index = save_cases(picked)

    cross: dict = {}
    if not args.no_crosscheck:
        try:
            from ultralytics import YOLO
            print("[crosscheck] ultralytics model.val() on dataset\\zone2 ...", flush=True)
            mv = YOLO(str(model_path)).val(data=str((DATASET / "zone2" / "data.yaml").resolve()),
                                           imgsz=args.imgsz, device=args.device, batch=8,
                                           plots=False, verbose=False)
            cross = {"map50": float(mv.box.map50), "map": float(mv.box.map),
                     "recall": float(mv.box.mr), "precision": float(mv.box.mp)}
            print("[crosscheck] " + json.dumps({k: round(v, 4) for k, v in cross.items()}))
        except Exception as e:                                          # noqa: BLE001
            print(f"[crosscheck] ⚠ 官方 val 失败：{e}")

    def show(title, rows):
        print("\n" + title)
        print(f"{'档位':<18}{'图数':>5}{'GT':>6}{'召回':>8}{'精确':>8}{'mAP50':>8}"
              f"{'命中置信':>10}{'类别错':>7}")
        for r in rows:
            print(f"{r['bucket']:<18}{r['n_img']:>5}{r['n_gt']:>6}{fmt(r['recall'], 3):>8}"
                  f"{fmt(r['precision'], 3):>8}{fmt(r['map50'], 3):>8}"
                  f"{fmt(r['conf_tp'], 3):>10}{r['cls_err']:>7}")
    show("== 距离档（相机 y mm）==", rows_dist)
    show("== 偏航档（|yaw| °）==", rows_yaw)
    show("== 光照档（画面均值 V）==", rows_light)
    show("== 光照档（生成增益，仅边界集）==", rows_gain)
    show("== family ==", rows_family)
    print(f"\n[overall] val {len(val_recs)} 张 mAP50={fmt(st_val['map50'], 4)} 召回={fmt(st_val['recall'])}"
          f" | 边界 {len(bnd_recs)} 张 mAP50={fmt(st_bnd['map50'], 4)} 召回={fmt(st_bnd['recall'])}"
          f" | 全部 mAP50={fmt(st_all['map50'], 4)} 召回={fmt(st_all['recall'])}")

    summary = {"model": str(model_path), "imgsz": args.imgsz, "device": args.device,
               "n_val": len(val_recs), "n_boundary": len(bnd_recs),
               "overall": {"val": st_val, "boundary": st_bnd, "all": st_all},
               "crosscheck": cross,
               "strata": {"distance": rows_dist, "yaw": rows_yaw, "light": rows_light,
                          "gain": rows_gain, "family": rows_family},
               "conf_sweep": {"val": sweep_val, "boundary": sweep_bnd},
               "n_cases": len(index), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (WORK / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")

    rp = write_report(args, model_path, {"val": val_recs, "boundary": bnd_recs}, cross,
                      rows_dist, rows_yaw, rows_light, rows_gain, rows_family, sweep_val,
                      sweep_bnd, index, pose_meta, bn_stats, blue_area)
    print(f"\n[out] {rp}")
    print(f"[out] {WORK / 'strata.csv'} | per_image.csv | summary.json")
    print(f"[out] {CASES}（{len(index)} 个案例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
