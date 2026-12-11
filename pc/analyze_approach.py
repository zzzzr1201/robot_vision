#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analyze_approach.py —— 把区域二的"接近过程"量化出来，用来标定决策阈值。

要回答的三个问题（《区域二_方案_v1》第 5 节 / 本轮任务的第 1 步）：

  1. 蓝区框的**面积占画面比例** area 随纵向距离 y 怎么变；
  2. 蓝区框的**底边 y / 画面高** bottom 随 y 怎么变；
  3. 蓝区框的**中心横向偏差** e = (cx - W/2)/(W/2) 随偏航角 yaw 怎么变。

做法：直接复用 pc\\synth_zone2.py 的相机单应模型（同一套场地几何、同一套相机参数），
但**位姿是我指定的**，不是随机采样。这样"y=1035 mm、yaw=0"这种工况可以精确复现。

两路数据同时给出：
  * geo   ：把色垫四角按 H 投影、裁到画面内得到的**几何真值**（解析计算，无模型）；
  * model ：`runs\\zone2_i128\\weights\\best.pt`（板端 int8 128 模型的浮点等价物）
            在**完全一样的图上**用 ultralytics 推理的结果。

  为什么要分两路：模型只在"起始框附近"训练过（见下方 TRAIN_POSE_NOTE），
  接近过程的后半段是**分布外**推断，必须先把"几何上应该是什么样"钉死，
  再用模型输出与它的偏差来衡量域差有多大。

用法：
    python pc\\analyze_approach.py sweep            # 跑全部扫描，出 csv/表格
    python pc\\analyze_approach.py plot             # 出曲线 PNG
    python pc\\analyze_approach.py sweep --no-model # 只算几何真值（秒级，不加载 YOLO）

输出（全部在 runs\\threshold_calib\\ 下）：
    approach_sweep.csv     主扫描：x=750, y=275..1400/50, yaw=-15..+15
    pitch_sens.csv         俯角敏感性：pitch=12/16/20/24/28
    inside_blue.csv        已经在蓝区内部（x=1125 = 蓝垫中心）时的外观
    report_tables.md       上面三张表的 markdown 版（直接抄进 docs\\阈值标定记录.md）
    *.png                  曲线
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "runs" / "threshold_calib"

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

sys.path.insert(0, str(ROOT / "pc"))
import synth_zone2 as S  # noqa: E402

# ---------------------------------------------------------------- 板端口径
SRC_W, SRC_H = 320, 240     # 板端采集分辨率（QVGA）——所有"画面比例"的分母
RENDER_W, RENDER_H = 640, 480   # 先按 VGA 渲染再降采样，模拟相机镜头的低通
JPEG_Q = 30                 # 板端 jpeg_quality=12（好于 q30）；用 q30 是保守（更糊）

# 起始框中心（场地 mm）：近边距入口边 75，框深 400 → 车/相机中心 y=275
START_Y = S.START_EDGE_GAP + S.START_FRAME / 2.0      # 275
FIELD_CX = S.FIELD_W / 2.0                            # 750：起点横向居中
# 蓝垫中心：red_left=False 时蓝垫在 x∈[0,750] → 375；red_left=True 时在 x∈[750,1500] → 1125
BLUE_CX = {True: FIELD_CX + S.PAD_W / 2.0, False: S.PAD_W / 2.0}

# 场地平面里"相机正前方"半空间的裁剪余量（mm）。色垫的四角一旦跑到相机背后
# （z_c<=0），透视投影就没有意义（w<=0 → 坐标变无穷）。pc\synth_zone2.py 原来
# 的处理是"只要有角点在背后就把整块垫丢掉"——那在起始框附近够用，但车开进判别区
# 之后**四个角里有近边两个在背后**，会把整块蓝垫误判成"看不见"。这里改成先在
# 场地平面里把矩形按 z_c>=MARGIN 裁掉，再投影，几何才是对的。
FRONT_MARGIN_MM = 5.0

# 模型训练时的位姿分布（pc\\synth_zone2.py make_sample，原文抄下来）：
#   cx = 750 ± 60, cy = 275 ± 40, yaw = ±18°, pitch = 20 ± 6, roll = ±4, height = 250 ± 25
# → 也就是说 y 只覆盖 235..315 mm。y=400 以后全是**分布外**。
TRAIN_POSE_NOTE = "cx=750±60 cy=275±40 yaw=±18 pitch=20±6 roll=±4 h=250±25"

GEOM = dict(height=S.CAM_HEIGHT_MM, pitch=S.CAM_PITCH_DEG, fov=S.CAM_FOV_H_DEG)

_frames = None


# ---------------------------------------------------------------- 渲染
def _field_texture(red_left: bool):
    """1500×1500 的俯视贴图，只画一次（每次 paint_field 要 6.7 MB 浮点）。"""
    global _frames
    if _frames is None:
        _frames = {}
    key = bool(red_left)
    if key not in _frames:
        rng = random.Random(20261124)
        _frames[key] = S.paint_field(key, rng, np.random.default_rng(20261124), 1.0)
    return _frames[key]


def _clip_halfplane(poly, f):
    """Sutherland–Hodgman：把凸多边形裁到 f(X,Y) >= 0 的半平面里。"""
    out = []
    n = len(poly)
    for i in range(n):
        X0, Y0 = poly[i]
        X1, Y1 = poly[(i + 1) % n]
        v0, v1 = f(X0, Y0), f(X1, Y1)
        if v0 >= 0:
            out.append((X0, Y0))
        if (v0 >= 0) != (v1 >= 0):
            t = v0 / (v0 - v1)
            out.append((X0 + t * (X1 - X0), Y0 + t * (Y1 - Y0)))
    return out


def render_pose(cam_x, cam_y, height, pitch, yaw, roll=0.0, fov=None,
                red_left=False, src_w=SRC_W, src_h=SRC_H, want_img=True):
    """指定相机位姿 → (QVGA RGB ndarray, {cls: (bbox, visible_ratio)})。

    bbox 是**几何真值**：色垫四角投影 + 裁到画面内 + 取轴对齐外接框，
    坐标空间是 src_w×src_h 采集像素，和固件 [u] det 打印的同一套。
    与 pc\\synth_zone2.py 生成标注同口径，唯一区别是色垫跑到相机背后时
    先把矩形在场地平面里裁掉再投影（见 FRONT_MARGIN_MM）。
    """
    fov = GEOM["fov"] if fov is None else fov
    Hm = S.camera_homography((cam_x, cam_y), height, pitch, yaw, roll, fov,
                             RENDER_W, RENDER_H)
    if not np.all(np.isfinite(Hm)):
        return None, {}

    texture = _field_texture(red_left)
    Sm = np.diag([1.0, 1.0, 1.0])
    Sm[1, 1] = -1.0
    Sm[1, 2] = S.FIELD_H
    Htot = Hm @ Sm
    if want_img:
        img = cv2.warpPerspective(texture, Htot, (RENDER_W, RENDER_H),
                                  flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
    else:
        img = None

    # 相机光轴（前向 z_c）在场地平面上的表达式：z_c(X,Y) 只和 yaw/pitch 有关
    cyw, syw = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp = math.cos(math.radians(pitch))
    sp = math.sin(math.radians(pitch))
    zc = (syw * cp, cyw * cp, sp * height)

    def front(X, Y):
        return zc[0] * (X - cam_x) + zc[1] * (Y - cam_y) + zc[2] - FRONT_MARGIN_MM

    k = src_w / float(RENDER_W)
    frame_poly = np.array([[0, 0], [RENDER_W - 1, 0],
                           [RENDER_W - 1, RENDER_H - 1], [0, RENDER_H - 1]], np.float32)
    out = {}
    for name, x0, y0, x1, y1 in S.field_rects(red_left):
        quad = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        vis_poly = _clip_halfplane(quad, front)
        if len(vis_poly) < 3:
            continue                      # 整块垫都在相机背后
        p = np.array(vis_poly, np.float32).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(p, Hm).reshape(-1, 2)
        if not np.isfinite(proj).all():
            continue
        proj = np.clip(proj, -1e5, 1e5)
        area, inter = cv2.intersectConvexConvex(proj.astype(np.float32).reshape(-1, 1, 2),
                                               frame_poly.reshape(-1, 1, 2))
        if inter is None or area <= 0:
            continue
        inter = inter.reshape(-1, 2)
        xs, ys = inter[:, 0], inter[:, 1]
        bx0, bx1 = float(xs.min()) * k, float(xs.max()) * k
        by0, by1 = float(ys.min()) * k, float(ys.max()) * k
        if bx1 - bx0 < 2 or by1 - by0 < 2:
            continue
        out[S.CLASS_ID[name]] = {
            "box": (bx0, by0, bx1, by1),
            "vis": float(area) / (RENDER_W * RENDER_H),   # 真实可见面积占比
        }

    # 降采样到 QVGA（相机镜头/传感器的低通）+ JPEG 往返（q30，比板端 q12 更糊）
    if not want_img:
        return None, out
    small = cv2.resize(img, (src_w, src_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    if ok:
        small = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return small, out


# ---------------------------------------------------------------- 指标（严格照固件口径）
PAD_FAR_Y = S.FIELD_H      # 蓝垫远边 y=1500（场地几何，固件里也是这个常数）


def metrics_of(box, w=SRC_W, h=SRC_H):
    x0, y0, x1, y1 = box
    cx = (x0 + x1) * 0.5
    return {
        "e": (cx - w * 0.5) / (w * 0.5),            # 固件 decide(): d.e
        "area": (x1 - x0) * (y1 - y0) / float(w * h),  # 固件 decide(): d.areaRatio
        "bottom": y1 / float(h),                     # 固件 decide(): d.bottomY
        "top": y0 / float(h),                        # 固件 decide(): d.topY  ← 新增，随 y 单调
        "cx": cx, "w": x1 - x0, "hgt": y1 - y0,
    }


def est_y_from_top(top_ratio, w=SRC_W, h=SRC_H, pitch=None, height=None, fov=None):
    """固件同款：由"蓝区框顶边比例"反推自车纵向位置 y(mm)。

    顶边 = 蓝垫**远边**（场地 y=1500，固定）在画面里的位置。俯角/高度/视场角都是
    相机安装常数，所以这个反推把"像素比例"换成"物理位置"，俯角改了只改一个宏。

        u = (top - 0.5) * (h/w) * 2*tan(fov/2) = tan(theta - pitch)
        theta = atan(u) + pitch                 # 视线俯角（地面点方向）
        d = height / tan(theta)                 # 到该点的水平距离
        y = 1500 - d

    只用到**比例**（h/w、top），所以和分辨率无关。
    """
    pitch = GEOM["pitch"] if pitch is None else pitch
    height = GEOM["height"] if height is None else height
    fov = GEOM["fov"] if fov is None else fov
    u = (top_ratio - 0.5) * (h / float(w)) * 2.0 * math.tan(math.radians(fov) / 2.0)
    theta = math.degrees(math.atan(u)) + pitch
    if theta <= 0.05:
        return float("inf")          # 远边在水平线上/上方 → 无穷远
    return PAD_FAR_Y - height / math.tan(math.radians(theta))



# ---------------------------------------------------------------- 模型
_MODEL = None


def load_model(path: Path, imgsz: int):
    global _MODEL
    from ultralytics import YOLO
    _MODEL = (YOLO(str(path)), imgsz)
    return _MODEL


def model_dets(images, conf=0.05):
    """返回每张图上"最高分蓝框"的指标（没有就是 None）。imgsz 必须和板端模型一致。"""
    if _MODEL is None:
        raise RuntimeError("先 load_model()")
    model, imgsz = _MODEL
    res = model.predict(source=list(images), imgsz=imgsz, conf=conf, iou=0.45,
                        max_det=10, verbose=False, device=0)
    out = []
    for r in res:
        best = None
        bs = 0.0
        for b in r.boxes:
            cls = int(b.cls.item())
            cf = float(b.conf.item())
            if cls != 0:
                continue
            if cf > bs:
                bs = cf
                best = (float(b.xyxy[0, 0]), float(b.xyxy[0, 1]),
                        float(b.xyxy[0, 2]), float(b.xyxy[0, 3]))
        out.append(None if best is None else {"conf": bs, "box": best})
    return out


# ---------------------------------------------------------------- 主扫描
BLUE_ON_RIGHT = True   # True → red_left=True → 蓝垫在右 x∈[750,1500]（同 val_000000）
SWEEP_YS = list(range(275, 1401, 50))
SWEEP_YAWS = [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]


def sweep_main(use_model: bool, model_path: Path, imgsz: int,
               red_left: bool = BLUE_ON_RIGHT):
    rows = []
    imgs = []
    for y in SWEEP_YS:
        for yaw in SWEEP_YAWS:
            img, geo = render_pose(FIELD_CX, float(y), GEOM["height"],
                                   GEOM["pitch"], yaw, red_left=red_left)
            gm = metrics_of(geo[0]["box"]) if 0 in geo else None
            rows.append({"y": y, "yaw": yaw, "img": img, "red_left": int(red_left),
                         "geo_e": gm["e"] if gm else float("nan"),
                         "geo_area": gm["area"] if gm else 0.0,
                         "geo_bottom": gm["bottom"] if gm else 0.0,
                         "geo_top": gm["top"] if gm else float("nan"),
                         "geo_yest": est_y_from_top(gm["top"]) if gm else float("nan"),
                         "geo_vis": geo[0]["vis"] if 0 in geo else 0.0})
            imgs.append(img)

    if use_model:
        dets = model_dets(imgs)
        for r, d in zip(rows, dets):
            if d is None:
                r.update(m_conf=0.0, m_e=float("nan"), m_area=0.0, m_bottom=0.0,
                         m_top=float("nan"), m_yest=float("nan"))
            else:
                mm = metrics_of(d["box"])
                r.update(m_conf=d["conf"], m_e=mm["e"], m_area=mm["area"],
                         m_bottom=mm["bottom"], m_top=mm["top"],
                         m_yest=est_y_from_top(mm["top"]))
    return rows


def sweep_pitch(use_model: bool, model_path: Path, imgsz: int):
    rows = []
    imgs = []
    pitches = [12.0, 16.0, 20.0, 24.0, 28.0]
    for pitch in pitches:
        for y in (275, 400, 550, 700, 850, 1000, 1200, 1400):
            img, geo = render_pose(FIELD_CX, float(y), GEOM["height"], pitch, 0.0,
                                   red_left=BLUE_ON_RIGHT)
            gm = metrics_of(geo[0]["box"]) if 0 in geo else None
            rows.append({"pitch": pitch, "y": y, "img": img,
                         "geo_e": gm["e"] if gm else float("nan"),
                         "geo_area": gm["area"] if gm else 0.0,
                         "geo_bottom": gm["bottom"] if gm else 0.0,
                         "geo_top": gm["top"] if gm else float("nan"),
                         "geo_yest": est_y_from_top(gm["top"]) if gm else float("nan"),
                         "geo_yest_20": (est_y_from_top(gm["top"], pitch=20.0)
                                         if gm else float("nan"))})
            imgs.append(img)
    if use_model:
        for r, d in zip(rows, model_dets(imgs)):
            r["m_area"] = metrics_of(d["box"])["area"] if d else 0.0
            r["m_bottom"] = metrics_of(d["box"])["bottom"] if d else 0.0
            r["m_conf"] = d["conf"] if d else 0.0
    return rows


def sweep_inside(use_model: bool, model_path: Path, imgsz: int):
    """已经在蓝区内部：x 从分界线（750）走到蓝垫中心（1125）。"""
    rows = []
    imgs = []
    target_cx = BLUE_CX[BLUE_ON_RIGHT]
    for y in (275, 500, 750, 900, 1000, 1100, 1250, 1400):
        for x in (FIELD_CX, (FIELD_CX + target_cx) / 2.0, target_cx):
            img, geo = render_pose(x, float(y), GEOM["height"], GEOM["pitch"], 0.0,
                                   red_left=BLUE_ON_RIGHT)
            gm = metrics_of(geo[0]["box"]) if 0 in geo else None
            rows.append({"y": y, "x": x, "img": img,
                         "geo_e": gm["e"] if gm else float("nan"),
                         "geo_area": gm["area"] if gm else 0.0,
                         "geo_bottom": gm["bottom"] if gm else 0.0,
                         "geo_top": gm["top"] if gm else float("nan"),
                         "geo_yest": est_y_from_top(gm["top"]) if gm else float("nan")})
            imgs.append(img)
    if use_model:
        for r, d in zip(rows, model_dets(imgs)):
            r["m_area"] = metrics_of(d["box"])["area"] if d else 0.0
            r["m_bottom"] = metrics_of(d["box"])["bottom"] if d else 0.0
            r["m_e"] = metrics_of(d["box"])["e"] if d else float("nan")
            r["m_top"] = metrics_of(d["box"])["top"] if d else float("nan")
            r["m_yest"] = est_y_from_top(r["m_top"]) if d else float("nan")
            r["m_conf"] = d["conf"] if d else 0.0
    return rows


def sweep_symmetry(use_model: bool, model_path: Path, imgsz: int):
    """红蓝互换：e/area/bottom 应当只是 e 反号，其余不变（规则 R8）。"""
    rows = []
    for red_left in (False, True):
        for y in (275, 500, 750, 1000, 1400):
            for yaw in (-10.0, 0.0, 10.0):
                _, geo = render_pose(FIELD_CX, float(y), GEOM["height"],
                                     GEOM["pitch"], yaw, red_left=red_left)
                gm = metrics_of(geo[0]["box"]) if 0 in geo else None
                rows.append({"blue_left": int(not red_left), "y": y, "yaw": yaw,
                             "geo_e": gm["e"] if gm else float("nan"),
                             "geo_area": gm["area"] if gm else 0.0,
                             "geo_bottom": gm["bottom"] if gm else 0.0})
    return rows



# ---------------------------------------------------------------- 输出
def write_csv(path: Path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for r in rows:
            wr.writerow([_fmt(r.get(c)) for c in cols])


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.4f}"
    return v


def md_table_main(rows):
    """y × yaw 透视成几张表，几何值 + 模型值并列。"""
    yaws = sorted({r["yaw"] for r in rows})
    ys = sorted({r["y"] for r in rows})
    lines = []
    head = "| y(mm) | " + " | ".join(f"yaw {int(a):+d}°" for a in yaws) + " |"
    sep = "|" + "---|" * (len(yaws) + 1)

    def block(title, gk, mk):
        lines.append(f"\n### {title}\n")
        lines.append(head)
        lines.append(sep)
        for y in ys:
            cells = []
            for a in yaws:
                r = next((t for t in rows if t["y"] == y and t["yaw"] == a), None)
                g = r.get(gk) if r else None
                if g is None or (isinstance(g, float) and math.isnan(g)):
                    cells.append("-")
                    continue
                if mk in r:
                    mv = r[mk]
                    cells.append(f"{g:.2f} / {mv:.2f}"
                                 if not (isinstance(mv, float) and math.isnan(mv))
                                 else f"{g:.2f} / -")
                else:
                    cells.append(f"{g:.2f}")
            lines.append(f"| {y} | " + " | ".join(cells) + " |")

    block("表 A1 · 蓝区框面积占画面比例（几何真值 / 128 模型）", "geo_area", "m_area")
    block("表 A2 · 蓝区框底边 y / 画面高（几何真值 / 模型）", "geo_bottom", "m_bottom")
    block("表 A3 · 蓝区框顶边 y / 画面高（几何真值 / 模型）", "geo_top", "m_top")
    block("表 A4 · 横向偏差 e（几何真值 / 模型）", "geo_e", "m_e")
    block("表 A5 · 由顶边反推的自车纵向位置 y_est(mm)（几何真值 / 模型）", "geo_yest", "m_yest")
    return "\n".join(lines)


def md_table_pitch(rows):
    pitches = sorted({r["pitch"] for r in rows})
    ys = sorted({r["y"] for r in rows})
    lines = ["### 表 B · 俯角敏感性（yaw=0, x=750）",
             "每格：面积占比 / 底边比例 / 用真实俯角反推的 y_est / 用 20° 反推的 y_est\n",
             "| pitch(°) | " + " | ".join(f"y={y}" for y in ys) + " |",
             "|" + "---|" * (len(ys) + 1)]
    for p in pitches:
        cells = []
        for y in ys:
            r = next((t for t in rows if t["pitch"] == p and t["y"] == y), None)
            if r is None:
                cells.append("-")
                continue
            cells.append(f"{r['geo_area']:.2f}/{r['geo_bottom']:.2f}/"
                         f"{r['geo_yest']:.0f}/{r['geo_yest_20']:.0f}")
        lines.append(f"| {p:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cell_of(row: dict, gk: str, mk: str) -> str:
    """一格 = "几何值/模型值"，缺值写 "-"。

    原来是写在双层循环里的闭包（每格都重定义一个函数），提到模块级后少一层函数对象开销，
    也顺手避开了"闭包捕获循环变量"这一类隐患。
    """
    g = row.get(gk)
    if g is None or (isinstance(g, float) and math.isnan(g)):
        return "-"
    m = row.get(mk)
    if m is not None and not (isinstance(m, float) and math.isnan(m)):
        return f"{float(g):.2f}/{float(m):.2f}"
    return f"{float(g):.2f}/-"


def md_table_inside(rows):
    ys = sorted({r["y"] for r in rows})
    xs = sorted({r["x"] for r in rows})
    lines = ["### 表 C · 已在蓝区内部（yaw=0），每格 geo / model：area / bottom / e / y_est\n",
             "| y(mm) | " + " | ".join(f"x={x:.0f}" for x in xs) + " |",
             "|" + "---|" * (len(xs) + 1)]
    for y in ys:
        cells = []
        for x in xs:
            r = next((t for t in rows if t["y"] == y and t["x"] == x), None)
            if r is None:
                cells.append("-")
                continue

            cells.append(cell_of(r, "geo_area", "m_area") + " " +
                         cell_of(r, "geo_bottom", "m_bottom") + " " +
                         cell_of(r, "geo_e", "m_e") + " " +
                         cell_of(r, "geo_yest", "m_yest"))
        lines.append(f"| {y} | " + " | ".join(cells) + " |")
    return "\n".join(lines)



# ---------------------------------------------------------------- 喂图用测试位姿
# 每一行 = 一张要喂给板子的 320×240 JPEG + 期望的决策输出。
# 选这些位姿的理由：
#   * 起点（y=275）—— 起始状态，必须 **不** 触发进入，且 e 有符号
#   * y=750 分界线 —— 临界
#   * y=1000 蓝垫中心 —— 必须触发进入（enter=1）
#   * y=1250 深入蓝区 —— 蓝垫已滑出近场，板端应当"看不见"（实测模型 conf→0）
#   * 每个距离都做蓝在左/蓝在右一对 —— 除 e 反号外其余指标必须一致（规则 R8）
FEED_POSES = [
    # (name, x, y, yaw, blue_on_right)
    ("y0275_blueR", 750.0, 275.0, 0.0, True),
    ("y0275_blueL", 750.0, 275.0, 0.0, False),
    ("y0275_yawP12", 750.0, 275.0, 12.0, True),
    ("y0275_yawM12", 750.0, 275.0, -12.0, True),
    ("y0750_mid_blueR", 750.0, 750.0, 0.0, True),
    ("y1000_ctr_blueR", 1125.0, 1000.0, 0.0, True),
    ("y1000_ctr_blueL", 375.0, 1000.0, 0.0, False),
    ("y1250_ctr_blueR", 1125.0, 1250.0, 0.0, True),
]


def emit_feed(use_model: bool, model_path: Path, imgsz: int):
    """把测试位姿渲染成 320×240 JPEG（板端 u 命令只收这个尺寸）并给出期望值。"""
    outdir = OUTDIR / "feed"
    outdir.mkdir(parents=True, exist_ok=True)
    rows, imgs = [], []
    for name, x, y, yaw, blue_right in FEED_POSES:
        img, geo = render_pose(x, y, GEOM["height"], GEOM["pitch"], yaw,
                               red_left=blue_right)
        b = geo.get(0)
        gm = metrics_of(b["box"]) if b else None
        p = outdir / f"{name}.jpg"
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            buf.tofile(str(p))
        rows.append({"name": name, "file": str(p), "x": x, "y": y, "yaw": yaw,
                     "blue_right": int(blue_right),
                     "geo_e": gm["e"] if gm else float("nan"),
                     "geo_area": gm["area"] if gm else 0.0,
                     "geo_bottom": gm["bottom"] if gm else 0.0,
                     "geo_top": gm["top"] if gm else float("nan"),
                     "geo_yest": est_y_from_top(gm["top"]) if gm else float("nan"),
                     "expect_enter": int(bool(gm) and
                                         est_y_from_top(gm["top"]) >= 950.0 and
                                         gm["bottom"] >= 0.95 and gm["area"] >= 0.18 and
                                         abs(gm["e"]) <= 0.30)})
        imgs.append(img)
    if use_model:
        for r, d in zip(rows, model_dets(imgs)):
            r["m_conf"] = d["conf"] if d else 0.0
            r["m_e"] = metrics_of(d["box"])["e"] if d else float("nan")
            r["m_area"] = metrics_of(d["box"])["area"] if d else 0.0
            r["m_yest"] = (est_y_from_top(metrics_of(d["box"])["top"])
                           if d else float("nan"))
    write_csv(outdir / "expect.csv", rows,
              ["name", "x", "y", "yaw", "blue_right", "geo_e", "geo_area",
               "geo_bottom", "geo_top", "geo_yest", "expect_enter",
               "m_conf", "m_e", "m_area", "m_yest"])
    print("\n===== 喂图测试位姿（喂给板子前先看这里）=====")
    print("  name               y    yaw  blueR  geo e   area   top   yest enter | 128模型 conf")
    for r in rows:
        print(f"  {r['name']:18s} {r['y']:4.0f} {r['yaw']:+5.0f} {r['blue_right']:5d} "
              f"{r['geo_e']:+6.2f} {r['geo_area']:5.2f} {r['geo_top']:5.2f} "
              f"{r['geo_yest']:5.0f} {r['expect_enter']:5d} | "
              + (f"{r.get('m_conf', 0):.2f} {r.get('m_e', float('nan')):+.2f} "
                 f"{r.get('m_area', 0):.2f} {r.get('m_yest', float('nan')):.0f}"
                 if use_model else ""))
    print(f"\n[jpg] {outdir}")
    return rows


# ---------------------------------------------------------------- 决策状态机仿真
# 把 zone2_nav.ino 里 decide()/applyDecision() 的那套数学**逐行复刻**到 PC 上，
# 用几何真值（不是模型）跑一条完整接近轨迹，回答"这几个阈值到底会让车在什么位置
# 停、用多少次决策、多少秒"。
# ⚠ 这是**推算**：依赖 SPEED_MM_S_AT_ARG100 / YAW_DEG_S_AT_ARG100 两个未标定常数，
#   以及"L/R 是原地转、F 沿当前车头直行"的运动学假设。
FW = dict(
    cycle_ms=2634.0,          # 实测决策周期
    step_far=250.0, step_near=120.0,
    speed_at_arg100=600.0,    # 推算
    yaw_at_arg100=90.0,       # 推算
    arg_min=12, arg_max=55,
    dead_on=0.30, dead_off=0.15,
    turn_arg=30, gain=30.0, turn_min_deg=2.0,
    turn_max_far=12.0, turn_max_near=8.0,
    enter_y=950.0, enter_btm=0.95, enter_area=0.18, enter_e=0.30,
    near_y=700.0, confirm_ms=2000.0,
)


def fw_speed_for_budget(budget_mm, cycle_ms):
    """复刻固件 speedForBudget()。"""
    want = budget_mm * 1000.0 / cycle_ms
    a = want * 100.0 / FW["speed_at_arg100"]
    if a >= FW["arg_min"]:
        return min(a, FW["arg_max"]), 1.0
    return float(FW["arg_min"]), max(0.05, a / FW["arg_min"])


def simulate(x0=750.0, y0=275.0, yaw0=0.0, blue_right=True, verbose=True,
             max_steps=30, pitch=None):
    """跑一条接近轨迹，返回 dict（决策序列、是否进入、进入位置/时间）。"""
    pitch = GEOM["pitch"] if pitch is None else pitch
    x, y, yaw = x0, y0, yaw0
    t = 0.0
    latch = False
    enter_t0 = None
    stopping = False        # 固件里一旦进入判定成立就**当帧立刻发 S**，不再移动
    log = []
    for k in range(max_steps):
        # --- 观测（几何真值，只取投影度量，不渲染图）---
        _, geo = render_pose(x, y, GEOM["height"], pitch, yaw,
                             red_left=blue_right, want_img=False)
        if 0 in geo:
            m = metrics_of(geo[0]["box"])
            top = m["top"]
        else:
            m, top = None, None
        if m is None:
            e = area = btm = float("nan")
            yest = -1e6
            has = False
        else:
            e, area, btm = m["e"], m["area"], m["bottom"]
            yest = est_y_from_top(top, pitch=pitch)
            has = True

        # --- 复刻 decide() ---
        near = yest >= FW["near_y"]
        fwd_arg, duty = fw_speed_for_budget(
            FW["step_near"] if near else FW["step_far"], FW["cycle_ms"])
        fwd_arg = int(round(fwd_arg))
        turn_cmd, turn_ms = 0, 0
        if has and not stopping:
            ae = abs(e)
            if not latch and ae > FW["dead_on"]:
                latch = True
            if latch and ae < FW["dead_off"]:
                latch = False
            if latch:
                deg = FW["gain"] * (ae - FW["dead_off"])
                deg = max(FW["turn_min_deg"],
                          min(deg, FW["turn_max_near"] if near else FW["turn_max_far"]))
                rate = FW["yaw_at_arg100"] * FW["turn_arg"] / 100.0
                turn_ms = int(max(150, min(deg / rate * 1000.0, 0.6 * FW["cycle_ms"])))
                turn_cmd = 1 if e < 0 else 2
        run_ms = int(min(1.0, duty) * (FW["cycle_ms"] - turn_ms))

        # --- 复刻进入判定 ---
        cond = has and (yest >= FW["enter_y"]) and (btm >= FW["enter_btm"]) and \
            (area >= FW["enter_area"]) and (abs(e) <= FW["enter_e"])
        if cond and enter_t0 is None:
            enter_t0 = t
            stopping = True           # ★ 当帧就停车（和固件一致）
        if not cond and enter_t0 is not None and (t - enter_t0) < FW["confirm_ms"]:
            enter_t0 = None
        stopped_ok = enter_t0 is not None and (t - enter_t0) >= FW["confirm_ms"]

        log.append(dict(k=k, t=t, x=x, y=y, yaw=yaw, e=e, area=area, btm=btm,
                        yest=yest, near=near, turn=turn_cmd, turn_ms=turn_ms,
                        fwd=fwd_arg, run_ms=run_ms, enter=cond,
                        stop=stopped_ok))

        if stopped_ok:
            break
        if stopping:
            t += FW["cycle_ms"]
            continue

        # --- 复刻运动（L/R = 原地转，F = 沿车头直行；无航向闭环，不模拟打滑）---
        if turn_ms > 0 and turn_cmd in (1, 2):
            rate = FW["yaw_at_arg100"] * FW["turn_arg"] / 100.0      # °/s
            s = 1.0 if turn_cmd == 2 else -1.0
            yaw += s * rate * (turn_ms / 1000.0)
        d = (FW["speed_at_arg100"] * fwd_arg / 100.0) * (run_ms / 1000.0)
        x += d * math.sin(math.radians(yaw))
        y += d * math.cos(math.radians(yaw))
        t += FW["cycle_ms"]

    if verbose:
        print("\n  k   t(s)   y(mm) x(mm) yaw° |      e  area  btm   yest | turn    fwd  enter stop")
        for r in log:
            print(f"  {r['k']:2d} {r['t']/1000:5.2f} {r['y']:6.0f} {r['x']:5.0f} "
                  f"{r['yaw']:+5.1f} | {r['e']:+6.2f} {r['area']:5.2f} {r['btm']:4.2f} "
                  f"{r['yest']:6.0f} | {['-','L','R'][r['turn']]}/{r['turn_ms']:3d}ms "
                  f"{r['fwd']:3d}  {int(r['enter'])}    {int(r['stop'])}")
    return dict(log=log, entered=bool(log and log[-1]["stop"]),
                y_final=log[-1]["y"], x_final=log[-1]["x"],
                yaw_final=log[-1]["yaw"], steps=len(log),
                t_final=log[-1]["t"])


# ---------------------------------------------------------------- 曲线
def make_plots(main_rows, pitch_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam in ("Microsoft YaHei", "SimHei", "Microsoft JhengHei", "FangSong"):
        try:
            matplotlib.rcParams["font.sans-serif"] = [fam]
            matplotlib.rcParams["axes.unicode_minus"] = False
            break
        except Exception:
            continue

    yaws = sorted({r["yaw"] for r in main_rows})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    for ax, key, gkey, title, ylab in (
            (axes[0][0], "m_area", "geo_area", "蓝区框面积占画面比例 vs 纵向位置", "area"),
            (axes[0][1], "m_bottom", "geo_bottom", "蓝区框底边 / 画面高 vs 纵向位置", "bottom"),
    ):
        for a in yaws:
            rs = sorted((r for r in main_rows if r["yaw"] == a), key=lambda r: r["y"])
            ys = [r["y"] for r in rs]
            col = plt.cm.coolwarm((a + 15) / 30)
            ax.plot(ys, [r[gkey] for r in rs], "-", lw=1.2, color=col, alpha=0.6)
            if key in rs[0]:
                ax.plot(ys, [r[key] for r in rs], "o--", ms=2.5, lw=0.9, color=col,
                        label=f"yaw {int(a):+d}°")
        ax.set_xlabel("y (mm)"); ax.set_ylabel(ylab)
        ax.set_title(title + "\n实线=几何真值, 虚线+点=128 模型", fontsize=9)
        ax.grid(alpha=.3)
    axes[0][1].legend(fontsize=7, ncol=2)

    ax = axes[1][0]
    for y in (275, 425, 725, 1025, 1175):
        rs = sorted((r for r in main_rows if r["y"] == y), key=lambda r: r["yaw"])
        if not rs:
            continue
        ax.plot([r["yaw"] for r in rs], [r["geo_e"] for r in rs], "-", lw=1.4,
                label=f"y={y} geo")
        if "m_e" in rs[0]:
            ax.plot([r["yaw"] for r in rs], [r["m_e"] for r in rs], "o--", ms=3, lw=1.0)
    ax.set_xlabel("yaw (°)"); ax.set_ylabel("e = (cx-W/2)/(W/2)")
    ax.set_title("横向偏差 e vs 偏航角（实线=几何, 虚线+点=模型）", fontsize=9)
    ax.grid(alpha=.3); ax.legend(fontsize=7)

    ax = axes[1][1]
    rs = [r for r in sorted((r for r in main_rows if r["yaw"] == 0.0),
                            key=lambda r: r["y"]) if "geo_yest" in r]
    ax.plot([r["y"] for r in rs], [r["geo_yest"] for r in rs], "-o", ms=3, lw=1.4,
            label="几何反推 y_est")
    rs2 = [r for r in rs if "m_yest" in r]
    if rs2:
        ax.plot([r["y"] for r in rs2], [r["m_yest"] for r in rs2], "s--", ms=3, lw=1.0,
                label="128 模型反推 y_est")
    ax.plot([275, 1400], [275, 1400], "k:", lw=0.8, label="理想 y_est = y")
    ax.axhline(950, color="r", ls="--", lw=1.0, label="ENTER_Y=950 mm")
    ax.set_xlim(200, 1450)
    ax.set_ylim(200, 1450)
    ax.set_xlabel("真实 y (mm)"); ax.set_ylabel("反推 y_est (mm)")
    ax.set_title("由蓝区框顶边反推自车位置（检验可标定性）", fontsize=9)
    ax.grid(alpha=.3); ax.legend(fontsize=7)

    fig.suptitle("区域二 接近过程量化（合成数据；128 模型 = 板端 int8 128 的浮点等价物）")
    fig.tight_layout()
    p = OUTDIR / "approach_curves.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)

    # ---- 第二张图：俯角敏感性 ----
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.4))
    pitches = sorted({r["pitch"] for r in pitch_rows})
    for p_ in pitches:
        rs = [r for r in sorted((r for r in pitch_rows if r["pitch"] == p_),
                                key=lambda r: r["y"]) if "geo_top" in r]
        xs = [r["y"] for r in rs]
        ax2[0].plot(xs, [r["geo_top"] for r in rs], "-o", ms=3, lw=1.2,
                    label=f"pitch {p_:.0f}°")
        ax2[1].plot(xs, [r["geo_yest_20"] for r in rs], "-o", ms=3, lw=1.2,
                    label=f"真实 {p_:.0f}°")
    ax2[0].set_title("顶边比例 vs y（俯角越界 → 顶边整体平移）", fontsize=9)
    ax2[0].set_xlabel("y (mm)"); ax2[0].set_ylabel("top"); ax2[0].grid(alpha=.3)
    ax2[0].legend(fontsize=7)
    ax2[1].plot([275, 1400], [275, 1400], "k:", lw=0.8)
    ax2[1].axhline(950, color="r", ls="--", lw=1.0)
    ax2[1].set_title("若仍按 20° 反推：俯角错了 y_est 会偏多少", fontsize=9)
    ax2[1].set_xlabel("真实 y (mm)"); ax2[1].set_ylabel("按 20° 反推的 y_est")
    ax2[1].grid(alpha=.3); ax2[1].legend(fontsize=7)
    fig2.tight_layout()
    p2 = OUTDIR / "pitch_sensitivity.png"
    fig2.savefig(p2, dpi=130)
    plt.close(fig2)
    return p, p2



# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="区域二接近过程量化 / 阈值标定的数据来源")
    ap.add_argument("cmd", nargs="?", default="sweep",
                    choices=["sweep", "plot", "emit", "sim"])
    ap.add_argument("--no-model", action="store_true", help="只算几何真值")
    ap.add_argument("--model", default=str(ROOT / "runs" / "zone2_i128" / "weights" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=128, help="必须和板端模型输入一致")
    ap.add_argument("--pitch", type=float, default=None, help="覆盖俯角（默认 20°）")
    args = ap.parse_args(argv)

    if args.pitch is not None:
        GEOM["pitch"] = args.pitch

    OUTDIR.mkdir(parents=True, exist_ok=True)
    use_model = not args.no_model

    if args.cmd == "plot":
        rows = _load_main_csv()
        prot = _load_pitch_csv()
        print(f"[plot] {make_plots(rows, prot)}")
        return 0

    if use_model:
        load_model(Path(args.model), args.imgsz)
        print(f"[model] {args.model}  imgsz={args.imgsz}")

    if args.cmd == "emit":
        print(f"[emit] 相机 h={GEOM['height']:.0f} mm pitch={GEOM['pitch']:.0f}°")
        emit_feed(use_model, Path(args.model), args.imgsz)
        return 0

    if args.cmd == "sim":
        print(f"[sim] 复刻固件决策状态机（推算：speed={FW['speed_at_arg100']:.0f}mm/s@arg100, "
              f"yaw={FW['yaw_at_arg100']:.0f}°/s@arg100, cycle={FW['cycle_ms']:.0f}ms）")
        res = {}
        for name, x0, y0, yaw0, br in (("蓝在右 正对", 750.0, 275.0, 0.0, True),
                                       ("蓝在左 正对", 750.0, 275.0, 0.0, False),
                                       ("蓝在右 偏 +10°", 750.0, 275.0, 10.0, True),
                                       ("蓝在右 偏 -10°", 750.0, 275.0, -10.0, True)):
            print(f"\n===== {name} =====")
            res[name] = simulate(x0, y0, yaw0, br)
            r = res[name]
            print(f"  → {'进入成功' if r['entered'] else '未进入'}："
                  f"{r['steps']} 次决策 / {r['t_final']/1000:.1f} s，"
                  f"停在 y={r['y_final']:.0f} mm, x={r['x_final']:.0f} mm, "
                  f"yaw={r['yaw_final']:+.1f}°")
        return 0

    print(f"[sweep] 相机 h={GEOM['height']:.0f} mm pitch={GEOM['pitch']:.0f}° "
          f"fov={GEOM['fov']:.0f}°  起点 y={START_Y:.0f} mm")
    print(f"[sweep] 训练位姿分布：{TRAIN_POSE_NOTE}  → y>315 mm 属分布外")

    main_rows = sweep_main(use_model, Path(args.model), args.imgsz,
                           red_left=BLUE_ON_RIGHT)
    write_csv(OUTDIR / "approach_sweep.csv", main_rows,
              ["y", "yaw", "geo_e", "geo_area", "geo_bottom", "geo_top", "geo_yest",
               "geo_vis", "m_conf", "m_e", "m_area", "m_bottom", "m_top", "m_yest"])

    pitch_rows = sweep_pitch(use_model, Path(args.model), args.imgsz)
    write_csv(OUTDIR / "pitch_sens.csv", pitch_rows,
              ["pitch", "y", "geo_area", "geo_bottom", "geo_top", "geo_yest",
               "geo_yest_20", "m_area", "m_bottom", "m_conf"])

    inside_rows = sweep_inside(use_model, Path(args.model), args.imgsz)
    write_csv(OUTDIR / "inside_blue.csv", inside_rows,
              ["y", "x", "geo_area", "geo_bottom", "geo_top", "geo_yest", "geo_e",
               "m_conf", "m_area", "m_bottom", "m_top", "m_yest", "m_e"])

    sym_rows = sweep_symmetry(use_model, Path(args.model), args.imgsz)
    write_csv(OUTDIR / "symmetry.csv", sym_rows,
              ["blue_left", "y", "yaw", "geo_e", "geo_area", "geo_bottom"])

    md = ["# 接近过程量化 · 自动生成的表", "",
          (f"相机（合成假设）：h={GEOM['height']:.0f} mm, pitch={GEOM['pitch']:.0f}°, "
           f"fov_h={GEOM['fov']:.0f}°，采集 {SRC_W}×{SRC_H}，JPEG q{JPEG_Q}。"),
          (f"模型：`{Path(args.model).name}` imgsz={args.imgsz}"
           f"（板端 `weights\\zone2_int8_tflm_128.tflite` 的浮点等价物）。"),
          f"训练位姿分布：{TRAIN_POSE_NOTE}（所以 y>315 mm 是分布外）。", "",
          md_table_main(main_rows), "", md_table_pitch(pitch_rows), "",
          md_table_inside(inside_rows), ""]
    (OUTDIR / "report_tables.md").write_text("\n".join(md), encoding="utf-8")
    (OUTDIR / "sweep_meta.json").write_text(json.dumps({
        "cam": GEOM, "src": [SRC_W, SRC_H], "jpeg_q": JPEG_Q,
        "train_pose": TRAIN_POSE_NOTE,
        "model": str(args.model), "imgsz": args.imgsz,
        "rows_main": len(main_rows), "rows_pitch": len(pitch_rows),
        "rows_inside": len(inside_rows),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 控制台摘要：直接看出"拐点"在哪 ----
    print("\n===== 主扫描摘要（yaw=0）=====")
    print("   y(mm) area  bottom   top     e  | m_conf m_area m_bottom m_top   y_est  m_yest")
    for r in sorted((r for r in main_rows if r["yaw"] == 0.0), key=lambda r: r["y"]):
        if "m_conf" in r:
            print(f"  {r['y']:5d} {r['geo_area']:.3f} {r['geo_bottom']:.3f} "
                  f"{r['geo_top']:.3f} {r['geo_e']:+.2f} | {r['m_conf']:.3f} "
                  f"{r['m_area']:.3f}  {r['m_bottom']:.3f}  {r['m_top']:.3f} "
                  f"{r['geo_yest']:7.0f} {r['m_yest']:7.0f}")
        else:
            print(f"  {r['y']:5d} {r['geo_area']:.3f} {r['geo_bottom']:.3f} "
                  f"{r['geo_top']:.3f} {r['geo_e']:+.2f} |")

    print("\n===== 面积占比 / 底边比例 / 顶边比例 随 y（几何真值，按 yaw 列）=====")
    print("   y(mm) " + "".join(f"{int(a):+15d}°" for a in SWEEP_YAWS))
    for y in SWEEP_YS[::2]:
        rs = {r["yaw"]: r for r in main_rows if r["y"] == y}
        print(f"  {y:5d} " + "".join(
            f"{rs[a]['geo_area']:5.2f}/{rs[a]['geo_bottom']:.2f}/{rs[a]['geo_top']:.2f}"
            if a in rs else " " * 15 for a in SWEEP_YAWS))

    print("\n===== e vs yaw（几何真值）=====")
    print("   y(mm) " + "".join(f"{int(a):+6d}°" for a in SWEEP_YAWS))
    for y in SWEEP_YS[::2]:
        rs = {r["yaw"]: r for r in main_rows if r["y"] == y}
        print(f"  {y:5d} " + "".join(f"{rs[a]['geo_e']:+7.2f}" if a in rs else "      -"
                                     for a in SWEEP_YAWS))

    print("\n===== 俯角敏感性（yaw=0, x=750）：area/bottom/top/y_est(真)/y_est(按20°) =====")
    pys = sorted({r["y"] for r in pitch_rows})
    print("   pitch " + "".join(f"{y:>16d}" for y in pys))
    for p in sorted({r["pitch"] for r in pitch_rows}):
        rs = {r["y"]: r for r in pitch_rows if r["pitch"] == p}
        print(f"  {p:5.0f}° " + "".join(
            (f"{rs[y]['geo_area']:.2f}/{rs[y]['geo_bottom']:.2f}/{rs[y]['geo_top']:.2f}/"
             f"{rs[y]['geo_yest']:.0f}/{rs[y]['geo_yest_20']:.0f}").rjust(16)
            if y in rs else " " * 16 for y in pys))

    print("\n===== 已在蓝区内部（yaw=0）：geo[x] / model[x] =====")
    ixs = sorted({r["x"] for r in inside_rows})
    print("   y(mm)  " + "".join(f"x={x:>6.0f} geo area/btm/e/yest | model" .rjust(0)
                                 for x in ixs[:1]))
    for y in sorted({r["y"] for r in inside_rows}):
        for x in ixs:
            r = next((t for t in inside_rows if t["y"] == y and t["x"] == x), None)
            if not r:
                continue
            s = (f"  {y:5d} x={x:6.0f}  geo {r['geo_area']:.2f}/{r['geo_bottom']:.2f}/"
                 f"{r['geo_e']:+.2f}/{r['geo_yest']:6.0f}")
            if "m_area" in r:
                s += (f"   m {r['m_conf']:.2f} {r['m_area']:.2f}/{r['m_bottom']:.2f}/"
                      f"{r['m_e']:+.2f}/{r['m_yest']:6.0f}")
            print(s)



    print(f"\n[save] {OUTDIR}")
    if use_model:
        print(f"[plot] {make_plots(main_rows, pitch_rows)}")
    return 0


def _load_main_csv():
    p = OUTDIR / "approach_sweep.csv"
    rows = []
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = {"y": int(r["y"]), "yaw": float(r["yaw"])}
            for k in ("geo_e", "geo_area", "geo_bottom", "geo_top", "geo_yest",
                      "geo_vis", "m_conf", "m_e", "m_area", "m_bottom",
                      "m_top", "m_yest"):
                if k in r and r[k] != "":
                    d[k] = float(r[k])
            rows.append(d)
    return rows


def _load_pitch_csv():
    p = OUTDIR / "pitch_sens.csv"
    rows = []
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = {"pitch": float(r["pitch"]), "y": int(r["y"])}
            for k in ("geo_area", "geo_bottom", "geo_top", "geo_yest",
                      "geo_yest_20", "m_area", "m_bottom", "m_conf"):
                if k in r and r[k] != "":
                    d[k] = float(r[k])
            rows.append(d)
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
