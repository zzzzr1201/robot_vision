#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sim_zone2_closedloop.py —— 按真实场地几何闭环仿真「区域二」决策

三件东西拼起来：
  1. 世界模型：车按上一拍决策发出的指令真的移动（速度/转速用固件的推算常量）
  2. 投影几何：给定车位姿，把 750×750 色垫按针孔相机（H=250, pitch, FOV 65°）投影到
     320×240，含「近平面裁剪」（车压上垫子时近边跑到相机身后，裁掉）
  3. 决策规则：直接 import pc/decision_state_sim.py（固件决策的 Python 复刻）

不依赖板子、模型、Blender、numpy、cv2。

用法：
    python pc/sim_zone2_closedloop.py                     # 蓝区在右，pitch=20
    python pc/sim_zone2_closedloop.py --blue left         # 蓝区在左
    python pc/sim_zone2_closedloop.py --pitch 25 --trace  # 打印每步
    python pc/sim_zone2_closedloop.py --sweep             # pitch 20/25/30 一起对比
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_state_sim as dss  # noqa: E402

# ---------------------------------------------------------------------------
# 场地几何（docs/区域二_方案_v1.md、多视角重训报告.md）
# ---------------------------------------------------------------------------
FIELD = 1500.0          # 场地 1500×1500
ENTRY_Y = 750.0         # 白入口区 y∈[0,750]
PAD_SIDE = 750.0        # 每块色垫 750×750
START_Y = 75.0          # 距入口边 75 mm
START_X = FIELD / 2.0   # 入口区中央
CAM_FRONT_OFFSET = 200.0   # 相机装在车头：车心 +200（车体 400×400 的半长）
CAR_SIZE = 400.0

W_IMG, H_IMG = 320, 240
FOV_H_DEG = 65.0
F_PX = (W_IMG / 2.0) / math.tan(math.radians(FOV_H_DEG / 2.0))   # ≈251.1

D2R = math.pi / 180.0
PAD_FAR_Y = 1500.0


def est_y(top: float, pitch_deg: float, height: float = 250.0) -> float:
    """固件 estYFromTop 的等价实现，但 pitch 可显式给。

    注意：固件里 CAM_PITCH_DEG 写死 20°。本仿真让投影用「真实俯角」、
    反推用「固件里的俯角」，两者不一致时正是标定错误的后果。
    """
    k = (H_IMG / W_IMG) * 2.0 * math.tan(math.radians(FOV_H_DEG / 2.0))
    u = (top - 0.5) * k
    theta = math.degrees(math.atan(u)) + pitch_deg
    if theta <= 0.05:
        return -1.0e6
    return PAD_FAR_Y - height / math.tan(math.radians(theta))


# ---------------------------------------------------------------------------
# 投影：世界点 → 像素（含 pitch、yaw、近平面裁剪）
# ---------------------------------------------------------------------------
def to_cam_plane(X: float, Y: float, cam: tuple[float, float, float]) -> tuple[float, float]:
    """世界 (X,Y) → 相机水平系 (fx 右, fy 前)。cam=(cx, cy, yaw_deg)。"""
    cx, cy, yaw = cam
    yaw = yaw * D2R
    dx, dy = X - cx, Y - cy
    fx = dx * math.cos(yaw) - dy * math.sin(yaw)
    fy = dx * math.sin(yaw) + dy * math.cos(yaw)
    return fx, fy


def clip_near(poly: list[tuple[float, float]], fy_min: float) -> list[tuple[float, float]]:
    """Sutherland–Hodgman，只保留 fy >= fy_min（相机前方）的部分。"""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        fa = a[1] - fy_min
        fb = b[1] - fy_min
        if fa >= 0.0:
            out.append(a)
        if (fa >= 0.0) != (fb >= 0.0) and abs(fb - fa) > 1e-9:
            t = fa / (fa - fb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def project_poly(poly: list[tuple[float, float]], pitch_deg: float, height: float) -> list[tuple[float, float]]:
    """相机水平系 → 像素（含 pitch 与高度）。"""
    p = pitch_deg * D2R
    cos_p, sin_p = math.cos(p), math.sin(p)
    pts = []
    for fx, fy in poly:
        depth = fy * cos_p + height * sin_p
        if depth <= 1e-3:
            continue
        ycam = -fy * sin_p + height * cos_p
        px = W_IMG / 2.0 + F_PX * fx / depth
        py = H_IMG / 2.0 + F_PX * ycam / depth
        pts.append((px, py))
    return pts


def observe(pose: tuple[float, float, float], blue: str, pitch_deg: float,
            height: float = 250.0, conf: float = 0.90,
            est_pitch: float | None = None,
            cam_offset: float = CAM_FRONT_OFFSET) -> dict | None:
    """给定位姿，返回固件口径的观测量；看不见蓝垫返回 None。

    pitch_deg = 相机真实俯角（用于投影）
    est_pitch = 固件以为的俯角（用于反推 yest），默认取固件常量
    """
    cx, cy, yaw = pose
    cam = (cx + cam_offset * math.sin(yaw * D2R),
           cy + cam_offset * math.cos(yaw * D2R), yaw)
    x0, x1 = (PAD_SIDE, FIELD) if blue == "right" else (0.0, PAD_SIDE)
    y0, y1 = ENTRY_Y, FIELD
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    cam_plane = [to_cam_plane(X, Y, cam) for X, Y in corners]

    # 近平面：depth = fy*cos p + h*sin p > eps  →  fy > (eps - h sin p)/cos p
    p = pitch_deg * D2R
    fy_min = (1.0 - height * math.sin(p)) / math.cos(p)

    poly = clip_near(cam_plane, fy_min)
    if len(poly) < 3:
        return None

    pts = project_poly(poly, pitch_deg, height)
    if len(pts) < 3:
        return None

    xs = [q[0] for q in pts]
    ys = [q[1] for q in pts]
    left = max(0.0, min(1.0, min(xs) / W_IMG))
    right = max(0.0, min(1.0, max(xs) / W_IMG))
    top = max(0.0, min(1.0, min(ys) / H_IMG))
    btm = max(0.0, min(1.0, max(ys) / H_IMG))

    if right - left <= 1e-3 or btm - top <= 1e-3:
        return None

    center_x = (left + right) / 2.0
    e = (center_x - 0.5) * 2.0
    area = (right - left) * (btm - top)          # 与固件一致：bbox 面积比
    est_p = est_pitch if est_pitch is not None else dss.CAM_PITCH_DEG
    yest = est_y(top, est_p)

    return {"conf": conf, "e": e, "area": area, "btm": btm, "top": top,
            "yest": yest, "left": left, "right": right, "pts": pts}


# ---------------------------------------------------------------------------
# 闭环：仿真的决策 → 世界的位姿
# ---------------------------------------------------------------------------
def run(blue: str, pitch_deg: float, trace: bool = False, max_steps: int = 40,
        verbose: bool = True, est_pitch: float | None = None) -> dict:
    sim = dss.NavSim(infer_ms=2300)
    x, y, yaw = START_X, START_Y, 0.0
    rows = []

    for _ in range(max_steps):
        if sim.finished:
            break
        obs_pose = (x, y, yaw)
        obs = observe(obs_pose, blue, pitch_deg, est_pitch=est_pitch)
        sim.step(obs)
        if not sim.trace:
            break
        last = sim.trace[-1]

        # 世界模型：先转向段，再直行段（与固件 seg[0]/seg[1] 顺序一致）
        turn_ms = last["turn_ms"]
        run_ms = last["run_ms"]
        act = last["act"]

        if turn_ms > 0:
            rate = dss.YAW_DEG_S_AT_ARG100 * (dss.TURN_ARG / 100.0)
            deg = rate * turn_ms / 1000.0
            yaw += -deg if act == "L" else deg

        if run_ms > 0 and obs is not None:
            near = obs["yest"] >= dss.NEAR_Y_MM
            fwd_arg, duty = dss.speed_for_budget(
                dss.STEP_MM_NEAR if near else dss.STEP_MM_FAR, sim.cycle_ms)
            speed = dss.SPEED_MM_S_AT_ARG100 * (fwd_arg / 100.0) * duty
            dist = speed * run_ms / 1000.0
            x += dist * math.sin(yaw * D2R)
            y += dist * math.cos(yaw * D2R)

        rows.append({
            "t_ms": last["now"], "photo": last["photo"], "state": last["state"],
            "act": act, "turn_ms": turn_ms, "run_ms": run_ms,
            "x": x, "y": y, "yaw": yaw,
            "ox": obs_pose[0], "oy": obs_pose[1], "oyaw": obs_pose[2],
            "cx": obs_pose[0] + CAM_FRONT_OFFSET * math.sin(obs_pose[2] * D2R),
            "cy": obs_pose[1] + CAM_FRONT_OFFSET * math.cos(obs_pose[2] * D2R),
            "cyaw": obs_pose[2],
            "obs": obs,
            "yest": last["yest"], "e": last["e"],
        })

    def pad_coverage(px: float, py: float) -> float:
        """车体 400×400 的投影落在蓝垫内的比例。"""
        gx0, gx1 = (PAD_SIDE, FIELD) if blue == "right" else (0.0, PAD_SIDE)
        gy0, gy1 = ENTRY_Y, FIELD
        oxl = max(0.0, min(px + CAR_SIZE / 2, gx1) - max(px - CAR_SIZE / 2, gx0))
        oyl = max(0.0, min(py + CAR_SIZE / 2, gy1) - max(py - CAR_SIZE / 2, gy0))
        return oxl * oyl / (CAR_SIZE * CAR_SIZE)

    result = {
        "blue": blue, "pitch": pitch_deg,
        "state": sim.state, "finished": sim.finished,
        "total_ms": sim.now, "photos": sim.photo,
        "x": x, "y": y, "yaw": yaw,
        "events": sim.events, "rows": rows,
        "coverage": pad_coverage(x, y),
    }

    if verbose:
        print(f"\n=== 蓝区在{'右' if blue == 'right' else '左'}  pitch={pitch_deg}° ===")
        print(f"{'t_ms':>7} {'#':>3} {'act':>3} {'turn':>5} {'run':>5} "
              f"{'top':>5} {'btm':>5} {'area':>5} {'e':>6} {'yest':>7} {'x':>6} {'y':>6} {'yaw':>5}")
        for r in rows:
            o = r["obs"]
            if o:
                print(f"{r['t_ms']:7d} {r['photo']:3d} {r['act']:>3} {r['turn_ms']:5d} "
                      f"{r['run_ms']:5d} {o['top']:5.2f} {o['btm']:5.2f} {o['area']:5.2f} "
                      f"{o['e']:+6.2f} {r['yest']:+7.0f} {r['x']:6.0f} {r['y']:6.0f} {r['yaw']:+5.1f}")
            else:
                print(f"{r['t_ms']:7d} {r['photo']:3d} {r['act']:>3} {r['turn_ms']:5d} "
                      f"{r['run_ms']:5d} {'-':>5} {'-':>5} {'-':>5} {'-':>6} "
                      f"{r['yest']:+7.0f} {r['x']:6.0f} {r['y']:6.0f} {r['yaw']:+5.1f}")

        print("--- 事件 ---")
        for ev in sim.events:
            print("  ", ev)
        print(f"--- 终态 {sim.state}  总时长 {sim.now/1000:.1f}s  "
              f"照片 {sim.photo} 张  末位置 x={x:.0f} y={y:.0f} yaw={yaw:+.1f} ---")

    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", choices=["right", "left"], default="right")
    ap.add_argument("--pitch", type=float, default=20.0)
    ap.add_argument("--est-pitch", type=float, default=None,
                    help="固件以为的俯角（默认取固件常量 20）")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    if args.sweep:
        print(f"{'真实俯角':>8} {'终态':>6} {'总时长':>8} {'照片':>4} {'停车y':>7} {'覆盖率':>7} {'触发yest':>9}")
        for real_pitch in (20.0, 22.0, 25.0, 28.0, 30.0):
            r = run(args.blue, real_pitch, verbose=False, est_pitch=args.est_pitch)
            trig = ""
            for ev in r["events"]:
                if "进入判定成立" in str(ev):
                    trig = str(ev)
            print(f"{real_pitch:8.1f} {r['state']:>6} {r['total_ms']/1000:7.1f}s "
                  f"{r['photos']:4d} {r['y']:7.0f} {r['coverage']*100:6.1f}% {trig}")
        return 0

    run(args.blue, args.pitch, trace=args.trace, est_pitch=args.est_pitch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
