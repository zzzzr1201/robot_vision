#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_fake_evidence.py —— 手造一份"假证据"，专门用来验收 pc\\replay_evidence.py。

为什么需要它
------------
replay_evidence.py 的输入是板子 LittleFS 里的证据（run_*.jsonl + frames\\f*.jpg），
没有真机导出目录时就没法验收。这个脚本按**固件实际写出的字段**造一份等价数据，
格式逐字对齐 esp32\\zone2_nav\\zone2_nav.ino：

    run_*.jsonl   snprintf(json, ...)  第 1467~1478 行
                  {"t":,"f":,"n":,"cls":,"conf":,"box":[],"e":,"area":,"top":,
                   "btm":,"yest":,"cmd":,"arg":,"enter":,"stop":,"inf":,"ims":}
                  没检出蓝区时 yest = -1000000（decide() 里 d.yEst = -1.0e6f），
                  e/area/top/btm 都是 0（这几个量只由蓝框算）。
    cmd_*.jsonl   drainCmdEvidence()  第 899 行
                  {"t":<ms>,"line":"$CMD,<seq>,<NAME>,<arg>"}  10 Hz
    meta_*.json    evidenceOpen()  第 925 行
    frames/f%05d.jpg  evidenceFrame()，每 SAVE_EVERY_FRAMES(=5) 帧一张，320x240

yest 不是随手编的：按固件 estYFromTop(topRatio,...) 的原公式算
    k = (h/w)*2*tan(FOV_H/2)；theta = atan((top-0.5)*k)+PITCH；yest = 1500 - 250/tan(theta)
（CAM_HEIGHT_MM=250，CAM_PITCH_DEG=20，CAM_FOV_H_DEG=65，PAD_FAR_Y_MM=1500）
所以造出来的 top / yest / 进入判定三者是**自洽**的，replay 里看到的数字经得起核对。

造的场景（刻意覆盖 replay 的每条分支）
--------------------------------------
* 第 1~4 帧 n=0（空场）           → 覆盖"无检测帧"
* 第 5~6 帧只有红区（cls=1）      → 覆盖类别分布的第二类 + 红框绘制（f=5 有落盘帧）
* 第 7 帧又空了一帧（红区闪一下就没了，真机常见）
* 第 8~11 帧蓝区偏右 e≈+0.6       → R 转向段（决策级会切成 R）
* 第 12~17 帧对准中线、远段直行   → F 段，arg 逐级变化（覆盖"决策级切换次数"）
* 第 18~22 帧末段压低放大         → arg 托底 12
* 第 23 帧进入判定成立（top=0.585 → yest≈955）→ 第 24 帧 btm 抖到 0.938 掉回 → enter 1→0
  （覆盖"进入判定中断 → 重新计时"）
* 第 25 帧重新成立 → 第 28 帧 t 间隔 870ms×3=2.61s ≥ 2s → stop=1
* 之后 S 停车到底；第 40 帧故意丢检（n=0，有落盘帧）但 enter 仍为 1（固件 g_enterT0 已锁存）
* 帧图上按 box 坐标画红/蓝垫，一眼就能看出"框有没有画准"

用法
----
    .\\.venv\\Scripts\\python.exe tools\\make_fake_evidence.py            # 默认 runs\\fake_evidence
    .\\.venv\\Scripts\\python.exe tools\\make_fake_evidence.py --out <DIR> --clean
然后
    .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src runs\\fake_evidence
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys


def _setup_console() -> None:
    """管道/重定向时按 UTF-8 输出，跟 replay_evidence.py 一样（否则中文在 PS 里是乱码）。"""
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty():
                s.reconfigure(encoding="utf-8", errors="replace")
            else:
                s.reconfigure(errors="replace")
        except Exception:                       # noqa: BLE001
            pass


_setup_console()

# ---- 和固件一致的常量（改这里之前先看 .ino 有没有改）----
DT_MS = 870                 # 板端记录间隔 ≈ 875 ms（实测 126 条 / 110 s）
SAVE_EVERY_FRAMES = 5       # SAVE_EVERY_FRAMES
INFER_EVERY = 3             # INFER_EVERY_FRAMES=3
W, H = 320, 240             # 证据帧实际尺寸（runs\evidence_board\frames 实测就是 320x240）
STOP_CONFIRM_MS = 2000
YEST_NONE = -1000000        # decide() 里 d.yEst = -1.0e6f

CAM_HEIGHT_MM = 250.0
CAM_PITCH_DEG = 20.0
CAM_FOV_H_DEG = 65.0
PAD_FAR_Y_MM = 1500.0

CLS_BLUE, CLS_RED = 0, 1


def est_y_from_top(top_ratio: float) -> float:
    """固件 estYFromTop() 的 Python 版（同一个公式、同一组常数）。"""
    k = (float(H) / float(W)) * 2.0 * math.tan(0.5 * math.radians(CAM_FOV_H_DEG))
    u = (top_ratio - 0.5) * k
    theta = math.degrees(math.atan(u)) + CAM_PITCH_DEG
    if theta <= 0.05:
        return -1.0e6
    return PAD_FAR_Y_MM - CAM_HEIGHT_MM / math.tan(math.radians(theta))


def make_rec(cls: int, n: int, conf: float, e: float, area: float, top: float,
             btm: float, cmd: str, arg: int, enter: int, stop: int,
             box=None) -> dict:
    """按 (e, area, top, btm) 生成一条记录；box 由这几个量反推，保证自洽。"""
    if n > 0 and cls == CLS_BLUE and btm > top and area > 0:
        h_px = max(1.0, (btm - top) * H)
        w_px = max(4.0, min(float(W), area * W * H / h_px))
        x0 = (e + 1.0) * 0.5 * (W - w_px)
        x0 = max(0.0, min(float(W) - w_px, x0))
        bx = [x0, top * H, x0 + w_px, btm * H]
        yest = est_y_from_top(top)
    elif n > 0 and cls == CLS_RED:
        bx = box or [4.0, 150.0, 96.0, 236.0]
        yest = float(YEST_NONE)          # 红区不参与 yest（只有蓝框算）
        e, area, top, btm = 0.0, 0.0, 0.0, 0.0
    else:
        bx = [0.0, 0.0, 0.0, 0.0]
        yest = float(YEST_NONE)
        cls, n, conf, e, area, top, btm = -1, 0, 0.0, 0.0, 0.0, 0.0, 0.0
    return {"t": 0, "f": 0, "n": n, "cls": cls, "conf": conf, "box": bx,
            "e": e, "area": area, "top": top, "btm": btm, "yest": yest,
            "cmd": cmd, "arg": arg, "enter": enter, "stop": stop,
            "inf": 0, "ims": 0}


def build_records() -> list:
    """整轮 45 帧的决策表（写死，方便对着看；改场景直接改这里）。"""
    rows = []

    # ---- 1) 1~4 帧：空场，直行待命（arg=16）----
    for _ in range(4):
        rows.append(make_rec(-1, 0, 0.0, 0, 0, 0, 0, "F", 16, 0, 0))

    # ---- 2) 5~6 帧：只看见红区（cls=1），不参与导航，决策仍是直行 ----
    #       f=5 是 SAVE_EVERY_FRAMES 的整数倍 -> 有落盘帧，能验"红框画成红的"
    for i in range(2):
        rows.append(make_rec(CLS_RED, 1, 0.71 - 0.03 * i, 0, 0, 0, 0,
                             "F", 16, 0, 0, box=[4.0, 150.0, 96.0, 236.0]))

    # ---- 2b) 第 7 帧：红区又没了（真机这种一闪就消失很常见）----
    rows.append(make_rec(-1, 0, 0.0, 0, 0, 0, 0, "F", 16, 0, 0))

    # ---- 3) 8~11 帧：蓝区在右边，e 很大 → R 小步修正 ----
    turn = [(0.62, 0.055, 0.42, 0.70), (0.56, 0.060, 0.425, 0.71),
            (0.50, 0.065, 0.43, 0.72), (0.45, 0.070, 0.435, 0.73)]
    for i, (e, area, top, btm) in enumerate(turn):
        rows.append(make_rec(CLS_BLUE, 1, 0.83 + 0.01 * i, e, area, top, btm,
                             "R", 30, 0, 0))

    # ---- 4) 12~17 帧：转向后对准中线，远段直行（arg 逐级调小）----
    far = [(0.14, 0.085, 0.455, 0.74, 20), (0.09, 0.100, 0.470, 0.76, 24),
           (0.06, 0.115, 0.485, 0.78, 28), (0.05, 0.125, 0.500, 0.80, 24),
           (0.07, 0.135, 0.515, 0.82, 20), (0.06, 0.145, 0.530, 0.84, 18)]
    for e, area, top, btm, arg in far:
        rows.append(make_rec(CLS_BLUE, 1, 0.90, e, area, top, btm, "F", arg, 0, 0))

    # ---- 5) 18~24 帧：末段（蓝区压低放大），arg 托底 12 ----
    near = [(0.08, 0.160, 0.545, 0.860), (0.06, 0.168, 0.552, 0.885),
            (0.05, 0.175, 0.560, 0.905), (0.08, 0.180, 0.568, 0.920),
            (0.07, 0.182, 0.574, 0.932), (0.04, 0.185, 0.585, 0.958),   # f=23 进入成立
            (0.05, 0.190, 0.580, 0.938)]                               # f=24 btm 抖掉 → 中断
    for e, area, top, btm in near:
        rows.append(make_rec(CLS_BLUE, 1, 0.93, e, area, top, btm, "F", 12, 0, 0))

    # ---- 6) 25~28 帧：重新成立 → 满 2 s（第 28 帧 stop=1）----
    re_enter = [(0.04, 0.200, 0.588, 0.962), (0.05, 0.205, 0.590, 0.966),
                (0.04, 0.210, 0.592, 0.968), (0.03, 0.215, 0.594, 0.970)]
    for e, area, top, btm in re_enter:
        rows.append(make_rec(CLS_BLUE, 1, 0.94, e, area, top, btm, "F", 12, 0, 0))

    # ---- 7) 29~43 帧：停稳后整段 S；第 40 帧丢检（有落盘帧，enter 仍锁存为 1）----
    for f in range(29, 44):
        if f == 40:
            rows.append(make_rec(-1, 0, 0.0, 0, 0, 0, 0, "S", 0, 0, 0))
        else:
            rows.append(make_rec(CLS_BLUE, 1, 0.95, 0.02, 0.240, 0.617, 1.0,
                                 "S", 0, 0, 0))
    return rows


def finalize(rows: list) -> list:
    """补 t / f / inf / ims，并**按固件语义重算 enter 与 stop**。

    固件语义（第 1404~1438 行）：
      * cond 成立时置 g_enterT0（只在首次），stop = 已连续 ≥2 s；
      * enter 成立之后**蓝框整个消失**（丢检）时 cond 仍为真（走 `g_enterT0 != 0` 那条分支），
        所以"丢检"不会把 enter 清 0；
      * 只有"看得见蓝框但不满足条件"（且还没满 2 s）才会中断、重新计时。
    这里就是照这三条算，保证造出来的 enter/stop 序列真能发生。
    """
    enter_t0 = None
    t = 0
    for i, r in enumerate(rows):
        r["t"] = t
        r["f"] = i + 1
        cond = (r["n"] > 0 and r["cls"] == CLS_BLUE
                and r["yest"] >= 950.0 and r["btm"] >= 0.95
                and r["area"] >= 0.18 and abs(r["e"]) <= 0.30)
        if not cond and (r["n"] == 0 or r["cls"] != CLS_BLUE):
            cond = enter_t0 is not None        # 丢检：已成立过就算仍然满足
        if cond:
            if enter_t0 is None:
                enter_t0 = t
        elif enter_t0 is not None and (t - enter_t0) < STOP_CONFIRM_MS:
            enter_t0 = None                    # 中断 → 2 秒重新计时
        r["enter"] = 1 if enter_t0 is not None else 0
        r["stop"] = 1 if (enter_t0 is not None and (t - enter_t0) >= STOP_CONFIRM_MS) else 0
        if r["stop"]:
            r["cmd"], r["arg"] = "S", 0        # 停稳之后固件就是整段 S
        r["inf"] = 1 if (r["f"] % INFER_EVERY == 0 or r["f"] == 1) else 0
        r["ims"] = (1920 + (r["f"] * 37) % 220) if r["inf"] else 0
        t += DT_MS
    return rows


def fmt_record(r: dict) -> str:
    """逐字节对齐固件 snprintf 的格式（%.2f / %.0f / %.3f）。"""
    b = r["box"]
    return ('{"t":%d,"f":%d,"n":%d,"cls":%d,"conf":%.2f,'
            '"box":[%.0f,%.0f,%.0f,%.0f],"e":%.2f,"area":%.3f,'
            '"top":%.3f,"btm":%.3f,"yest":%.0f,'
            '"cmd":"%s","arg":%d,"enter":%d,"stop":%d,"inf":%d,"ims":%d}'
            % (r["t"], r["f"], r["n"], r["cls"], r["conf"],
               b[0], b[1], b[2], b[3], r["e"], r["area"], r["top"], r["btm"],
               r["yest"], r["cmd"], r["arg"], r["enter"], r["stop"],
               r["inf"], r["ims"]))


def build_cmd_stream(rows: list) -> list:
    """10 Hz 的 $CMD 流：转向只在决策生效后发 3 拍（300 ms）小步 burst，然后回直行
    —— 和固件在 10 Hz 任务里"只转一小段、然后回直行"的做法一致。"""
    out = []
    seq = 1
    t_end = rows[-1]["t"]
    decisions = [(r["t"], r["cmd"], r["arg"]) for r in rows]
    t = 100
    while t <= t_end:
        cmd, arg, d_t = "S", 0, 0
        for dt, dc, da in decisions:
            if dt <= t:
                cmd, arg, d_t = dc, da, dt
            else:
                break
        if cmd in ("L", "R") and (t - d_t) < 300:
            name, a = cmd, arg
        elif cmd == "S":
            name, a = "S", 0
        else:
            name, a = "F", max(12, min(arg, 55))
        out.append({"t": t, "line": "$CMD,%d,%s,%d" % (seq & 0xFFFF, name, a)})
        seq += 1
        t += 100
    return out


def draw_frame(path: str, r: dict) -> None:
    """造一张 320x240 假帧：灰桌面 + 按 box 坐标画红/蓝垫 + 帧号。
    尺寸/坐标和真机证据帧一致，所以"框画在垫子上"可以直接肉眼验收。"""
    import cv2
    import numpy as np

    img = np.full((H, W, 3), 96, dtype=np.uint8)
    rng = np.random.default_rng(r["f"])                 # 固定种子，可复现
    img = cv2.add(img, rng.integers(0, 18, size=(H, W, 3), dtype=np.uint8))
    cv2.line(img, (0, H - 30), (W, H - 42), (70, 70, 70), 2)
    if r["n"] > 0 and r["cls"] in (CLS_BLUE, CLS_RED):
        x0, y0, x1, y1 = [int(round(v)) for v in r["box"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        color = (150, 80, 40) if r["cls"] == CLS_BLUE else (40, 40, 170)   # BGR
        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
        for yy in range(y0 + 12, max(y0 + 13, y1 - 6), 24):                # 横向条纹
            cv2.line(img, (x0 + 4, yy), (x1 - 4, yy),
                     (max(0, color[0] - 25), max(0, color[1] - 12),
                      max(0, color[2] - 8)), 1)
        cv2.rectangle(img, (x0, y0), (x1, y1),
                      (min(255, color[0] + 40), min(255, color[1] + 40),
                       min(255, color[2] + 40)), 2)
    cv2.putText(img, "fake f%05d" % r["f"], (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("cv2.imencode 失败：" + path)
    buf.tofile(path)                     # 硬约束：别用 cv2.imwrite（中文路径会写失败）


META = {
    "run": 1,
    "infer": "yolo(tflm+esp-nn)",
    "model": "zone2_int8_tflm",
    "input": 128,
    "arena_at": "PSRAM",
    "psram": 8388608,
    "fw_build": "Nov 24 2026 03:10:00",
    "start_ms": 10224,
    "infer_every": INFER_EVERY,
    "arena": 458668,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="手造一份假证据（字段/公式对齐固件），用来验收 replay_evidence.py")
    ap.add_argument("--out", default=os.path.join("runs", "fake_evidence"), metavar="DIR",
                    help="输出目录（默认 runs\\fake_evidence）")
    ap.add_argument("--clean", action="store_true",
                    help="先删掉旧的 logs\\ 与 frames\\（只删这两层）")
    args = ap.parse_args(argv)

    out = args.out
    logs = os.path.join(out, "logs")
    frames = os.path.join(out, "frames")
    if args.clean:
        import shutil
        for d in (logs, frames):
            if os.path.isdir(d):
                shutil.rmtree(d)
    os.makedirs(logs, exist_ok=True)
    os.makedirs(frames, exist_ok=True)

    rows = finalize(build_records())

    with open(os.path.join(logs, "run_001.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(fmt_record(r) + "\n")

    cmds = build_cmd_stream(rows)
    with open(os.path.join(logs, "cmd_001.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for c in cmds:
            fh.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")

    with open(os.path.join(logs, "meta_001.json"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(META, ensure_ascii=False, separators=(",", ":")) + "\n")

    saved = 0
    for r in rows:
        if r["f"] % SAVE_EVERY_FRAMES == 0:          # 与 evidenceFrame() 触发条件一致
            draw_frame(os.path.join(frames, "f%05d.jpg" % r["f"]), r)
            saved += 1

    n_det = sum(1 for r in rows if r["n"] > 0)
    n_enter = sum(1 for r in rows if r["enter"])
    n_stop = sum(1 for r in rows if r["stop"])
    first_enter = next((r for r in rows if r["enter"]), None)
    first_stop = next((r for r in rows if r["stop"]), None)
    print("[造数] %s" % os.path.abspath(out))
    print("  logs\\run_001.jsonl   %d 行（有检测 %d 帧，enter=1 %d 帧，stop=1 %d 帧）"
          % (len(rows), n_det, n_enter, n_stop))
    print("  logs\\cmd_001.jsonl   %d 行（10 Hz）" % len(cmds))
    print("  logs\\meta_001.json   1 个")
    print("  frames\\f*.jpg        %d 张（每 %d 帧一张，%dx%d）"
          % (saved, SAVE_EVERY_FRAMES, W, H))
    print("  t 覆盖 %.2f ~ %.2f s" % (rows[0]["t"] / 1000.0, rows[-1]["t"] / 1000.0))
    if first_enter:
        print("  进入判定成立：f=%d t=%.2fs（yest=%.0f btm=%.3f area=%.3f e=%+.2f）"
              % (first_enter["f"], first_enter["t"] / 1000.0, first_enter["yest"],
                 first_enter["btm"], first_enter["area"], first_enter["e"]))
    if first_stop:
        print("  停稳 2 秒    ：f=%d t=%.2fs" % (first_stop["f"], first_stop["t"] / 1000.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
