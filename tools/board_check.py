#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""board_check.py —— 插上板子后做一次"通电体检"，不做任何运动

做的事：打开串口 → 收启动日志 → 在第 6 s 发 `m`（模型来源）、第 8 s 发 `s`（状态）
共收 14 s，把板子的原话打出来。**不发送 r / go，车不会动。**

用法：
    & "C:\\Users\\张\\AppData\\Local\\Programs\\Python\\Python312\\python.exe" tools\\board_check.py --port COM9
"""
from __future__ import annotations

import argparse
import time

import serial


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--secs", type=float, default=14.0)
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.1)
    print(f"[check] {args.port} 已打开，收 {args.secs:.0f}s（不发 r，车不会动）", flush=True)
    t0 = time.time()
    sent = set()
    while time.time() - t0 < args.secs:
        el = time.time() - t0
        if el > 6 and "m" not in sent:
            ser.write(b"m\n")
            sent.add("m")
            print("[check] >> m", flush=True)
        if el > 8 and "s" not in sent:
            ser.write(b"s\n")
            sent.add("s")
            print("[check] >> s", flush=True)
        line = ser.readline()
        if line:
            print(line.decode("utf-8", "replace").rstrip(), flush=True)
    ser.close()
    print("[check] 结束", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
