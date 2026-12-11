#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""serial_send.py —— 往板子发几条串口命令并打印回话（调试用，不发运动指令）

用法：
    python tools\\serial_send.py --port COM9 --cmds "b;s" --secs 8
"""
from __future__ import annotations

import argparse
import time

import serial


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--cmds", default="s")
    ap.add_argument("--secs", type=float, default=6.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.1)
    time.sleep(0.2)
    ser.reset_input_buffer()
    t0 = time.time()
    cmds = [c for c in args.cmds.split(";") if c]
    sent = 0
    while time.time() - t0 < args.secs:
        el = time.time() - t0
        if sent < len(cmds) and el > 0.3 + sent * 1.5:
            ser.write((cmds[sent] + "\n").encode())
            print(f"[send] >> {cmds[sent]}", flush=True)
            sent += 1
        line = ser.readline()
        if not line:
            continue
        s = line.decode("utf-8", "replace").rstrip()
        if args.quiet and (s.startswith("cam_hal") or s.startswith("[idle]")
                           or s.startswith("[TX] hb")):
            continue
        print(s, flush=True)
    ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
