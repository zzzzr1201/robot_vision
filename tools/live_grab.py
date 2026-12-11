#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""live_grab.py —— 接收 live_cam 固件的串口 JPEG 流，保存最新一帧

用法：
    python tools/live_grab.py --port COM9 --out runs/live/latest.jpg --secs 8
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import serial


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--save-all", default=None, help="目录，逐步保存所有帧")
    args = ap.parse_args(argv)

    sp = serial.Serial(args.port, args.baud, timeout=0.2)
    sp.reset_input_buffer()

    t0 = time.time()
    deadline = t0 + args.secs
    buf = b""
    last = b""
    frames = 0

    while time.time() < deadline:
        chunk = sp.read(8192)
        if not chunk:
            continue
        buf += chunk
        while True:
            i = buf.find(b"##F ")
            if i < 0:
                buf = buf[-8:] if len(buf) > 8 else buf
                break
            j = buf.find(b"\n", i)
            if j < 0:
                break
            try:
                length = int(buf[i + 4:j])
            except ValueError:
                buf = buf[j + 1:]
                continue
            if len(buf) < j + 1 + length:
                break
            img = buf[j + 1:j + 1 + length]
            buf = buf[j + 1 + length:]
            last = img
            frames += 1
            if args.save_all:
                d = Path(args.save_all)
                d.mkdir(parents=True, exist_ok=True)
                (d / f"live_{frames:03d}.jpg").write_bytes(img)

    sp.close()
    if not last:
        print("[grab] no frame")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(last)
    dt = time.time() - t0
    print(f"[grab] {frames} frames / {dt:.1f}s = {frames/dt:.1f} fps, last {len(last)} B -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
