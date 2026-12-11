#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""push_one.py —— 把一张 320x240 JPEG 喂给板子做一次推理，打印检测框与决策

对应用户手册里的 `u <nbytes>` 命令：先发 "u <len>\\n"，板子回 "[u] READY"，
再发原始字节，板子会打印 [u] result / [u] det / [u] dec。

不涉及任何运动指令，车不会动。

用法：
    & "C:\\...\\python.exe" tools\\push_one.py --port COM9 --img runs\\trailsim\\fb_900.jpg
"""
from __future__ import annotations

import argparse
import time

import serial


def open_serial(port: str, baud: int, settle: float = 2.0, tries: int = 6):
    """打开串口并等它真的能用。

    坑：这块板子是原生 USB CDC，串口一开/一关，芯片可能跟着复位并重新枚举，
    这段时间里 write 会直接报 Write timeout / ERROR_INVALID_FUNCTION。
    所以要：开 → 等 2 s → 发一个空行探活 → 失败就关掉重来。
    """
    last = None
    s = None
    for _ in range(tries):
        try:
            s = serial.Serial(port, baud, timeout=0.1, write_timeout=2.0)
            time.sleep(settle)
            s.reset_input_buffer()
            s.write(b"\n")
            return s
        except Exception as e:      # noqa: BLE001 —— 这里就是要吞掉所有串口异常去重试
            last = e
            try:
                if s is not None:
                    s.close()
            except Exception:       # noqa: BLE001
                pass
            time.sleep(1.0)
    raise last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--img", required=True)
    ap.add_argument("--wait", type=float, default=12.0)
    args = ap.parse_args()

    data = open(args.img, "rb").read()
    ser = open_serial(args.port, args.baud)

    # 先问一次状态：用来判断"这次推理有没有把板子弄复位"
    ser.write(b"s\n")
    t_pre = time.time()
    while time.time() - t_pre < 1.5:
        line = ser.readline()
        if line:
            s = line.decode("utf-8", "replace").rstrip()
            if s.startswith("[stat] run="):
                print("[before] " + s, flush=True)

    ser.write(f"u {len(data)}\n".encode())

    t0 = time.time()
    ready = False
    buf = b""
    while time.time() - t0 < args.wait:
        line = ser.readline()
        if not line:
            continue
        s = line.decode("utf-8", "replace").rstrip()
        if s.startswith("[u] READY"):
            ready = True
            break
        if s and not s.startswith("cam_hal"):
            print(s, flush=True)
    if not ready:
        print("[push] 板子没回 READY（是不是正忙/串口被占）", flush=True)
        return 1
    # 必须分块写：S3 的 USB CDC 一次灌 3 KB 会丢字节（实测只到 6070/9740）
    for i in range(0, len(data), 128):
        ser.write(data[i:i + 128])
        time.sleep(0.012)
    ser.flush()

    buf = b""
    while time.time() - t0 < args.wait + 25:
        line = ser.readline()
        if not line:
            if buf.endswith(b"[u] END\n"):
                break
            continue
        s = line.decode("utf-8", "replace").rstrip()
        if s.startswith("cam_hal"):
            continue
        print(s, flush=True)
        buf = (buf + line)[-64:]

    # 收尾：再问一次状态。若 inferCnt 不是 1、cmdSent 掉回小数字，说明刚才推理把板子弄复位了。
    time.sleep(0.4)
    ser.write(b"s\n")
    t1 = time.time()
    while time.time() - t1 < 2.5:
        line = ser.readline()
        if not line:
            continue
        s = line.decode("utf-8", "replace").rstrip()
        if s.startswith("[stat] run=") or s.startswith("[stat] dead"):
            print("[after] " + s, flush=True)
    ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
