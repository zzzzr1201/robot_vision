#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""serial_capture.py —— 抓板子串口 + 按脚本发命令（给验收用）

为什么不用 PowerShell：PowerShell 5.1 的 SerialPort 读中文会乱码、而且不好做
"等 N 秒 / 定时发一条命令"这种时序。pyserial 干净。

用法：
    # 抓 30 秒，什么都不发（看 [run] / 启动日志）
    python tools\\serial_capture.py --secs 30 --out runs\\board_run_30s.txt

    # 抓 40 秒，第 2 秒发 "r"（开始跑），第 6 秒发 "s"（打印 stat）
    python tools\\serial_capture.py --secs 40 --send "2:r" "6:s" --out runs\\board_stat.txt

    # 先发命令再开始计时的场景用 --pre 实现（比如先 r 再等 20 秒）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import serial

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--secs", type=float, default=30.0)
    ap.add_argument("--send", nargs="*", default=[], metavar="SEC:CMD",
                    help="形如 2:r 表示第 2 秒发 'r'；CMD 里的 \\n 会被转义成真换行")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    sends = []
    for spec in args.send:
        if ":" not in spec:
            raise SystemExit(f"--send 格式应为 SEC:CMD，收到 {spec!r}")
        sec, cmd = spec.split(":", 1)
        sends.append((float(sec), cmd.replace("\\n", "\n")))
    sends.sort()

    sp = serial.Serial(args.port, args.baud, timeout=0.2)
    sp.reset_input_buffer()
    t0 = time.time()
    lines: list[str] = []
    si = 0
    buf = b""
    try:
        while time.time() - t0 < args.secs:
            el = time.time() - t0
            while si < len(sends) and el >= sends[si][0]:
                c = sends[si][1]
                sp.write(c.encode("ascii"))
                print(f"[send t={el:.1f}s] {c!r}", flush=True)
                si += 1
            chunk = sp.read(4096)
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                txt = raw.decode("utf-8", errors="replace").rstrip("\r")
                if txt:
                    lines.append(txt)
                    print(txt, flush=True)
    finally:
        sp.close()

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[cap] {len(lines)} 行 → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
