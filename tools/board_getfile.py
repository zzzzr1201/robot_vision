#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""board_getfile.py —— 把板子 LittleFS 里的文件按 HEX 协议取回来

固件 `p <path>` 的输出格式（zone2_nav.ino 的 dumpFile()）：
    === BEGIN /frames/f00095.jpg (3990 bytes) ===
    HEX <hex>...
    HEX <hex>...
    === END /frames/f00095.jpg ===

用法：
    python tools\\board_getfile.py --path /frames/f00095.jpg --out runs\\board_frame.jpg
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
    ap.add_argument("--path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--secs", type=float, default=60.0)
    args = ap.parse_args(argv)

    sp = serial.Serial(args.port, args.baud, timeout=0.2)
    sp.reset_input_buffer()
    sp.write(f"p {args.path}\n".encode("ascii"))
    t0 = time.time()
    buf = b""
    data = bytearray()
    begin = end = False
    header = ""
    while time.time() - t0 < args.secs and not end:
        chunk = sp.read(8192)
        if not chunk:
            continue
        buf += chunk
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            txt = raw.decode("ascii", errors="replace").strip()
            if txt.startswith("=== BEGIN"):
                begin = True
                header = txt
            elif txt.startswith("===") and "END" in txt:
                end = True
            elif txt.startswith("HEX ") and begin:
                data += bytes.fromhex(txt[4:].strip())
    sp.close()

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(data))
    print(f"[get] {header}")
    print(f"[get] 收到 {len(data)} 字节 -> {p}")
    if not data:
        return 1
    if data[:2] != b"\xff\xd8":
        print("[get] ⚠ 不是 JPEG 头（可能是别的文件类型）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
