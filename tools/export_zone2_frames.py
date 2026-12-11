#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export_zone2_frames.py —— 把板子 LittleFS 里最近几帧原图取回本地（只读，不改板子状态）

协议来自 zone2_nav.ino 的串口命令：
    l          → 逐行打印 "JPG /frames/f00095.jpg 3990"
    p <path>   → "=== BEGIN <path> (<n> bytes) ===" / "HEX ..." / "=== END <path> ==="

用法：
    python tools\\export_zone2_frames.py                  # 自动找口，取最近 3 帧
    python tools\\export_zone2_frames.py --port COM9 -n 5
    python tools\\export_zone2_frames.py --list-only       # 只看列表，不下载

注意：板子如果在跑（60 秒一轮），主循环卡在推理里约 2 s，命令响应会延迟，
所以每步都留了重试；不会打断它正在跑的这一轮。
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    sys.exit("缺 pyserial：python -m pip install pyserial")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

# ESP32-S3 原生 USB(303A:1001) / CH340(1A86:7523) / CP210x(10C4:EA60)
KNOWN_IDS = {(0x303A, 0x1001), (0x303A, 0x0002), (0x1A86, 0x7523), (0x10C4, 0xEA60)}
BT_HINTS = ("蓝牙", "Bluetooth", "BTHENUM", "BthModem")

ROOT = Path(__file__).resolve().parent.parent          # E:\robot_vision
OUT_DIR = ROOT / "runs" / "board_frames"

RE_FRAME = re.compile(r"^JPG\s+(\S+\.jpg)\s+(\d+)\s*$", re.M | re.I)
RE_BEGIN = re.compile(r"^=== BEGIN\s+(\S+)\s+\((\d+) bytes\)", re.M)
RE_END = re.compile(r"^=== END\s+\S+")


def pick_port(explicit: str | None) -> str:
    if explicit:
        return explicit
    cands = []
    for p in list_ports.comports():
        desc = f"{p.description} {p.hwid}"
        if any(h in desc for h in BT_HINTS):
            continue
        if p.vid is not None and (p.vid, p.pid) in KNOWN_IDS:
            cands.append(p.device)
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        sys.exit(f"找到多个疑似串口 {cands}，请用 --port 指定")
    # 一个都没识别出来时，列出可见端口让用户决定
    vis = [p.device for p in list_ports.comports() if not any(h in p.description for h in BT_HINTS)]
    if len(vis) == 1:
        return vis[0]
    sys.exit(f"没找到板子。当前可见串口：{[(p.device, p.description) for p in list_ports.comports()]}；"
             f"请插上 USB 或用 --port 指定（今天烧录用的是 COM9）")


def drain(sp: serial.Serial, secs: float, idle: float = 0.8) -> str:
    """读到安静为止（或超时），返回文本。"""
    t0 = last = time.time()
    buf = bytearray()
    while time.time() - t0 < secs:
        chunk = sp.read(8192)
        if chunk:
            buf += chunk
            last = time.time()
        elif time.time() - last > idle:
            break
    return buf.decode("utf-8", "replace")


def ask(sp: serial.Serial, cmd: str, secs: float, tries: int = 3) -> str:
    for _ in range(tries):
        sp.reset_input_buffer()
        sp.write(cmd.encode("ascii") + b"\n")
        time.sleep(0.15)
        txt = drain(sp, secs)
        if txt.strip():
            return txt
    return ""


def list_frames(sp: serial.Serial) -> list[tuple[str, int]]:
    txt = ask(sp, "l", secs=6.0)
    hits = RE_FRAME.findall(txt)
    # f00095.jpg 这种名字天然按字典序 = 按帧序
    hits.sort(key=lambda kv: kv[0])
    return [(p, int(n)) for p, n in hits]


def download(sp: serial.Serial, path: str, out: Path, secs: float = 30.0) -> bytes:
    sp.reset_input_buffer()
    sp.write(f"p {path}\n".encode("ascii"))
    t0 = last = time.time()
    buf = bytearray()
    data = bytearray()
    begin = False
    while time.time() - t0 < secs:
        chunk = sp.read(8192)
        if chunk:
            buf += chunk
            last = time.time()
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("ascii", "replace").strip()
                if line.startswith("=== BEGIN"):
                    begin = True
                elif line.startswith("=== END"):
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(bytes(data))
                    return bytes(data)
                elif begin and line.startswith("HEX "):
                    try:
                        data += bytes.fromhex(line[4:])
                    except ValueError:
                        pass
        elif time.time() - last > 1.0 and begin:
            break
    if data:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(bytes(data))
    return bytes(data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="如 COM9；不给就自动找")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("-n", "--num", type=int, default=3, help="取最近几张（默认 3）")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    port = pick_port(args.port)
    print(f"[get] 串口 {port} @ {args.baud}")

    with serial.Serial(port, args.baud, timeout=0.2) as sp:
        frames = list_frames(sp)
        if not frames:
            print("[get] 没读到帧列表。板子可能没上电/正在推理/或这轮没落盘。")
            return 1
        print(f"[get] LittleFS 里有 {len(frames)} 张帧：")
        for p, n in frames:
            print(f"       {p}  {n} B")

        if args.list_only:
            return 0

        picked = frames[-args.num:]
        print(f"[get] 取最近 {len(picked)} 张 → {args.out}")
        ok = 0
        for p, _n in picked:
            name = Path(p).name
            out = Path(args.out) / name
            data = download(sp, p, out)
            if not data:
                # 兜底：有的固件 name() 不带目录
                data = download(sp, f"/frames/{name}", out)
            if data[:2] != b"\xff\xd8":
                print(f"[get] ⚠ {name} 不是 JPEG 头（{len(data)} B）")
            if data:
                ok += 1
                print(f"[get] {name}  {len(data)} B  ->  {out}")
        print(f"[get] 完成 {ok}/{len(picked)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
