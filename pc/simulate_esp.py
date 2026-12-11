#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ESP32 模拟器：不用开发板也能把整条链路跑通。

它扮演 ESP 的角色：
    TCP 模式 —— 在本机 8888 端口当服务端，等 PC 的 vision_server 连上来
    UDP 模式 —— 从本机 9999 端口往 PC 的 9998 发分片

    python simulate_esp.py --transport tcp
    python simulate_esp.py --transport udp
    python simulate_esp.py --transport udp --loss 0.05     # 人为丢 5% 分片
    python simulate_esp.py --image ../samples/field.jpg --fps 15
"""

from __future__ import annotations

import argparse
import select
import socket
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import split_udp  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def synth_scene(w: int = 640, h: int = 480) -> np.ndarray:
    """画一个“蓝色场地 + 三块木块”的假场景，用来验证链路。"""
    img = np.full((h, w, 3), (70, 72, 75), np.uint8)
    # 地面噪点
    noise = np.random.randint(-8, 8, (h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    mat = np.array([[70, 60], [575, 85], [555, 430], [55, 405]], np.int32)
    cv2.fillPoly(img, [mat], (205, 115, 25))          # BGR 蓝
    cv2.polylines(img, [mat], True, (235, 150, 60), 3)

    blocks = [(215, 195, 86), (352, 268, 78), (452, 165, 70)]
    for cx, cy, side in blocks:
        half = side // 2
        # 阴影
        cv2.rectangle(img, (cx - half + 8, cy - half + 8), (cx + half + 8, cy + half + 8), (120, 60, 10), -1)
        # 顶面
        cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), (55, 115, 175), -1)
        # 木纹
        for k in range(4):
            y = cy - half + 6 + k * (side // 5)
            cv2.line(img, (cx - half + 4, y), (cx + half - 4, y), (45, 95, 150), 1)
        # 顶面亮边
        cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), (80, 145, 205), 2)
    return img


def load_image(path: str | None) -> np.ndarray:
    if not path:
        return synth_scene()
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"读不到图片: {path}")
    return img


def encode(img: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return buf.tobytes()


# ---------------------------------------------------------------- TCP
def run_tcp(img: np.ndarray, port: int, fps: float, duration: float, quality: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"[sim] TCP 服务端 0.0.0.0:{port}，等 vision_server 连接 ...", flush=True)
    srv.settimeout(30)
    conn, addr = srv.accept()
    conn.settimeout(2)
    print(f"[sim] 已连接 {addr}", flush=True)

    interval = 1.0 / fps
    t_end = time.time() + duration if duration > 0 else float("inf")
    fid, sent, replied, rtts = 0, 0, 0, []
    buf = b""

    try:
        while time.time() < t_end:
            t0 = time.time()
            fid = (fid + 1) & 0xFFFF
            jpeg = encode(img, quality)
            ts = int(time.time() * 1000) & 0xFFFFFFFF
            conn.sendall(len(jpeg).to_bytes(4, "little") + ts.to_bytes(4, "little") + jpeg)
            sent += 1

            try:
                chunk = conn.recv(4096)
                if chunk:
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        replied += 1
                        rtt = (time.time() - t0) * 1000
                        rtts.append(rtt)
                        if replied % 10 == 1:
                            print(f"[sim] 收到回包 {line.decode(errors='replace')}  "
                                  f"往返 {rtt:.1f} ms", flush=True)
            except socket.timeout:
                pass

            sleep = interval - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)
    finally:
        conn.close()
        srv.close()

    report(sent, replied, rtts)


# ---------------------------------------------------------------- UDP
def run_udp(img: np.ndarray, target: str, fps: float, duration: float,
            quality: int, loss: float) -> None:
    host, port = target.split(":")
    port = int(port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", 9999))          # ESP 本地端口，回包发到这里
    sock.setblocking(False)
    print(f"[sim] UDP 本机 9999 → 目标 {target}", flush=True)

    interval = 1.0 / fps
    t_end = time.time() + duration if duration > 0 else float("inf")
    fid, sent, replied, rtts = 0, 0, 0, []
    pending: dict[int, float] = {}

    try:
        while time.time() < t_end:
            t0 = time.time()
            fid = (fid + 1) & 0xFFFF
            jpeg = encode(img, quality)
            ts = int(time.time() * 1000) & 0xFFFFFFFF
            for i, pkt in enumerate(split_udp(fid, ts, jpeg)):
                if loss > 0 and i > 0 and np.random.random() < loss:
                    continue
                sock.sendto(pkt, (host, port))
            pending[fid] = t0
            sent += 1

            # 在本帧剩余时间里持续收结果，才能量到真实往返延迟
            deadline = t0 + interval
            while time.time() < deadline:
                wait = min(0.005, max(0.0, deadline - time.time()))
                r, _, _ = select.select([sock], [], [], wait)
                if not r:
                    continue
                try:
                    data, _ = sock.recvfrom(4096)
                except OSError:
                    break
                for line in data.decode(errors="replace").split("\n"):
                    if not line.startswith("$RV"):
                        continue
                    replied += 1
                    try:
                        rid = int(line.split(",")[1])
                    except (IndexError, ValueError):
                        rid = fid
                    t_send = pending.pop(rid, t0)
                    rtts.append((time.time() - t_send) * 1000)
                    if replied % 10 == 1:
                        print(f"[sim] 收到回包 {line}  往返 {rtts[-1]:.1f} ms", flush=True)

            sleep = interval - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)
    finally:
        sock.close()

    report(sent, replied, rtts)


def report(sent: int, replied: int, rtts: list[float]) -> None:
    print("\n===== 汇总 =====")
    print(f"发送帧 {sent}，收到回包 {replied}，回包率 {replied / max(sent, 1) * 100:.1f}%")
    if rtts:
        arr = np.array(rtts)
        print(f"往返延迟  中位 {np.median(arr):.1f} ms  P90 {np.percentile(arr, 90):.1f} ms  "
              f"最大 {arr.max():.1f} ms")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ESP32 模拟器", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--transport", choices=["tcp", "udp"], default="tcp")
    p.add_argument("--port", type=int, default=8888, help="TCP 监听端口（扮演 ESP）")
    p.add_argument("--target", default="127.0.0.1:9998", help="UDP 目标：PC 的 地址:端口")
    p.add_argument("--image", default="", help="用真实图片代替合成场景")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--duration", type=float, default=10.0, help="0 表示一直跑")
    p.add_argument("--quality", type=int, default=75, help="JPEG 质量")
    p.add_argument("--loss", type=float, default=0.0, help="UDP 人为丢包率")
    args = p.parse_args(argv)
    return args


if __name__ == "__main__":
    a = parse_args()
    img = load_image(a.image)
    if a.transport == "tcp":
        run_tcp(img, a.port, a.fps, a.duration, a.quality)
    else:
        run_udp(img, a.target, a.fps, a.duration, a.quality, a.loss)
