#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""传输层：TCP（默认）/ UDP（可选）两套接收器，接口一致。

角色分配（重要）：
    TCP 模式 —— ESP32 是服务端（192.168.4.1:8888），PC 是客户端，主动连接。
                好处：PC 是出站连接，Windows 防火墙不用放行入站。
    UDP 模式 —— PC 监听 9998，ESP 用本地 9999 发帧并收结果。
"""

from __future__ import annotations

import socket
import select
import os
import struct
import time
from dataclasses import dataclass
from typing import Optional

UDP_MAGIC = 0x5256          # b"VR" 小端
# magic, frame_id, chunk_i, chunk_n, payload_len, ts_ms, total_len
UDP_HEADER = struct.Struct("<HHBBHII")
UDP_HEADER_SIZE = UDP_HEADER.size       # 16 字节
UDP_CHUNK = 1400                        # 单片最大长度（含头），避免 IP 分片
UDP_PAYLOAD = UDP_CHUNK - UDP_HEADER_SIZE   # 1384
TCP_HEADER = struct.Struct("<II")       # length, ts_ms


@dataclass
class Frame:
    """一帧完整图像。"""
    frame_id: int
    ts_ms: int
    jpeg: bytes
    addr: Optional[tuple] = None


class BaseReceiver:
    def poll(self, timeout: float = 0.5) -> Optional[Frame]:
        raise NotImplementedError

    def send(self, data: bytes, frame: Frame) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------- TCP
class TcpClient(BaseReceiver):
    """PC 作为客户端连 ESP 的 8888，自动重连。"""

    def __init__(self, host: str = "192.168.4.1", port: int = 8888, verbose: bool = True):
        self.host = host
        self.port = port
        self.verbose = verbose
        self.sock: Optional[socket.socket] = None
        self.buf = b""
        self.next_retry = 0.0
        self.last_frame_id = -1
        self._connect()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[tcp] {msg}", flush=True)

    def _connect(self) -> None:
        now = time.time()
        if now < self.next_retry:
            return
        try:
            s = socket.create_connection((self.host, self.port), timeout=3)
            s.setblocking(False)
            self.sock = s
            self.buf = b""
            self._log(f"已连接 {self.host}:{self.port}")
        except OSError as e:
            self.sock = None
            self.next_retry = now + 2.0
            self._log(f"连接失败（{e}），2 秒后重试")

    def poll(self, timeout: float = 0.5) -> Optional[Frame]:
        if self.sock is None:
            self._connect()
            if self.sock is None:
                time.sleep(min(timeout, 0.5))
                return None

        try:
            r, _, _ = select.select([self.sock], [], [], timeout)
        except (OSError, ValueError):
            self.close()
            return None

        if not r:
            return None

        try:
            chunk = self.sock.recv(65536)
        except OSError:
            chunk = b""

        if not chunk:                       # 对端断开
            self._log("连接断开，准备重连")
            self.close()
            return None

        self.buf += chunk
        latest: Optional[Frame] = None

        while len(self.buf) >= TCP_HEADER.size:
            length, ts_ms = TCP_HEADER.unpack_from(self.buf, 0)
            if length == 0 or length > 2 * 1024 * 1024:      # 2MB 上限，防止错位
                self._log(f"长度异常 {length}，清空缓冲区重连")
                self.close()
                return None
            if len(self.buf) < TCP_HEADER.size + length:
                break
            payload = self.buf[TCP_HEADER.size:TCP_HEADER.size + length]
            self.buf = self.buf[TCP_HEADER.size + length:]
            fid = self.last_frame_id + 1
            latest = Frame(frame_id=fid, ts_ms=ts_ms, jpeg=bytes(payload), addr=None)
            self.last_frame_id = fid

        return latest

    def send(self, data: bytes, frame: Frame) -> None:
        if self.sock is None:
            return
        try:
            self.sock.sendall(data)
        except OSError:
            self.close()

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
        self.buf = b""
        self.next_retry = time.time() + 1.0


# ---------------------------------------------------------------- UDP
class UdpServer(BaseReceiver):
    """PC 监听 UDP 端口，按帧号重组分片。"""

    def __init__(self, port: int = 9998, host: str = "0.0.0.0", verbose: bool = True):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        try:
            # 不开 SO_REUSEADDR：Windows 下它会让第二个进程也能绑同一端口，
            # 结果两个服务抢包，非常难查。宁可启动时就报"端口被占用"。
            self.sock.bind((host, port))
        except OSError as e:
            raise SystemExit(
                f"[udp] 端口 {port} 绑定失败（{e}）。\n"
                f"       多半是已经有一个 vision_server 在跑，先关掉它。"
            ) from e
        self.sock.setblocking(False)
        self.verbose = verbose
        self.parts: dict[int, dict] = {}       # frame_id -> {n, chunks{}, ...}
        self.newest_complete = -1
        self.dropped = 0
        if verbose:
            print(f"[udp] 监听 {host}:{port}  pid={os.getpid()}", flush=True)

    def poll(self, timeout: float = 0.5) -> Optional[Frame]:
        end = time.time() + timeout
        while True:
            remain = max(0.0, end - time.time())
            r, _, _ = select.select([self.sock], [], [], remain)
            if not r:
                return None
            try:
                data, addr = self.sock.recvfrom(2048)
            except OSError:
                return None
            if len(data) < UDP_HEADER_SIZE:
                continue
            magic, fid, idx, total, plen, ts_ms, total_len = UDP_HEADER.unpack_from(data, 0)
            if magic != UDP_MAGIC or total == 0 or idx >= total:
                continue
            payload = data[UDP_HEADER_SIZE:UDP_HEADER_SIZE + plen]

            entry = self.parts.get(fid)
            if entry is None:
                # 新帧：清掉更旧的未完成帧
                if self.parts:
                    for old in [k for k in self.parts if k < fid]:
                        del self.parts[old]
                        self.dropped += 1
                entry = {"n": total, "chunks": {}, "ts": ts_ms, "addr": addr,
                         "total_len": total_len, "data_n": total - 1}
                self.parts[fid] = entry
            entry["chunks"][idx] = payload

            jpeg = _assemble(entry)
            if jpeg is not None:
                self.newest_complete = fid
                del self.parts[fid]
                return Frame(frame_id=fid, ts_ms=entry["ts"], jpeg=jpeg, addr=entry["addr"])

    def send(self, data: bytes, frame: Frame) -> None:
        if frame.addr is None:
            return
        try:
            self.sock.sendto(data, frame.addr)
        except OSError:
            pass

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------- 工具
def _assemble(entry: dict) -> Optional[bytes]:
    """还原一帧；缺 1 片时用异或校验片补出来（FEC）。"""
    chunks: dict[int, bytes] = entry["chunks"]
    n = entry["n"]
    data_n = entry["data_n"]
    total_len = entry["total_len"]

    if len(chunks) == n:                                  # 齐了
        parts = [chunks[i] for i in range(data_n)]
    elif len(chunks) == n - 1 and (n - 1) in chunks:      # 缺 1 片数据 + 校验片在
        missing = next(i for i in range(data_n) if i not in chunks)
        import numpy as np

        parity = np.frombuffer(chunks[n - 1], dtype=np.uint8)
        acc = parity.copy()
        for i in range(data_n):
            if i == missing:
                continue
            piece = chunks[i]
            if len(piece) < len(parity):
                piece = piece + b"\x00" * (len(parity) - len(piece))
            acc ^= np.frombuffer(piece, dtype=np.uint8)[: len(parity)]
        parts = [chunks[i] if i != missing else acc.tobytes() for i in range(data_n)]
    else:
        return None

    return b"".join(parts)[:total_len]


def split_udp(frame_id: int, ts_ms: int, jpeg: bytes, fec: bool = True) -> list[bytes]:
    """把一帧切成 UDP 分片，末片是异或校验片（PC 模拟器用，ESP 端 C 代码同逻辑）。"""
    payload_max = UDP_PAYLOAD
    data_n = (len(jpeg) + payload_max - 1) // payload_max
    total = data_n + (1 if fec else 0)
    total_len = len(jpeg)
    out: list[bytes] = []

    for i in range(data_n):
        piece = jpeg[i * payload_max:(i + 1) * payload_max]
        out.append(UDP_HEADER.pack(UDP_MAGIC, frame_id & 0xFFFF, i, total,
                                   len(piece), ts_ms & 0xFFFFFFFF, total_len) + piece)

    if fec:
        import numpy as np

        pad = np.zeros((data_n, payload_max), dtype=np.uint8)
        for i in range(data_n):
            piece = jpeg[i * payload_max:(i + 1) * payload_max]
            pad[i, : len(piece)] = np.frombuffer(piece, dtype=np.uint8)
        parity = np.bitwise_xor.reduce(pad, axis=0).tobytes()
        out.append(UDP_HEADER.pack(UDP_MAGIC, frame_id & 0xFFFF, data_n, total,
                                   payload_max, ts_ms & 0xFFFFFFFF, total_len) + parity)

    return out
