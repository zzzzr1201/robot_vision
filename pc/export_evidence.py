#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
export_evidence.py —— 把 ESP32-S3 板子 LittleFS 里的"证据四件套"整包导到 PC。

背景
----
板子把证据写在 LittleFS 里（`/logs/*.jsonl`、`/logs/meta_*.json`、`/frames/*.jpg`），
以前只能靠串口手工 dump。这个脚本把它自动化：连 COM 口 -> 发 `d` 拿文件列表 ->
对每个文件发 `p <path>` -> 解析 `HEX ` 行拼回二进制 -> 按原目录结构落盘 ->
校验还原结果（JSONL 逐行能解析、JPEG 以 FFD8 开头 FFD9 结尾）。

固件侧协议（**只读**，来自 esp32\\zone2_nav\\zone2_nav.ino 的
handleSerialCommand / dumpFile，2026-11 版本）：

    d | dump | l | ls
        -> 逐行  "LOG <文件名> <字节数>"      （/logs 目录里的文件）
        -> 逐行  "JPG <文件名> <字节数>"      （/frames 目录里的文件）
        -> "ENDLIST"

    p <path>
        -> "=== BEGIN <path> (<n> bytes) ==="
        -> 每 96 字节一行 "HEX <192 个十六进制字符>"   （dumpFile 里 uint8_t buf[96]）
        -> "=== END <path> ==="

    （文件打不开时只有一行 "[cmd] 打不开 <path>"，没有 BEGIN）

已知坑（docs\\板端推理接入记录.md 第 8 节）：
    * 串口一次 write 太大会丢字节（一次灌 2847 B 只收到 1585 B）。
      所以本脚本所有发送都走"小分块 + 块间延时"，见 --chunk / --chunk-delay-ms。
    * 板子在 `[run]` 推理间隙才处理串口命令，单帧推理 ~2.1 s，所以"首次响应"要等
      得久（默认 --timeout 25 s），不能按普通终端的秒级超时来设。
    * dump 期间板子仍在打 `[run]` / `[idle]` 日志，解析时必须忽略这些行，
      否则一个空行就会把整段 HEX 拼错。

用法示例
--------
    # 最常用：连 COM4，导出到 runs\\evidence_<时间戳>\\，全量
    .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --port COM4

    # 只先看一眼板子上有什么，不下载
    .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --port COM4 --list-only

    # 只导前 10 张图 + 只导 logs（调试用，快）
    .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --port COM4 --only logs
    .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --port COM4 --only frames --max-frames 10

    # 断点续传：已经存在且字节数一致的文件跳过
    .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --port COM4 --out runs\\evidence_x --resume

    # 板子不在 / 串口连不上时：用固件真实格式自己造数据，把整条流水线跑一遍
    .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --selftest

退出码
------
    0  全部成功
    1  有文件没导下来 / 校验失败（看结尾的失败清单）
    2  串口打不开、板子无响应、没有任何文件等致命错误
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple


# =====================================================================
# 0. 控制台编码：管道/重定向时强制 UTF-8，避免中文在 PS 5.1 里变乱码
# =====================================================================
def _setup_console() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty():
                s.reconfigure(encoding="utf-8", errors="replace")   # 被管道抓走时按 UTF-8 输出
            else:
                s.reconfigure(errors="replace")                     # 控制台本身不动编码，只不许崩
        except Exception:
            pass


_setup_console()

DEFAULT_PORT = os.environ.get("RV_PORT", "COM4")     # 本项目板子一直是 COM4（已确认参数 第 5 节）
DEFAULT_BAUD = 115200                               # 115200 8N1（已确认参数 第 1 节）

# 固件 handleSerialCommand 里认的列表命令 / 前缀
LIST_CMDS = ("d", "dump", "l", "ls")
RE_BEGIN = re.compile(r"^===\s*BEGIN\s+(.+?)\s+\((\d+)\s+bytes\)\s*===$")
RE_END = re.compile(r"^===\s*END\s+(.+?)\s*===$")
RE_LIST = re.compile(r"^(LOG|JPG)\s+(\S+)\s+(\d+)$")

# 固件 snprintf(json, ...) 写出的字段（run_*.jsonl 每条记录）
RUN_JSONL_KEYS = ("t", "f", "n", "cls", "conf", "box", "e", "area", "top", "btm",
                  "yest", "cmd", "arg", "enter", "stop", "inf", "ims")
# cmd_*.jsonl 每条记录：{"t":<ms>,"line":"$CMD,<seq>,<NAME>,<arg>"}
CMD_JSONL_KEYS = ("t", "line")


# =====================================================================
# 1. 传输层：真串口 / 假串口（自测）共用同一套接口
#    只需要 reset_input() / send_line() / read_line(timeout) 三个方法
# =====================================================================
class SerialLink:
    """真串口。发送强制小分块+延时，接收按行缓冲、容忍插播日志。"""

    def __init__(self, port: str, baud: int, chunk: int = 64, chunk_delay_ms: float = 5.0,
                 raw_log: Optional[io.TextIOBase] = None, verbose: bool = False):
        import serial  # pyserial，缺了就在 open 前报清楚

        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.bytesize = serial.EIGHTBITS
        self.ser.parity = serial.PARITY_NONE
        self.ser.stopbits = serial.STOPBITS_ONE
        self.ser.timeout = 0.2
        self.ser.write_timeout = 2.0
        # 别让 pyserial 去拉 DTR/RTS：这块板子没有 RTS->EN 那条线，但少动一下少一分风险
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        self.buf = bytearray()
        self.chunk = max(1, int(chunk))
        self.chunk_delay = max(0.0, chunk_delay_ms) / 1000.0
        self.raw_log = raw_log
        self.verbose = verbose

    # ---- 发 ----
    def write_bytes(self, data: bytes) -> None:
        """小分块发送：块间留延时，避免 ESP32 CDC 丢字节（实测 2847 B 一次灌会丢 45%）。"""
        for i in range(0, len(data), self.chunk):
            piece = data[i:i + self.chunk]
            self.ser.write(piece)
            self.ser.flush()
            if i + self.chunk < len(data) and self.chunk_delay > 0:
                time.sleep(self.chunk_delay)

    def send_line(self, text: str) -> None:
        if self.verbose:
            print(f"  >> {text}", flush=True)
        self.write_bytes((text + "\n").encode("ascii"))

    # ---- 收 ----
    def reset_input(self) -> None:
        """丢弃没收完的半行：协议按行、每条命令的响应自带 BEGIN/END 括号，
        丢掉残片不会丢有效数据，反而能防止上一条命令的残尾污染下一条。"""
        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass
        self.buf.clear()

    def read_line(self, timeout: float) -> Optional[str]:
        """等"下一整行"，最久等 timeout 秒（是空闲超时，不是总超时）。"""
        deadline = time.monotonic() + timeout
        while True:
            idx = self.buf.find(b"\n")
            if idx >= 0:
                line = bytes(self.buf[:idx])
                del self.buf[:idx + 1]
                return line.decode("utf-8", "replace").rstrip("\r")
            remain = deadline - time.monotonic()
            if remain <= 0:
                return None
            self.ser.timeout = min(max(remain, 0.02), 0.25)
            chunk = self.ser.read(max(1, self.ser.in_waiting or 1))
            if chunk:
                self.buf += chunk
                if self.raw_log is not None:
                    try:
                        self.raw_log.write(chunk.decode("utf-8", "replace"))
                        self.raw_log.flush()
                    except Exception:
                        pass

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass


class FakeLink:
    """假串口：完全按固件 dumpFile / 列表命令的真实文本格式回话，用于 --selftest。

    不碰任何硬件，但走的是**和真机一模一样**的解析路径（列表 -> BEGIN -> HEX -> END）。
    """

    def __init__(self, files: Dict[str, bytes], interleave: bool = True, drop_every: int = 0,
                 drop_always: bool = False):
        self.files = files
        self.pending = bytearray()
        self.cmd_buf = b""
        self.interleave = interleave        # 是否在 dump 中间插播 [run] 日志（真机会这样）
        self.drop_every = drop_every        # >0 时，每 N 个 HEX 行故意丢一行（造重试场景）
        self.drop_always = drop_always      # True = 每次都丢（造"救不回来"的场景）
        self.served: List[str] = []
        self.hex_seen = 0
        self.attempts: Dict[str, int] = {}  # 每个文件被 dump 了几次（默认只在第 1 次丢字节）

    # ---- 固件格式 ----
    def _list_reply(self) -> bytes:
        out = []
        for path in sorted(self.files):
            if path.startswith("/logs/"):
                out.append(f"LOG {os.path.basename(path)} {len(self.files[path])}")
            elif path.startswith("/frames/"):
                out.append(f"JPG {os.path.basename(path)} {len(self.files[path])}")
        out.append("ENDLIST")
        return ("\n".join(out) + "\n").encode("utf-8")

    def _dump_reply(self, path: str) -> bytes:
        data = self.files.get(path)
        if data is None:
            return f"[cmd] 打不开 {path}\n".encode("utf-8")
        self.attempts[path] = self.attempts.get(path, 0) + 1
        # 只在**第 1 次**尝试时丢字节：模拟串口瞬时噪声（真实丢字节是偶发的，
        # 如果每次都确定性地丢，重试当然救不回来，那就不是"重试"该解决的问题了）
        lossy = self.drop_every > 0 and (self.drop_always or self.attempts[path] == 1)
        out = [f"=== BEGIN {path} ({len(data)} bytes) ==="]
        self.hex_seen = 0
        for i in range(0, len(data), 96):          # 固件 buf[96]
            self.hex_seen += 1
            if lossy and self.hex_seen % self.drop_every == 0:
                continue                            # 故意丢一行 -> 触发重试
            out.append("HEX " + data[i:i + 96].hex())
            if self.interleave and self.hex_seen % 17 == 0:
                out.append(f"[run] t={self.hex_seen * 42} f={self.hex_seen} n=0 c=S e=+0.00 "
                           f"area=0.00 top=0.00 btm=0.00 yest=---- cf=0.00 stop=0 dec=70ms infer=0ms")
        out.append(f"=== END {path} ===")
        self.served.append(path)
        return ("\n".join(out) + "\n").encode("utf-8")

    # ---- 接口 ----
    def reset_input(self) -> None:
        self.pending.clear()

    def send_line(self, text: str) -> None:
        self.cmd_buf += (text + "\n").encode("ascii")
        while b"\n" in self.cmd_buf:
            line, _, rest = self.cmd_buf.partition(b"\n")
            self.cmd_buf = rest
            cmd = line.decode("ascii", "replace").strip()
            if cmd in LIST_CMDS:
                self.pending += self._list_reply()
            elif cmd.startswith("p "):
                self.pending += self._dump_reply(cmd[2:].strip())

    def read_line(self, timeout: float) -> Optional[str]:
        idx = self.pending.find(b"\n")
        if idx < 0:
            return None
        line = bytes(self.pending[:idx])
        del self.pending[:idx + 1]
        return line.decode("utf-8", "replace").rstrip("\r")

    def close(self) -> None:
        pass


# =====================================================================
# 2. 校验：把"拼回来的二进制"按扩展名验一遍（这是任务要求的硬校验）
# =====================================================================
def verify_payload(name: str, data: bytes) -> Tuple[bool, str]:
    """返回 (ok, 说明文字)。"""
    low = name.lower()
    if low.endswith(".jsonl"):
        text = data.decode("utf-8", "replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        bad: List[Tuple[int, str]] = []
        for i, ln in enumerate(lines, 1):
            try:
                obj = json.loads(ln)
            except Exception as e:                      # noqa: BLE001
                bad.append((i, str(e)))
                continue
            if not isinstance(obj, dict):
                bad.append((i, "不是 JSON 对象"))
        if not lines:
            return False, "JSONL 里一行都没有（0 字节？）"
        if bad:
            return False, f"{len(bad)}/{len(lines)} 行解析失败（首条 第 {bad[0][0]} 行：{bad[0][1]}）"
        # 顺手检查字段是不是固件那一版（字段漂移是"工具默默画错"的根源）
        base = os.path.basename(low)
        want = RUN_JSONL_KEYS if base.startswith("run_") else (CMD_JSONL_KEYS if base.startswith("cmd_") else None)
        if want:
            miss = [k for k in want if k not in json.loads(lines[0])]
            if miss:
                return True, f"JSONL {len(lines)} 行 OK，但缺字段 {miss}（固件改版过？）"
        return True, f"JSONL {len(lines)} 行全部可解析"
    if low.endswith(".json"):
        try:
            obj = json.loads(data.decode("utf-8", "replace"))
        except Exception as e:                          # noqa: BLE001
            return False, f"JSON 解析失败：{e}"
        return True, f"JSON OK，{len(obj) if isinstance(obj, dict) else '?'} 个键"
    if low.endswith((".jpg", ".jpeg")):
        if len(data) < 4:
            return False, f"JPEG 太短（{len(data)} B）"
        if data[:2] != b"\xff\xd8":
            return False, f"JPEG 头不是 FFD8（是 {data[:2].hex()}）"
        if data[-2:] != b"\xff\xd9":
            return False, f"JPEG 尾不是 FFD9（是 {data[-2:].hex()}）"
        return True, f"JPEG {len(data)} B 首尾标记正确"
    return True, f"{len(data)} B（未知类型，只校验长度）"


# =====================================================================
# 3. 核心流程：列文件 -> 逐个 dump -> 落盘 -> 校验
# =====================================================================
@dataclass
class Entry:
    tag: str            # "LOG" / "JPG"
    name: str           # 文件名（固件 f.name()，可能带也可能不带目录）
    size: int
    path: str           # 给 p 命令用的绝对路径（/logs/xxx 或 /frames/xxx）


def parse_list_line(line: str) -> Optional[Entry]:
    m = RE_LIST.match(line.strip())
    if not m:
        return None
    tag, name, size = m.group(1), m.group(2), int(m.group(3))
    if name.startswith("/"):
        path = name                                  # 某些 core 版本 f.name() 带全路径
    else:
        path = ("/logs/" if tag == "LOG" else "/frames/") + name
    return Entry(tag=tag, name=os.path.basename(name), size=size, path=path)


def list_files(link, timeout: float, idle: float, verbose: bool = False) -> List[Entry]:
    """发 `d`，收 LOG/JPG 行直到 ENDLIST。

    ★ 必须有**总时限**：板子一边跑一边刷 `[run]` 日志，"空闲超时"永远不会触发，
      只靠 read_line 的超时会让整个函数永远转下去（本轮真踩过，卡死 3 分钟）。
    """
    link.reset_input()
    link.send_line("d")
    entries: List[Entry] = []
    unmatched: List[str] = []
    t0 = time.monotonic()
    deadline = t0 + timeout + 2.0 * idle          # 总时限
    while True:
        remain = deadline - time.monotonic()
        if remain <= 0:
            break
        # 第一条响应可能在 2 秒推理之后才来，所以第一次用 timeout，之后用 idle
        line = link.read_line(min(remain, timeout if not entries else idle))
        if line is None:
            break
        s = line.strip()
        if s == "ENDLIST":
            break
        e = parse_list_line(s)
        if e is not None:
            entries.append(e)
            if verbose:
                print(f"  {e.tag} {e.path} {e.size}", flush=True)
        elif s:
            if len(unmatched) < 5:
                unmatched.append(s)
            if verbose:
                print(f"  (忽略) {s}", flush=True)
    if not entries:
        waited = time.monotonic() - t0
        if unmatched:
            raise RuntimeError(
                f"等了 {waited:.0f}s，板子**有输出**但一条 LOG/JPG/ENDLIST 都没有，"
                "说明 `d` 命令没被处理。\n"
                "        这期间收到的前几行：\n"
                + "\n".join("          | " + x[:120] for x in unmatched) + "\n"
                "        可能原因：① 固件不是 zone2_nav（别的 sketch 没有 d/p 命令）；\n"
                "                  ② 板子刚复位/刚烧完，CDC 还没就绪（关掉重开一次串口就好）；\n"
                "                  ③ 串口被别的程序抢了但端口还开着。"
            )
        raise RuntimeError(
            f"等了 {waited:.0f}s，**一个字都没收到**。可能原因："
            "① 串口被别的程序占着；② 波特率不是 115200；③ 板子没在跑/没上电。"
        )
    print(f"[列表] {len(entries)} 个文件：/logs {sum(1 for e in entries if e.tag == 'LOG')} 个、"
          f"/frames {sum(1 for e in entries if e.tag == 'JPG')} 个，"
          f"共 {sum(e.size for e in entries)} B（{time.monotonic() - t0:.1f}s）", flush=True)
    return entries


def _hex_budget(declared: int, timeout: float, idle: float) -> float:
    """按声明字节数估一个"肯定够"的收数据总时限。

    115200 8N1 理论 11.5 KB/s，HEX 编码翻倍 → 有效 ~5.7 KB/s。这里按 8 KB/s
    （比理论慢但不至于误杀）估传输时间，再加 2 个 idle 做余量。
    """
    return max(timeout, declared * 2.0 / 8000.0 + 2.0 * idle)


def dump_one(link, entry: Entry, timeout: float, idle: float, retries: int,
             verbose: bool = False) -> Tuple[Optional[bytes], str, int]:
    """对一个文件发 `p <path>`，把 HEX 行拼回二进制。返回 (数据, 说明, 尝试次数)。"""
    last_note = "未知失败"
    for attempt in range(1, max(1, retries) + 1):
        link.reset_input()
        link.send_line(f"p {entry.path}")
        # --- 等 BEGIN（总时限 timeout）---
        declared = None
        deadline = time.monotonic() + timeout
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                last_note = f"第 {attempt} 次：等 BEGIN 超时（{timeout:.0f}s 没等到）"
                break
            line = link.read_line(min(remain, timeout))
            if line is None:
                last_note = f"第 {attempt} 次：等 BEGIN 超时（{timeout:.0f}s 没有任何回话）"
                break
            if line.startswith("[cmd]"):
                return None, f"板子说：{line.strip()}", attempt
            m = RE_BEGIN.match(line.strip())
            if m and m.group(1).strip() == entry.path:
                declared = int(m.group(2))
                break
            # 其它 [run]/[idle] 日志：忽略
        if declared is None:
            if verbose:
                print(f"    (重试 {attempt}) {last_note}", flush=True)
            continue

        # --- 收 HEX 行直到 END（总时限按声明字节数估）---
        buf = bytearray()
        got_end = False
        deadline = time.monotonic() + _hex_budget(declared, timeout, idle)
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                last_note = (f"第 {attempt} 次：收 HEX 超总时限（已收 {len(buf)}/{declared} B，"
                             f"缺 END）")
                break
            line = link.read_line(min(remain, idle))
            if line is None:
                last_note = (f"第 {attempt} 次：收 HEX 时超时（已收 {len(buf)}/{declared} B，"
                             f"缺 END）")
                break
            s = line.strip()
            if s.startswith("HEX "):
                hexpart = s[4:].strip()
                if len(hexpart) % 2 != 0:
                    last_note = f"第 {attempt} 次：HEX 行长度为奇数（{len(hexpart)}），串口脏了"
                    buf = bytearray()
                    break
                try:
                    buf += bytes.fromhex(hexpart)
                except ValueError:
                    last_note = f"第 {attempt} 次：HEX 行含非十六进制字符"
                    buf = bytearray()
                    break
                continue
            m = RE_END.match(s)
            if m:
                got_end = True
                break
            # 其它日志行：忽略（真机 dump 期间会一直插播 [run]）

        if not got_end:
            if verbose:
                print(f"    (重试 {attempt}) {last_note}", flush=True)
            continue
        if len(buf) != declared:
            last_note = f"第 {attempt} 次：字节数不符（收到 {len(buf)}，固件声明 {declared}）"
            if verbose:
                print(f"    (重试 {attempt}) {last_note}", flush=True)
            continue
        if entry.size and declared != entry.size:
            # 列表和实际大小不一致：以实际为准，但要提示（板子还在写文件时会发生）
            print(f"    ! {entry.path} 列表说 {entry.size} B、实际 {declared} B"
                  f"（导出的是实际内容）", flush=True)
        return bytes(buf), f"{declared} B", attempt
    return None, last_note, max(1, retries)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_all(link, out_dir: str, args) -> int:
    """主流程。返回退出码。"""
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.monotonic()

    entries = list_files(link, args.timeout, args.idle, verbose=args.verbose)

    # ---- 过滤 ----
    if args.only != "all":
        want = "LOG" if args.only == "logs" else "JPG"
        entries = [e for e in entries if e.tag == want]
    if args.filter:
        rx = re.compile(args.filter)
        entries = [e for e in entries if rx.search(e.path)]
    if args.only == "frames" and args.max_frames > 0:
        entries = entries[: args.max_frames]
    if not entries:
        print("[致命] 过滤之后一个文件都不剩", flush=True)
        return 2

    if args.list_only:
        for e in entries:
            print(f"{e.tag}\t{e.path}\t{e.size}", flush=True)
        print(f"[列表] 共 {len(entries)} 个（--list-only 不下载）", flush=True)
        return 0

    print(f"[导出] 目标目录 {out_dir}", flush=True)
    manifest: Dict[str, object] = {
        "tool": "pc/export_evidence.py",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "port": getattr(args, "port", None),
        "baud": getattr(args, "baud", None),
        "chunk": getattr(args, "chunk", None),
        "out_dir": os.path.abspath(out_dir),
        "files": [],
        "failures": [],
    }
    n_ok = 0
    total_bytes = 0

    for i, e in enumerate(entries, 1):
        rel = e.path.lstrip("/").replace("/", os.sep)          # /logs/run_001.jsonl -> logs\run_001.jsonl
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)

        if args.resume and os.path.exists(dst) and os.path.getsize(dst) == e.size and e.size > 0:
            print(f"[{i:3d}/{len(entries)}] {e.path:<28} 跳过（已存在，{e.size} B）", flush=True)
            n_ok += 1
            manifest["files"].append({"path": e.path, "size": e.size, "skipped": True})
            continue

        t0 = time.monotonic()
        data, note, attempts = dump_one(link, e, args.timeout, args.idle, args.retries,
                                        verbose=args.verbose)
        dt = time.monotonic() - t0
        if data is None:
            print(f"[{i:3d}/{len(entries)}] {e.path:<28} 失败：{note}", flush=True)
            manifest["failures"].append({"path": e.path, "reason": note})
            continue

        with open(dst, "wb") as f:                 # 二进制原样落盘
            f.write(data)

        if args.no_verify:
            vok, vnote = True, "未校验（--no-verify）"
        else:
            vok, vnote = verify_payload(e.name, data)
        mark = "ok  " if vok else "BAD "
        print(f"[{i:3d}/{len(entries)}] {e.path:<28} {len(data):>7} B  ->  {mark} {vnote}  ({dt:.1f}s)",
              flush=True)

        manifest["files"].append({
            "path": e.path, "size": len(data), "sha256": sha256(data),
            "verified": bool(vok), "verify_note": vnote, "attempts": attempts,
        })
        if vok:
            n_ok += 1
            total_bytes += len(data)
        else:
            manifest["failures"].append({"path": e.path, "reason": vnote})

    manifest["elapsed_s"] = round(time.monotonic() - t_start, 1)
    manifest["ok"] = n_ok
    manifest["failed"] = len(manifest["failures"])
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("", flush=True)
    print(f"[完成] 成功 {n_ok}/{len(entries)} 个文件，共 {total_bytes} B，"
          f"耗时 {manifest['elapsed_s']}s", flush=True)
    print(f"[完成] 清单 {os.path.join(out_dir, 'manifest.json')}", flush=True)
    if manifest["failures"]:
        print(f"[失败] {len(manifest['failures'])} 个：", flush=True)
        for item in manifest["failures"]:
            print(f"    - {item['path']}: {item['reason']}", flush=True)
        return 1
    print("[下一步] 回放： .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py "
          f"--src \"{out_dir}\"", flush=True)
    return 0


# =====================================================================
# 4. 自测：按固件真实格式造假数据（含 jsonl 字段、真 JPEG、meta），
#    用 FakeLink 把"列表 -> dump -> 拼字节 -> 校验"整条路走一遍
# =====================================================================
# --- 假数据的"物理"设定：和固件真实节奏对齐（docs\板端推理接入记录.md 11.7）---
# 一轮限时 60 s（RUN_TIMEOUT_MS=60000）；128 输入单帧推理 2.1 s，每 3 帧推一次，
# 非推理帧 ~45 ms → 平均 ~745 ms/帧 → 60 秒大约 80 帧。所以造 80 帧。
FAKE_N_FRAMES = 80
FAKE_F_ENTER = 62          # 第 62 帧进入判定成立（t≈45 s）
FAKE_STOP_MS = 2000        # STOP_CONFIRM_MS：连续满足 2 s 才算停稳
FAKE_INFER_MS = 2126       # 实测中位值


def _fake_frame_times() -> Tuple[Dict[int, int], Dict[int, int]]:
    """按"每 3 帧推理一次、推理帧多花 2.1 s"造出 (帧号 -> 毫秒) 和 (帧号 -> 是否推理)。"""
    t = 0
    times: Dict[int, int] = {}
    inf: Dict[int, int] = {}
    for f in range(1, FAKE_N_FRAMES + 1):
        do = 1 if f % 3 == 0 else 0
        t += 45 + (FAKE_INFER_MS if do else 0)
        times[f] = t
        inf[f] = do
    return times, inf


def _fake_run_jsonl() -> bytes:
    """按固件 snprintf(json, ...) 的真实字段顺序造一段走位记录（一次成功的进入）。

    几何关系严格满足固件进入判定三道条件（ENTER_Y_MM=950 / ENTER_BOTTOM_MIN=0.95 /
    ENTER_AREA_MIN=0.18），且"看不见蓝区时 yest=-1e6、但 enter 仍为 1"这条固件行为
    （见 .ino 第 1412~1419 行注释）也照实写出来 —— 回放工具应该能正确显示它。
    """
    times, infs = _fake_frame_times()
    t_enter = times[FAKE_F_ENTER]
    lines: List[str] = []
    stopped = False
    for f in range(1, FAKE_N_FRAMES + 1):
        t = times[f]
        inf = infs[f]
        # 蓝垫从画面上方走进来：到 f_enter 时刚好满足三道条件（prog=0.90）
        prog = min(1.0, (f - 1) / (FAKE_F_ENTER - 1) * 0.90)
        y0 = 40.0 * (1.0 - prog)
        y1 = 100.0 + 140.0 * prog
        x0 = 20.0 + 30.0 * prog
        x1 = 300.0 - 30.0 * prog
        area = max(0.02, 0.02 + 0.26 * prog - 0.40 * max(0.0, prog - 0.75))
        btm = min(1.0, 0.45 + 0.57 * prog)
        top = max(0.0, y0 / 240.0)
        yest = 300.0 + 800.0 * prog
        e = 0.25 * (1.0 - prog) - 0.05
        conf = 0.55 + 0.40 * prog
        n, cls = 1, 0
        if f % 37 == 0:                      # 偶尔只看到红区（真实噪声）
            cls, conf = 1, 0.62
        if f % 53 == 0:                      # 偶尔一帧什么都没有
            n, cls, conf = 0, -1, 0.0

        # 看不见蓝区时：decide() 提前返回，yEst 保持初值 -1.0e6，面积/底边全 0
        if cls != 0:
            e, area, top, btm, yest = 0.0, 0.0, 0.0, 0.0, -1000000.0
            bx0 = bx1 = by0 = by1 = 0.0
        else:
            bx0, by0, bx1, by1 = x0, y0, x1, y1

        enter = 1 if f >= FAKE_F_ENTER else 0
        if enter and not stopped and (t - t_enter) >= FAKE_STOP_MS:
            stopped = True
        stop = 1 if stopped else 0

        if enter:                            # g_stopping=True -> 一律发 S
            cmd, arg = "S", 0
        elif 34 <= f < 41:                   # 中途转一小下（两段计划的转向段）
            cmd, arg = "L", 30
        else:
            cmd, arg = "F", 12
        ims = FAKE_INFER_MS if inf else 0
        lines.append(
            '{"t":%d,"f":%d,"n":%d,"cls":%d,"conf":%.2f,"box":[%.0f,%.0f,%.0f,%.0f],'
            '"e":%.2f,"area":%.3f,"top":%.3f,"btm":%.3f,"yest":%.0f,'
            '"cmd":"%s","arg":%d,"enter":%d,"stop":%d,"inf":%d,"ims":%d}'
            % (t, f, n, cls, conf, bx0, by0, bx1, by1, e, area, top, btm, yest,
               cmd, arg, enter, stop, inf, ims)
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _fake_cmd_jsonl() -> bytes:
    """按固件 drainCmdEvidence() 的格式造 10 Hz 指令流：
    {"t":<ms>,"line":"$CMD,<seq>,<NAME>,<arg>"}。

    时间基准与 run_*.jsonl 的 t 相同（都是 millis() - g_runStartMs），
    所以两张图可以直接叠在一起比对。
    """
    times, _ = _fake_frame_times()
    t_enter = times[FAKE_F_ENTER]
    t_end = times[FAKE_N_FRAMES]
    lines: List[str] = []
    seq = 0
    for t in range(0, t_end + 1, 100):       # CMD_PERIOD_MS = 100
        cyc = t % 2634                       # 一个决策周期 2.634 s（实测）
        if t >= t_enter:
            name, a = "S", 0                 # 进入判定后一律停车
        elif (34 * 745 <= t < 41 * 745) and cyc < 120:
            name, a = "L", 30                # 每周期先转 120 ms，然后回直行
        else:
            name, a = "F", 12
        lines.append('{"t":%d,"line":"$CMD,%d,%s,%d"}' % (t, seq & 0xFFFF, name, a))
        seq += 1
    return ("\n".join(lines) + "\n").encode("utf-8")


def _fake_jpeg(w: int = 320, h: int = 240, shift: float = 0.0) -> bytes:
    """捏一张 320×240 JPEG，画一块蓝垫（真实尺寸、真实 JPEG 头尾）。"""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (w, h), (128, 128, 128))
    d = ImageDraw.Draw(im)
    top = int(40 * (1.0 - shift))
    bot = int(min(h - 1, 100 + 140 * shift))
    d.rectangle([int(20 + 30 * shift), top, int(300 - 30 * shift), bot], fill=(40, 90, 200))
    d.rectangle([int(20 + 30 * shift), top, int(300 - 30 * shift), top + 6], fill=(20, 50, 120))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def build_selftest_files() -> Dict[str, bytes]:
    files: Dict[str, bytes] = {
        "/logs/run_001.jsonl": _fake_run_jsonl(),
        "/logs/cmd_001.jsonl": _fake_cmd_jsonl(),
        "/logs/meta_001.json": json.dumps({
            "run": 1, "infer": "yolo-tflm", "model": "zone2_int8_tflm", "input": 128,
            "arena_at": "PSRAM", "psram": 8388608, "fw_build": "Nov 24 2026 10:00:00",
            "start_ms": 9123, "infer_every": 3, "arena": 458668,
        }, ensure_ascii=False).encode("utf-8"),
    }
    # 帧：固件每 5 帧存一张，名字 f%05d.jpg，单轮最多 60 张
    for f in range(5, FAKE_N_FRAMES + 1, 5):
        if (f // 5) > 60:
            break
        shift = min(1.0, (f - 1) / (FAKE_F_ENTER - 1) * 0.90)
        files[f"/frames/f{f:05d}.jpg"] = _fake_jpeg(shift=shift)
    return files


def run_selftest(args) -> int:
    out_dir = args.selftest_out or os.path.join("runs", "selftest_evidence")
    print("=" * 68, flush=True)
    print("自测模式：不碰串口/板子，用固件真实格式造假数据跑完整条导出流水线", flush=True)
    print("=" * 68, flush=True)
    files = build_selftest_files()
    print(f"[造数] {len(files)} 个文件，共 {sum(len(v) for v in files.values())} B"
          f"（run/cmd/meta jsonl+json + {sum(1 for k in files if k.startswith('/frames'))} 张真 JPEG）",
          flush=True)
    args.port = "SELFTEST(假串口，未连真机)"      # 别让 manifest.json 里出现假的 "COM4 已跑过"

    # 场景 A：干净链路
    print("\n--- 场景 A：干净链路（中间插播 [run] 日志）---", flush=True)
    fake = FakeLink(files, interleave=True)
    args.only, args.filter, args.list_only, args.resume = "all", None, False, False
    rc = export_all(fake, out_dir, args)

    # 场景 B：串口丢字节（每 7 个 HEX 行丢一行，只在第 1 次尝试）-> 必须靠重试救回来
    print("\n--- 场景 B：第 1 次尝试丢字节（每 7 行丢 1 行），靠重试救 ---", flush=True)
    fake2 = FakeLink(files, interleave=True, drop_every=7)
    tmp2 = out_dir + "_retry"
    rc2 = export_all(fake2, tmp2, args)
    retried = sum(1 for v in fake2.attempts.values() if v > 1)

    # 场景 C：持续丢字节（救不回来）-> 必须明确报失败，绝不能悄悄写出半截文件
    print("\n--- 场景 C：持续丢字节（每 7 行丢 1 行，每次都丢）-> 必须明确报失败 ---", flush=True)
    fake3 = FakeLink(files, interleave=True, drop_every=7, drop_always=True)
    args_c = argparse.Namespace(**vars(args))
    args_c.only = "logs"                     # 只看 3 个文件，输出别太长
    tmp3 = out_dir + "_corrupt"
    rc3 = export_all(fake3, tmp3, args_c)

    ok = (rc == 0 and rc2 == 0 and retried > 0 and rc3 == 1)
    print("\n" + "=" * 68, flush=True)
    print(f"自测结论：{'通过' if ok else '不通过'}", flush=True)
    print(f"  A 干净链路            rc={rc}（应为 0）", flush=True)
    print(f"  B 首次丢字节+重试     rc={rc2}（应为 0），实际触发重试的文件 {retried} 个", flush=True)
    print(f"  C 持续丢字节          rc={rc3}（应为 1），且没有任何半截文件被当成 ok", flush=True)
    print(f"产物目录：{os.path.abspath(out_dir)}", flush=True)
    print("下一步：用 replay_evidence.py 回放这个目录", flush=True)
    print("=" * 68, flush=True)
    return 0 if ok else 1


# =====================================================================
# 5. 命令行
# =====================================================================
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="export_evidence.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="把 ESP32-S3 板子 LittleFS 里的证据（/logs/*.jsonl、/logs/meta_*.json、"
                    "/frames/*.jpg）通过串口 d + p 命令整包导到 PC，并按原目录结构落盘、逐文件校验。",
        epilog=(
            "典型用法：\n"
            "  .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --port COM4\n"
            "  .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --port COM4 --only logs --list-only\n"
            "  .\\.venv\\Scripts\\python.exe pc\\export_evidence.py --selftest   # 板子不在时自测\n"
            "\n"
            "串口协议来自固件（只读）esp32\\zone2_nav\\zone2_nav.ino：\n"
            "  d  -> LOG <name> <size> / JPG <name> <size> ... ENDLIST\n"
            "  p <path> -> === BEGIN <path> (<n> bytes) === / HEX <hex> / === END <path> ===\n"
            "\n"
            "退出码：0 全部成功 / 1 有文件失败或校验不过 / 2 串口或板子层面的致命错误\n"
        ),
    )
    p.add_argument("--port", default=DEFAULT_PORT,
                   help=f"串口号，如 COM4（默认 {DEFAULT_PORT}，可用环境变量 RV_PORT 覆盖）")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD,
                   help=f"波特率（默认 {DEFAULT_BAUD}，固件是 115200 8N1）")
    p.add_argument("--out", default=None,
                   help="本地落盘目录（默认 runs\\evidence_<时间戳>）")
    p.add_argument("--only", choices=("all", "logs", "frames"), default="all",
                   help="只导 /logs 或只导 /frames（默认 all）")
    p.add_argument("--max-frames", type=int, default=0, metavar="N",
                   help="--only frames 时最多导 N 张（0=全部，按板子列出的顺序）")
    p.add_argument("--filter", default=None, metavar="REGEX",
                   help="只导路径匹配该正则的文件，如 --filter \"run_00[12]\"")
    p.add_argument("--timeout", type=float, default=25.0, metavar="SEC",
                   help="等第一条响应/等 BEGIN 的最长时间（默认 25s；板子单帧推理 2.1s，"
                        "命令要等推理间隙才被处理，不要设太小）")
    p.add_argument("--idle", type=float, default=10.0, metavar="SEC",
                   help="等下一行 HEX 的最长空闲时间（默认 10s）")
    p.add_argument("--retries", type=int, default=3, metavar="N",
                   help="单个文件失败重试次数（默认 3）")
    p.add_argument("--reopen-retries", type=int, default=1, metavar="N",
                   help="列表阶段失败时『关串口重开』再试几次（默认 1；板子刚烧完/刚复位时 "
                        "CDC 会短暂『打开着但写不进去』，重开一次就好）")
    p.add_argument("--chunk", type=int, default=64, metavar="BYTE",
                   help="串口发送分块大小（默认 64 B；实测一次灌 2847 B 会丢字节）")
    p.add_argument("--chunk-delay-ms", type=float, default=5.0, metavar="MS",
                   help="发送分块之间的延时（默认 5 ms）")
    p.add_argument("--resume", action="store_true",
                   help="断点续传：本地已存在且字节数与列表一致的文件跳过")
    p.add_argument("--list-only", action="store_true",
                   help="只列文件不下载（排查板子上有什么）")
    p.add_argument("--no-verify", action="store_true",
                   help="跳过 JSONL/JPEG 头尾校验（不建议）")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="打印串口收发的细节（排错用）")
    p.add_argument("--selftest", action="store_true",
                   help="自测：不连板子，按固件真实格式造假数据跑完整条流水线")
    p.add_argument("--selftest-out", default=None, metavar="DIR",
                   help="自测产物目录（默认 runs\\selftest_evidence）")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)

    if args.selftest:
        return run_selftest(args)

    out_dir = args.out or os.path.join("runs", "evidence_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "export_serial.log")

    if importlib.util.find_spec("serial") is None:
        print("[致命] 缺少 pyserial。装法（本项目允许的唯一新增包）：", flush=True)
        print("       .\\.venv\\Scripts\\python.exe -m pip install pyserial", flush=True)
        print("       或者不用串口： --selftest（离线自测）", flush=True)
        return 2

    print(f"[串口] 打开 {args.port} @ {args.baud} 8N1 ...", flush=True)
    # 实测坑：板子刚烧完 / 刚复位时，CDC 主机句柄有机会"打开着但写不进去"，
    # 现象是板子照常刷 [run] 日志，但 d 命令一点反应都没有（本轮真踩了）。
    # 关掉重开一次串口就好 —— 所以列表阶段失败时整轮重开重试。
    for open_try in range(1, max(1, args.reopen_retries) + 2):
        try:
            with open(raw_path, "w" if open_try == 1 else "a",
                      encoding="utf-8", errors="replace") as raw:
                link = SerialLink(args.port, args.baud, chunk=args.chunk,
                                  chunk_delay_ms=args.chunk_delay_ms,
                                  raw_log=raw, verbose=args.verbose)
                try:
                    time.sleep(0.3 + 0.7 * (open_try - 1))   # 给 CDC 一点时间
                    return export_all(link, out_dir, args)
                finally:
                    link.close()
        except RuntimeError as e:                    # 只有"列表阶段"会抛 RuntimeError
            if open_try <= args.reopen_retries:
                print(f"[重试] 列表没拿到（{str(e).splitlines()[0]}），"
                      f"关掉串口重开再试一次（{open_try}/{args.reopen_retries}）...", flush=True)
                time.sleep(1.5)
                continue
            print(f"[致命] {e}", flush=True)
            return 2
        except Exception as e:                       # noqa: BLE001
            print(f"[致命] 串口打不开或中途异常：{type(e).__name__}: {e}", flush=True)
            print("       排查：① 串口是否被 arduino-cli monitor / 别的串口工具占着；"
                  "② --port 写对没有（设备管理器看 COM 号）；"
                  "③ 板子是不是还在忙（--timeout 调大）。", flush=True)
            print("       没有板子也能自测：--selftest", flush=True)
            return 2
    print("[致命] 重试用完仍然失败", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
