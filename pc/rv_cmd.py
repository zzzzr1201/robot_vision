#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""rv_cmd.py —— ESP32 ↔ STM32 串口帧的编码/解码 + 联调工具

协议（见 docs/2026-12-02_ESP32-STM32串口协议_v1.1.md）：
    下行 ESP32→STM32： $CMD,<seq>,<cmd>,<arg>*<xor>\\n
        cmd : F 前进 / L 左转 / R 右转 / S 停车 / E 结束（固定 arg=0）
        arg : 0~100 强度
    上行 STM32→ESP32： $STS,<seq>,<online>,<fault>,<ok>,<bad>,<drop>*<xor>\\n
        online : 1 = 最近 300 ms 收到过合法帧
        fault  : 0 无 / 1 超时停车 / 2 校验错超限 / 3 初始化失败
        ok/bad/drop : 合法帧 / 坏帧 / 序号跳变 累计数
    seq : 0~65535 递增回绕
    xor : '$' 与 '*' 之间所有字符的异或，两位大写十六进制

五个用法：

1) 模拟 ESP32 发帧，给 STM32 侧调解析用（**不需要 ESP32 在场**）
       python rv_cmd.py sim --dry-run                 # 只打印，不接串口
       python rv_cmd.py sim --port COM7 --hz 10

2) 解码收到的帧，验证对方发得对不对
       python rv_cmd.py decode --port COM4             # 接我的板子，验证我的输出
       python rv_cmd.py decode --stdin < board.log     # 从日志文件解码

3) 解码 STM32 的上行 $STS，看对面死活与丢帧
       python rv_cmd.py sts --port COM4                # 接 STM32 的 TX
       python rv_cmd.py sts --stdin < stm32.log

4) 伪造 STM32 发 $STS，用来测我们自己的解析器（**不需要 STM32 在场**）
       python rv_cmd.py sts-sim --dry-run --lines 20   # 只打印裸帧，可管道给 sts
       python rv_cmd.py sts-sim --port COM7 --offline-after 3

5) 自检（不需要任何硬件，验证编解码与校验算法）
       python rv_cmd.py selftest

依赖 pyserial（仅串口模式需要；--dry-run 和 selftest 不需要）
"""

from __future__ import annotations

import argparse
import random
import sys
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

CMDS = {"F": "前进", "L": "左转", "R": "右转", "S": "停车", "E": "结束"}
CMD_BY_NAME = {v: k for k, v in CMDS.items()}
ZERO_ARG_CMDS = {"S", "E"}          # 停车/结束帧 arg 恒为 0
FAULTS = {0: "无", 1: "超时停车", 2: "校验错超限", 3: "初始化失败"}


# ---------------------------------------------------------------- 编解码
def xor_of(body: str) -> int:
    """body 不含 '$' 和 '*'，即 '$' 之后、'*' 之前的全部字符。"""
    x = 0
    for ch in body:
        x ^= ord(ch)
    return x


def make_frame(seq: int, cmd: str, arg: int) -> str:
    cmd = cmd.upper()
    if cmd not in CMDS:
        raise ValueError(f"未知指令 {cmd!r}，只能是 F/L/R/S/E")
    arg = 0 if cmd in ZERO_ARG_CMDS else max(0, min(100, int(arg)))
    body = f"CMD,{seq & 0xFFFF},{cmd},{arg}"
    return f"${body}*{xor_of(body):02X}\n"


def parse_line(line: str):
    """成功返回 (seq, cmd, arg, ok_xor)，失败返回 None。"""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return None
    body, _, tail = line[1:].partition("*")
    parts = body.split(",")
    if len(parts) != 4 or parts[0] != "CMD":
        return None
    try:
        seq = int(parts[1])
        cmd = parts[2].upper()
        arg = int(parts[3])
    except ValueError:
        return None
    if cmd not in CMDS:
        return None
    try:
        ok = int(tail.strip()[:2], 16) == xor_of(body)
    except ValueError:
        ok = False
    return seq, cmd, arg, ok


STS_FIELDS = 7          # STS + seq + online + fault + ok + bad + drop


def make_sts(seq: int, online: int, fault: int, ok: int, bad: int, drop: int) -> str:
    """STM32 → ESP32 上行回执帧。"""
    body = ("STS,{},".format(seq & 0xFFFF)
            + "{},{},{},{},{}".format(1 if online else 0, fault & 0xFF,
                                      ok & 0xFFFF, bad & 0xFFFF, drop & 0xFFFF))
    return f"${body}*{xor_of(body):02X}\n"


def parse_sts(line: str):
    """成功返回 (seq, online, fault, ok, bad, drop, ok_xor)，失败返回 None。"""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return None
    body, _, tail = line[1:].partition("*")
    parts = body.split(",")
    if len(parts) != STS_FIELDS or parts[0] != "STS":
        return None
    try:
        seq, online, fault, ok, bad, drop = (int(v) for v in parts[1:])
    except ValueError:
        return None
    try:
        ok_xor = int(tail.strip()[:2], 16) == xor_of(body)
    except ValueError:
        ok_xor = False
    return seq, online, fault, ok, bad, drop, ok_xor


# ---------------------------------------------------------------- 自检
def cmd_selftest(args) -> int:
    print("=== 编解码自检（不需要硬件）===")
    bad = 0

    # 1) 编码确定性 + 手工验算一帧
    f = make_frame(123, "F", 60)
    print(f"  帧样例: {f.strip()!r}")
    body = "CMD,123,F,60"
    manual = xor_of(body)
    expect = f"${body}*{manual:02X}\n"
    if f == expect:
        print(f"  ① 编码与手工验算一致（异或 = 0x{manual:02X}）  ✓")
    else:
        print(f"  ① 编码不一致：{f!r} != {expect!r}  ✗")
        bad += 1

    # 2) 往返
    rng = random.Random(0)
    errs = 0
    for _ in range(2000):
        seq = rng.randrange(0, 65536)
        cmd = rng.choice("FLRS")
        arg = rng.randrange(0, 101)
        got = parse_line(make_frame(seq, cmd, arg))
        exp_arg = 0 if cmd == "S" else max(0, min(100, arg))
        if got is None or got[0] != seq or got[1] != cmd or got[2] != exp_arg or not got[3]:
            errs += 1
    print(f"  ② 2000 次随机往返，错误 {errs} 次  {'✓' if errs == 0 else '✗'}")
    bad += 1 if errs else 0

    # 3) 坏帧必须被拒
    cases = [
        ("$CMD,1,F,60*00", "校验错"),          # 校验故意错 → 应 ok=False 而不是解析失败
        ("$CMD,1,X,60*00", "未知指令"),
        ("$CMD,1,F*00", "字段不足"),
        ("CMD,1,F,60*00", "缺 $"),
        ("", "空行"),
    ]
    for line, why in cases:
        r = parse_line(line)
        if line.startswith("$CMD,1,F,60*"):
            ok = (r is not None and r[3] is False)
        else:
            ok = (r is None)
        print(f"  ③ {why:<8} -> {'正确处理 ✓' if ok else '处理错误 ✗'}  ({line!r})")
        bad += 1 if not ok else 0

    # 4) seq 回绕
    a = parse_line(make_frame(65535, "L", 60))
    b = parse_line(make_frame((65536) & 0xFFFF, "L", 60))
    wrap_ok = a[0] == 65535 and b[0] == 0
    print(f"  ④ seq 65535→0 回绕  {'✓' if wrap_ok else '✗'}")
    bad += 1 if not wrap_ok else 0

    # 5) STS 回执往返 + 手工验算
    s = make_sts(7, 1, 0, 1200, 3, 5)
    body5 = "STS,7,1,0,1200,3,5"
    exp5 = f"${body5}*{xor_of(body5):02X}\n"
    r5 = parse_sts(s)
    sts_ok = (s == exp5 and r5 is not None and r5[:6] == (7, 1, 0, 1200, 3, 5) and r5[6])
    print(f"  ⑤ STS 回执编码/解析  {'✓' if sts_ok else '✗'}  ({s.strip()})")
    bad += 0 if sts_ok else 1

    # 6) STS 坏帧必须被拒
    bad5 = parse_sts("$STS,7,1,0,1200,3,5*00")
    if bad5 is not None and bad5[6] is False:
        print("  ⑥ STS 校验错 -> ok=False ✓")
    else:
        print("  ⑥ STS 校验错没识别 ✗")
        bad += 1

    # 7) E 帧（结束）必须合法且 arg 归零
    e = parse_line(make_frame(9, "E", 40))
    e_ok = (e is not None and e[1] == "E" and e[2] == 0 and e[3])
    print(f"  ⑦ E 帧合法、arg 归零  {'✓' if e_ok else '✗'}")
    bad += 0 if e_ok else 1

    print(f"\n{'全部通过 ✓' if bad == 0 else f'{bad} 项失败 ✗'}")
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------- 发送端（模拟 ESP32）
DEFAULT_SCRIPT = [
    ("F", 35, 2.0),   # 爬行 2 秒（看不见蓝区时）
    ("F", 55, 2.0),   # 直行
    ("L", 60, 1.5),   # 左转
    ("F", 55, 2.0),
    ("R", 60, 1.5),   # 右转
    ("F", 55, 2.0),
    ("S", 0, 2.0),    # 停车（应触发 STM32 的"指令有效"路径）
]
# 最后一秒故意停发，用来验证 STM32 的 300 ms 失联停车
GAP_AT_END = 1.0


def open_port(port: str, baud: int):
    try:
        import serial  # type: ignore
    except ImportError:
        raise SystemExit(
            "缺 pyserial：请用项目 venv 的 python 执行 python -m pip install pyserial"
        ) from None
    return serial.Serial(port, baud, timeout=1)


def cmd_sim(args) -> int:
    ser = None
    if args.dry_run:
        print(f"[sim] 干跑模式（不接串口），{args.hz} Hz，脚本 {len(DEFAULT_SCRIPT)} 段")
    else:
        if not args.port:
            raise SystemExit("要么给 --port，要么用 --dry-run")
        ser = open_port(args.port, args.baud)
        print(f"[sim] 已打开 {args.port} @ {args.baud}，{args.hz} Hz")
        print("[sim] ⚠ 如果是接到 STM32，请确认 TX→PA3(RX)、GND 共地；USB-TTL 请接到 PA2/PA3")

    interval = 1.0 / args.hz
    seq = 0
    t0 = time.time()
    for cmd, arg, dur in DEFAULT_SCRIPT:
        n = max(1, int(dur / interval))
        for _ in range(n):
            line = make_frame(seq, cmd, arg)
            if ser:
                ser.write(line.encode("ascii"))
                ser.flush()
            else:
                print(f"  {time.time()-t0:6.2f}s  {line.strip()}   # {CMDS[cmd]} {arg}")
            seq += 1
            time.sleep(interval)

    # 停发一段，验证 STM32 失联停车
    if ser:
        print(f"[sim] 停发 {GAP_AT_END:.0f} 秒（用来验证 STM32 的 300 ms 失联停车）")
        time.sleep(GAP_AT_END)
        # 恢复发送一帧，看 STM32 能否重新接收
        ser.write(make_frame(seq, "S", 0).encode("ascii"))
        ser.flush()
        print("[sim] 已恢复发一帧 S，检查 STM32 是否能重新接收")
        ser.close()
    else:
        print(f"[dry] 实际运行时会停发 {GAP_AT_END:.0f} 秒再补一帧 S")
    print(f"[sim] 共发送 {seq + 1} 帧，用时 {time.time()-t0:.1f}s")
    return 0


# ---------------------------------------------------------------- 接收端（模拟 STM32）
def cmd_decode(args) -> int:
    print("=== 解码 ===")
    n_ok = n_bad = n_gap = 0
    last_seq = None
    times: list[float] = []
    t0 = time.time()

    def feed(line: str):
        nonlocal n_ok, n_bad, n_gap, last_seq
        r = parse_line(line)
        if r is None:
            n_bad += 1
            print(f"  ✗ 无法解析: {line.strip()!r}")
            return
        seq, _cmd, _arg, ok = r
        if not ok:
            n_bad += 1
            print(f"  ✗ 校验错误: {line.strip()!r}")
            return
        n_ok += 1
        if last_seq is not None:
            d = (seq - last_seq) & 0xFFFF
            if d != 1:
                n_gap += 1
                print(f"  ! 序号跳变 {last_seq}→{seq}（丢 {d-1} 帧）")
        last_seq = seq
        times.append(time.time())

    if args.stdin:
        for line in sys.stdin:
            feed(line)
    else:
        if not args.port:
            raise SystemExit("要么给 --port，要么用 --stdin")
        ser = open_port(args.port, args.baud)
        print(f"  监听 {args.port} @ {args.baud}，Ctrl+C 结束")
        buf = b""
        try:
            end = time.time() + args.duration if args.duration > 0 else float("inf")
            while time.time() < end:
                chunk = ser.read(4096)
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    feed(raw.decode("ascii", errors="replace"))
        except KeyboardInterrupt:
            pass
        finally:
            ser.close()

    # 统计
    dt = time.time() - t0
    print("\n===== 统计 =====")
    print(f"有效帧 {n_ok}  坏帧 {n_bad}  序号跳变 {n_gap}  用时 {dt:.1f} s")
    if len(times) > 2:
        gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        gaps.sort()
        med = gaps[len(gaps) // 2]
        print(f"实际频率 ≈ {1/med:.1f} Hz（中位间隔 {med*1000:.1f} ms）")
    return 0 if (n_ok > 0 and n_bad == 0) else 1


# ---------------------------------------------------------------- STS 解码（看对面死活）
def cmd_sts(args) -> int:
    print("=== $STS 回执解码（STM32 → ESP32）===")
    st = {"n": 0, "bad": 0, "gap": 0, "last_seq": None, "online": None, "fault": None,
          "ok": None, "badc": None, "drop": None, "down_since": None, "down_max": 0.0,
          "times": []}

    def feed(raw: str) -> None:
        line = raw.strip()
        if not line:
            return
        r = parse_sts(line)
        if r is None or not r[6]:
            st["bad"] += 1
            print(f"  ✗ {'无法解析' if r is None else '校验错误'}: {line!r}")
            return
        seq, online, fault, ok, bad, drop, _ = r
        st["n"] += 1
        now = time.time()
        st["times"].append(now)

        if st["last_seq"] is not None and ((seq - st["last_seq"]) & 0xFFFF) != 1:
            st["gap"] += 1
            print(f"  ! STS 序号跳变 {st['last_seq']}→{seq}")

        if st["online"] is not None and online != st["online"]:
            if online == 0:
                st["down_since"] = now
                print("  ⚠⚠ 链路断开：online 1→0，STM32 已在停车")
            else:
                if st["down_since"] is not None:
                    d = now - st["down_since"]
                    st["down_max"] = max(st["down_max"], d)
                    print(f"  ✓ 链路恢复：断开 {d*1000:.0f} ms")

        if st["fault"] is not None and fault != st["fault"]:
            name = FAULTS.get(fault, f"未知({fault})")
            if fault:
                print(f"  ⚠ fault 0→{fault}（{name}）")
            else:
                print("  ✓ fault 复位为 0（无故障）")

        if st["ok"] is not None:
            d_ok = (ok - st["ok"]) & 0xFFFF
            d_bad = (bad - st["badc"]) & 0xFFFF
            d_drop = (drop - st["drop"]) & 0xFFFF
            if d_ok or d_bad or d_drop or args.verbose:
                print(f"  +ok{d_ok} +bad{d_bad} +drop{d_drop}   "
                      f"(累计 ok={ok} bad={bad} drop={drop})")

        st["last_seq"], st["online"], st["fault"] = seq, online, fault
        st["ok"], st["badc"], st["drop"] = ok, bad, drop

    if args.stdin:
        for line in sys.stdin:
            feed(line)
    else:
        if not args.port:
            raise SystemExit("要么给 --port，要么用 --stdin")
        ser = open_port(args.port, args.baud)
        print(f"  监听 {args.port} @ {args.baud}，Ctrl+C 结束")
        buf = b""
        try:
            end = time.time() + args.duration if args.duration > 0 else float("inf")
            while time.time() < end:
                chunk = ser.read(4096)
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    feed(raw.decode("ascii", errors="replace"))
        except KeyboardInterrupt:
            pass
        finally:
            ser.close()

    print("\n===== 统计 =====")
    print(f"STS 帧 {st['n']}  坏帧 {st['bad']}  序号跳变 {st['gap']}")
    if len(st["times"]) > 2:
        gaps = [st["times"][i + 1] - st["times"][i] for i in range(len(st["times"]) - 1)]
        gaps.sort()
        med = gaps[len(gaps) // 2]
        if med < 0.01:
            print("实际频率：管道瞬间读完，测速无意义（请接 --port 实跑）")
        else:
            print(f"实际频率 ≈ {1/med:.2f} Hz（中位间隔 {med*1000:.0f} ms，协议要求 2 Hz）")
    if st["down_max"]:
        print(f"最长掉线 {st['down_max']*1000:.0f} ms（应在 300 ms 停车后由 fault=1 反映）")
    if st["ok"] is not None:
        print(f"末次计数 ok={st['ok']} bad={st['badc']} drop={st['drop']}"
              f"  fault={FAULTS.get(st['fault'], st['fault'])}")
    return 0 if (st["n"] > 0 and st["bad"] == 0) else 1


# ---------------------------------------------------------------- 伪造 STM32（测我们自己的解析器）
def cmd_sts_sim(args) -> int:
    ser = None
    if not args.dry_run:
        if not args.port:
            raise SystemExit("要么给 --port，要么用 --dry-run")
        ser = open_port(args.port, args.baud)
        print(f"[sts-sim] 已打开 {args.port} @ {args.baud}，{args.hz} Hz（冒充 STM32 发回执）")

    interval = 1.0 / args.hz
    seq = 0
    ok = bad = drop = 0
    t0 = time.time()
    n = args.lines if args.lines > 0 else max(1, int(args.duration / interval))

    for i in range(n):
        # 真串口用墙钟，干跑用虚拟时间（这样 --raw 能高速管道给 sts，也能模拟掉线）
        t = (time.time() - t0) if ser else (i * interval)
        offline = args.offline_after > 0 and t >= args.offline_after
        if not offline:
            ok += args.ok_step
        if random.random() < args.bad_rate:
            bad += 1
        if random.random() < args.drop_rate:
            drop += 1

        line = make_sts(seq, 0 if offline else 1, 1 if offline else 0, ok, bad, drop)
        if ser:
            ser.write(line.encode("ascii"))
            ser.flush()
        elif args.raw:
            print(line.strip())
        else:
            state = "断开" if offline else "在线"
            print(f"  {t:6.2f}s  {line.strip()}   # {state} ok={ok} bad={bad} drop={drop}")

        seq += 1
        if ser:
            time.sleep(interval)

    if ser:
        ser.close()
    msg = f"[sts-sim] 共 {n} 帧，用时 {time.time()-t0:.1f}s"
    print(msg, file=sys.stderr) if args.raw else print(msg)
    return 0


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ESP32↔STM32 指令帧工具")
    sub = ap.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("sim", help="模拟 ESP32 发帧")
    p1.add_argument("--port", default="")
    p1.add_argument("--baud", type=int, default=115200)
    p1.add_argument("--hz", type=float, default=10.0)
    p1.add_argument("--dry-run", action="store_true", help="只打印，不接串口")
    p1.set_defaults(func=cmd_sim)

    p2 = sub.add_parser("decode", help="解码收到的帧")
    p2.add_argument("--port", default="")
    p2.add_argument("--baud", type=int, default=115200)
    p2.add_argument("--stdin", action="store_true")
    p2.add_argument("--duration", type=float, default=10.0, help="0=一直跑")
    p2.set_defaults(func=cmd_decode)

    p3 = sub.add_parser("selftest", help="编解码自检（不用硬件）")
    p3.set_defaults(func=cmd_selftest)

    p4 = sub.add_parser("sts", help="解码 STM32 上行 $STS 回执")
    p4.add_argument("--port", default="")
    p4.add_argument("--baud", type=int, default=115200)
    p4.add_argument("--stdin", action="store_true")
    p4.add_argument("--duration", type=float, default=10.0, help="0=一直跑")
    p4.add_argument("-v", "--verbose", action="store_true", help="每帧都打印计数增量")
    p4.set_defaults(func=cmd_sts)

    p5 = sub.add_parser("sts-sim", help="伪造 STM32 发 $STS（测我方解析器）")
    p5.add_argument("--port", default="")
    p5.add_argument("--baud", type=int, default=115200)
    p5.add_argument("--hz", type=float, default=2.0, help="协议要求 2 Hz")
    p5.add_argument("--duration", type=float, default=5.0)
    p5.add_argument("--lines", type=int, default=0, help=">0 时按帧数跑，忽略 duration")
    p5.add_argument("--ok-step", type=int, default=5, help="每帧 ok 自增（10Hz/2Hz=5）")
    p5.add_argument("--bad-rate", type=float, default=0.0, help="每帧发生坏帧的概率")
    p5.add_argument("--drop-rate", type=float, default=0.0, help="每帧发生跳变的概率")
    p5.add_argument("--offline-after", type=float, default=0.0, help="多少秒后模拟掉线（0=不掉）")
    p5.add_argument("--dry-run", action="store_true", help="只打印，不接串口")
    p5.add_argument("--raw", action="store_true", help="dry-run 时只打印裸帧，可管道给 sts")
    p5.set_defaults(func=cmd_sts_sim)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
