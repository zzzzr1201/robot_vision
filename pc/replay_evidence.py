#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
replay_evidence.py —— 把 export_evidence.py 导出的"证据四件套"做成可看/可交的回放产物。

输入（就是 export 落下来的原目录结构）
------------------------------------
    <src>/
      logs/run_001.jsonl     每帧一条记录（固件 snprintf(json,...) 写出）
      logs/cmd_001.jsonl     每 100 ms 一条实际发出的 $CMD 指令
      logs/meta_001.json     本轮元信息（模型、输入尺寸、arena、固件时间戳）
      frames/f00005.jpg      每 5 帧存一张原帧（f%05d.jpg）

run_*.jsonl 的字段以**固件实际写出的**为准（esp32\\zone2_nav\\zone2_nav.ino 里
`snprintf(json, ...)`）：
    t    本轮已过毫秒数（= millis() - g_runStartMs）
    f    帧序号 g_frameSeq（文件名 frames/f%05d.jpg 用的就是这个值）
    n    本帧检出框数（dets 数量）
    cls  dets[0] 的类别：0=蓝区，1=红区，-1=没有框
    conf dets[0] 的置信度
    box  [x0,y0,x1,y1]，320×240 采集像素坐标（dets[0]）
    e    横向误差 (cx-w/2)/(w/2)
    area 蓝区框面积占画面比例
    top  蓝区框上边 y/h
    btm  蓝区框下边 y/h
    yest 由 top 反算的物理纵向位置 mm
    cmd  决策级指令名 F/L/R/S
    arg  决策级参数（转向强度或直行强度）
    enter 1=进入判定当前成立（g_enterT0 已置位）
    stop  1=进入判定已连续满足 ≥2 s（停稳）
    inf   1=这一帧真的做了推理
    ims   这一帧的推理耗时 ms（没推理则为 0）

cmd_*.jsonl 的字段（固件 drainCmdEvidence()）：
    {"t":<ms>,"line":"$CMD,<seq>,<NAME>,<arg>"}

产物
----
    <out>/frames_annotated/run_001_f00005.png   每帧画检测框+指令+时间戳
    <out>/replay_run_001.mp4                    上面的帧串成视频（没 opencv 就跳过）
    <out>/cmd_timeline_run_001.png              指令随时间变化曲线（标出进入判定/停稳时刻）
    <out>/summary.json                          摘要数据的机器可读版
    <out>/summary.txt                           摘要的纯文本版

用法示例
--------
    # 回放刚导出的证据（默认产物写在 <src>\\replay\\）
    .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src runs\\evidence_20261125_120000

    # 只要终端摘要，不画图（很快）
    .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src <dir> --summary-only

    # 指定目录、放大 3 倍、不生成 mp4
    .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src <dir> --out <dir>\\replay --scale 3 --no-video

    # 目录里有多轮 run，只回放第 1 轮
    .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src <dir> --only-run 1

退出码：0 成功 / 1 有 run 回放失败 / 2 输入目录不对（没找到 run_*.jsonl）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def _setup_console() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty():
                s.reconfigure(encoding="utf-8", errors="replace")
            else:
                s.reconfigure(errors="replace")
        except Exception:
            pass


_setup_console()

# 固件 cmdName()：0=F 1=L 2=R 其它=S
CMD_ORDER = {"S": 0, "F": 1, "L": 2, "R": 3}
CMD_DESC = {"S": "停车", "F": "直行", "L": "左转", "R": "右转"}
CLS_NAME = {0: "蓝区", 1: "红区"}

# 中文字体（画在帧上 / matplotlib 都要用；找不到就退化，绝不因字体崩掉）
CJK_FONTS = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\Deng.ttf",
]


def find_cjk_font() -> Optional[str]:
    for p in CJK_FONTS:
        if os.path.exists(p):
            return p
    return None


# =====================================================================
# 1. 读证据
# =====================================================================
@dataclass
class FrameRec:
    """一条 run_*.jsonl 记录（字段名与固件一致）。"""
    t: int
    f: int
    n: int
    cls: int
    conf: float
    box: Tuple[float, float, float, float]
    e: float
    area: float
    top: float
    btm: float
    yest: float
    cmd: str
    arg: int
    enter: int
    stop: int
    inf: int
    ims: int


def parse_run_line(obj: dict) -> FrameRec:
    box = obj.get("box") or [0, 0, 0, 0]
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        box = [0, 0, 0, 0]
    return FrameRec(
        t=int(obj.get("t", 0)), f=int(obj.get("f", 0)), n=int(obj.get("n", 0)),
        cls=int(obj.get("cls", -1)), conf=float(obj.get("conf", 0.0)),
        box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
        e=float(obj.get("e", 0.0)), area=float(obj.get("area", 0.0)),
        top=float(obj.get("top", 0.0)), btm=float(obj.get("btm", 0.0)),
        yest=float(obj.get("yest", 0.0)), cmd=str(obj.get("cmd", "S")),
        arg=int(obj.get("arg", 0)), enter=int(obj.get("enter", 0)),
        stop=int(obj.get("stop", 0)), inf=int(obj.get("inf", 0)),
        ims=int(obj.get("ims", 0)),
    )


def load_run(path: str) -> Tuple[List[FrameRec], List[int]]:
    """读 run_*.jsonl；返回 (记录表, 坏行行号)。"""
    recs: List[FrameRec] = []
    bad: List[int] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:                      # noqa: BLE001
                bad.append(i)
                continue
            if isinstance(obj, dict):
                recs.append(parse_run_line(obj))
            else:
                bad.append(i)
    return recs, bad


@dataclass
class CmdRec:
    t: int
    name: str
    arg: int
    seq: int = -1


def parse_cmd_line(obj: dict) -> Optional[CmdRec]:
    """{"t":<ms>,"line":"$CMD,<seq>,<NAME>,<arg>"} -> CmdRec。"""
    t = int(obj.get("t", 0))
    line = str(obj.get("line", ""))
    m = re.match(r"^\$CMD,(\d+),([A-Za-z]+),(-?\d+)$", line.strip())
    if not m:
        return None
    return CmdRec(t=t, seq=int(m.group(1)), name=m.group(2), arg=int(m.group(3)))


def load_cmds(path: str) -> List[CmdRec]:
    out: List[CmdRec] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:                      # noqa: BLE001
                continue
            r = parse_cmd_line(obj)
            if r is not None:
                out.append(r)
    return out


def find_runs(logs_dir: str) -> List[Dict[str, str]]:
    """找出 logs 目录里的每一轮 run（run_*.jsonl + 配套 cmd/meta）。"""
    runs: List[Dict[str, str]] = []
    if not os.path.isdir(logs_dir):
        return runs
    for name in sorted(os.listdir(logs_dir)):
        m = re.match(r"^run_(\d+)\.jsonl$", name)
        if not m:
            continue
        idx = m.group(1)
        runs.append({
            "index": idx,
            "run": os.path.join(logs_dir, name),
            "cmd": os.path.join(logs_dir, f"cmd_{idx}.jsonl"),
            "meta": os.path.join(logs_dir, f"meta_{idx}.json"),
        })
    return runs


# =====================================================================
# 2. 统计
# =====================================================================
def cmd_segments(recs: Sequence[FrameRec]) -> List[Tuple[str, int, int, int]]:
    """决策级指令分段：[(cmd, arg, t_start, t_end)]，用于摘要里的"指令序列"。"""
    segs: List[Tuple[str, int, int, int]] = []
    for r in recs:
        if segs and segs[-1][0] == r.cmd and segs[-1][1] == r.arg:
            segs[-1] = (segs[-1][0], segs[-1][1], segs[-1][2], r.t)
        else:
            segs.append((r.cmd, r.arg, r.t, r.t))
    return segs


def first_time(recs: Sequence[FrameRec], key: str) -> Optional[FrameRec]:
    for r in recs:
        if int(getattr(r, key)) == 1:
            return r
    return None


def summarize(recs: Sequence[FrameRec], cmds: Sequence[CmdRec], idx: str) -> Dict[str, object]:
    n = len(recs)
    if n == 0:
        return {"run": idx, "records": 0}

    t0, t1 = recs[0].t, recs[-1].t
    det = [r for r in recs if r.n > 0]
    cls_counter = Counter(r.cls for r in det)
    infer_frames = [r for r in recs if r.inf]
    ims = [r.ims for r in infer_frames if r.ims > 0]

    segs = cmd_segments(recs)
    switches = max(0, len(segs) - 1)

    # 10 Hz 实际指令流的切换次数（两次发送之间 name 或 arg 变了就算一次）
    cmd_sw = 0
    for a, b in zip(cmds, cmds[1:]):
        if a.name != b.name or a.arg != b.arg:
            cmd_sw += 1

    enter_rec = first_time(recs, "enter")
    stop_rec = first_time(recs, "stop")
    # "进入判定中断"次数：enter 1 -> 0（固件会重新计时）
    interrupts = 0
    for a, b in zip(recs, recs[1:]):
        if a.enter == 1 and b.enter == 0:
            interrupts += 1
    final = recs[-1]

    return {
        "run": idx,
        "records": n,
        "t_start_ms": t0,
        "t_end_ms": t1,
        "duration_s": round((t1 - t0) / 1000.0, 2),
        "det_frames": len(det),
        "det_ratio": round(len(det) / n, 4),
        "cls_counts": {str(k): v for k, v in sorted(cls_counter.items())},
        "no_det_frames": sum(1 for r in recs if r.n <= 0),
        "infer_frames": len(infer_frames),
        "ims_avg_ms": round(sum(ims) / len(ims), 1) if ims else 0,
        "ims_min_ms": min(ims) if ims else 0,
        "ims_max_ms": max(ims) if ims else 0,
        "cmd_stream": {
            "count": len(cmds),
            "first_t_ms": cmds[0].t if cmds else None,
            "last_t_ms": cmds[-1].t if cmds else None,
            "name_counts": dict(Counter(c.name for c in cmds)),
        },
        "cmd_segments": [
            {"cmd": s[0], "arg": s[1], "t0_ms": s[2], "t1_ms": s[3],
             "dur_s": round((s[3] - s[2]) / 1000.0, 2)} for s in segs
        ],
        "cmd_switch_decisions": switches,
        "cmd_switch_sent_10hz": cmd_sw,
        "cmd_sent_count": len(cmds),
        "enter_t_ms": enter_rec.t if enter_rec else None,
        "enter_t_s": round(enter_rec.t / 1000.0, 2) if enter_rec else None,
        "enter_f": enter_rec.f if enter_rec else None,
        "stop_t_ms": stop_rec.t if stop_rec else None,
        "stop_t_s": round(stop_rec.t / 1000.0, 2) if stop_rec else None,
        "stop_f": stop_rec.f if stop_rec else None,
        "enter_interrupts": interrupts,
        "final": {
            "t_ms": final.t, "f": final.f, "cmd": final.cmd, "arg": final.arg,
            "enter": final.enter, "stop": final.stop,
            "stopped_ok": bool(final.enter == 1 and final.stop == 1),
        },
    }


def print_summary(s: Dict[str, object], meta: Optional[dict], recs: Sequence[FrameRec],
                  cmds: Sequence[CmdRec] = ()) -> None:
    """终端摘要（这是给人看的那份，机器可读版在 summary.json）。"""
    idx = s["run"]
    print("", flush=True)
    print("=" * 66, flush=True)
    print(f"证据回放摘要  run {idx}", flush=True)
    print("=" * 66, flush=True)
    if meta:
        print(f"  固件构建        : {meta.get('fw_build', '?')}   推理栈={meta.get('infer', '?')}",
              flush=True)
        print(f"  模型/输入/arena : {meta.get('model', '?')} @ input={meta.get('input', '?')}，"
              f"arena={meta.get('arena', '?')} B（{meta.get('arena_at', '?')}），"
              f"每 {meta.get('infer_every', '?')} 帧推理一次", flush=True)
    if s.get("records", 0) == 0:
        print("  !! 这个 run 没有任何记录", flush=True)
        return
    print(f"  总帧数(记录)    : {s['records']}    时间跨度 {s['duration_s']} s"
          f"（t={s['t_start_ms']} → {s['t_end_ms']} ms）", flush=True)
    print(f"  有检测的帧      : {s['det_frames']}（{s['det_ratio'] * 100:.1f}%），"
          f"无检测 {s['no_det_frames']} 帧", flush=True)
    cc = s["cls_counts"]
    if cc:
        parts = [f"{CLS_NAME.get(int(k), '未知' + k)}(cls={k}) {v} 帧" for k, v in cc.items()]
        print("  类别分布        : " + "，".join(parts), flush=True)
    else:
        print("  类别分布        : （一帧都没检出）", flush=True)
    print(f"  真推理帧        : {s['infer_frames']} 帧，"
          f"单帧推理 {s['ims_min_ms']}~{s['ims_max_ms']} ms（平均 {s['ims_avg_ms']} ms）",
          flush=True)
    print(f"  指令切换次数    : 决策级 {s['cmd_switch_decisions']} 次",
          flush=True)
    print(f"                    实际发出(10 Hz) {s['cmd_switch_sent_10hz']} 次 / 共 "
          f"{s['cmd_sent_count']} 条", flush=True)
    cs = s.get("cmd_stream") or {}
    if cs.get("count"):
        nm = cs.get("name_counts", {})
        dist = "，".join(f"{k} {v} 条" for k, v in sorted(nm.items()))
        print(f"  10 Hz 指令流    : 覆盖 t={cs['first_t_ms'] / 1000.0:.2f}~"
              f"{cs['last_t_ms'] / 1000.0:.2f}s；分布 {dist}", flush=True)
        # cmd_*.jsonl 和 run_*.jsonl 不同步是很重要的诊断信息（ring 溢出/文件没 flush）
        if cs["last_t_ms"] + 5000 < s["t_end_ms"]:
            print(f"      ⚠ 指令流只记到 {cs['last_t_ms'] / 1000.0:.2f}s，"
                  f"而 run 记到 {s['t_end_ms'] / 1000.0:.2f}s —— 后半段没有指令记录"
                  f"（多半是 CMD_RING 溢出丢条目，或文件还没 flush 就断电了）", flush=True)
    else:
        print("  10 Hz 指令流    : 没有 cmd_*.jsonl（画不出实际发出的指令曲线，"
              "只能用决策级指令）", flush=True)
    print("  决策级指令序列  :", flush=True)
    for seg in s["cmd_segments"]:
        nm = CMD_DESC.get(seg["cmd"], "?")
        print(f"      t={seg['t0_ms'] / 1000.0:7.2f}~{seg['t1_ms'] / 1000.0:7.2f}s  "
              f"{seg['cmd']}({nm}) arg={seg['arg']}  {seg['dur_s']}s", flush=True)
    if s["enter_t_s"] is None:
        print("  进入判定成立    : **从未成立**（这一轮没进蓝区）", flush=True)
    else:
        print(f"  进入判定成立    : t={s['enter_t_s']} s（f={s['enter_f']}）", flush=True)
    if s["stop_t_s"] is None:
        print("  停稳 2 秒       : **从未达成**（进入判定没连续保持 2 s）", flush=True)
    else:
        print(f"  停稳 2 秒       : t={s['stop_t_s']} s（f={s['stop_f']}）"
              f"，距进入判定 {round((s['stop_t_ms'] - s['enter_t_ms']) / 1000.0, 2)} s", flush=True)
    if s["enter_interrupts"]:
        print(f"  进入判定中断    : {s['enter_interrupts']} 次（固件会重新计时）", flush=True)
    fin = s["final"]
    flag = "是" if fin["stopped_ok"] else "否"
    print(f"  最终是否停稳    : {flag}（最后一条 t={fin['t_ms']} ms f={fin['f']} "
          f"cmd={fin['cmd']} arg={fin['arg']} enter={fin['enter']} stop={fin['stop']}）",
          flush=True)
    if recs:
        print(f"  最后一次观测    : e={recs[-1].e:+.2f} area={recs[-1].area:.3f} "
              f"btm={recs[-1].btm:.3f} yest={recs[-1].yest:+.0f} mm", flush=True)


# =====================================================================
# 3. 帧标注（PIL；320×240 太小，默认放大 2 倍再写字）
# =====================================================================
class FrameAnnotator:
    def __init__(self, scale: int = 2):
        from PIL import Image, ImageDraw, ImageFont   # noqa: F401

        self.Image = Image
        self.ImageDraw = ImageDraw
        self.ImageFont = ImageFont
        self.scale = max(1, scale)
        self.font_path = find_cjk_font()
        try:
            self.font = ImageFont.truetype(self.font_path, 13) if self.font_path \
                else ImageFont.load_default()
            self.font_big = ImageFont.truetype(self.font_path, 16) if self.font_path \
                else ImageFont.load_default()
        except Exception:                              # noqa: BLE001
            self.font = ImageFont.load_default()
            self.font_big = self.font
        self.has_cjk = self.font_path is not None

    def _t(self, text: str) -> str:
        """没中文字体时把说明退化成 ASCII，别画一堆方块。"""
        if self.has_cjk:
            return text
        table = {"蓝区": "BLUE", "红区": "RED", "停车": "STOP", "直行": "FWD",
                 "左转": "LEFT", "右转": "RIGHT", "秒": "s", "无检测": "none"}
        for k, v in table.items():
            text = text.replace(k, v)
        return text

    def annotate(self, img_path: str, rec: FrameRec, out_path: str,
                 meta: Optional[dict] = None) -> bool:
        try:
            im = self.Image.open(img_path).convert("RGB")
        except Exception as e:                          # noqa: BLE001
            print(f"    ! 打不开帧 {img_path}: {e}", flush=True)
            return False
        sw, sh = im.size
        S = self.scale
        im = im.resize((sw * S, sh * S), self.Image.NEAREST)
        d = self.ImageDraw.Draw(im)

        # ---- 先铺顶部信息条（半透明黑底），检测框和标签后画，免得被条子盖掉 ----
        lines = [
            f"f={rec.f:5d}  t={rec.t / 1000.0:7.2f}s  {'INFER ' + str(rec.ims) + 'ms' if rec.inf else 'skip'}",
            self._t(f"cmd={rec.cmd} {CMD_DESC.get(rec.cmd, '')}  arg={rec.arg}  "
                    f"enter={rec.enter} stop={rec.stop}"),
            f"e={rec.e:+.2f}  area={rec.area:.3f}  btm={rec.btm:.3f}  yest={rec.yest:+.0f}mm",
        ]
        line_h = 16 if self.has_cjk else 12
        bar_h = line_h * len(lines) + 6
        overlay = self.Image.new("RGBA", im.size, (0, 0, 0, 0))
        od = self.ImageDraw.Draw(overlay)
        od.rectangle([0, 0, im.size[0], bar_h], fill=(0, 0, 0, 165))
        im = self.Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
        d = self.ImageDraw.Draw(im)
        y = 3
        for i, ln in enumerate(lines):
            col = (255, 255, 255)
            if i == 1:
                col = (120, 255, 140) if rec.stop else (255, 220, 120)
            d.text((5, y), ln, fill=col, font=self.font)
            y += line_h

        # ---- 检测框（坐标是 320×240 采集像素，乘 scale 即可）----
        if rec.n > 0:
            x0, y0, x1, y1 = [v * S for v in rec.box]
            color = (40, 120, 255) if rec.cls == 0 else (255, 70, 70)
            # 先描一圈黑的再描彩色：蓝框画在蓝垫上、红框画在红垫上都还能看清
            d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(0, 0, 0), width=4)
            d.rectangle([x0, y0, x1, y1], outline=color, width=2)
            label = self._t(f"{CLS_NAME.get(rec.cls, str(rec.cls))} {rec.conf:.2f}")
            tb = d.textbbox((0, 0), label, font=self.font_big)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            # 标签尽量贴在框上方，但别钻到信息条下面去，也别顶出画面右边
            ly = y0 - th - 6
            if ly < bar_h + 2:
                ly = min(y0 + 4, im.size[1] - th - 8)
            lx = min(x0, max(0, im.size[0] - tw - 10))
            d.rectangle([lx, ly, lx + tw + 8, ly + th + 6], fill=color)
            d.text((lx + 4, ly + 2), label, fill=(255, 255, 255), font=self.font_big)

        # ---- 状态角标：进入判定 / 停稳 ----
        if rec.stop:
            tag, bg = self._t("已停稳 2 秒"), (0, 160, 60)
        elif rec.enter:
            tag, bg = self._t("进入判定成立"), (200, 140, 0)
        else:
            tag, bg = None, None
        if tag:
            tb = d.textbbox((0, 0), tag, font=self.font_big)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            bx, by = im.size[0] - tw - 14, im.size[1] - th - 12
            d.rectangle([bx, by, bx + tw + 8, by + th + 6], fill=bg)
            d.text((bx + 4, by + 2), tag, fill=(255, 255, 255), font=self.font_big)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        im.save(out_path, format="PNG")
        return True


def write_video(frames: Sequence[str], out_path: str, fps: float) -> bool:
    """把标注帧串成 mp4（opencv 的 mp4v 编码，不依赖 ffmpeg）。"""
    try:
        import cv2
    except Exception as e:                              # noqa: BLE001
        print(f"    ! 没有 opencv（{e}），跳过 mp4，标注帧已逐张存盘", flush=True)
        return False
    if not frames:
        return False
    first = cv2.imread(frames[0])
    if first is None:
        print("    ! 读不到标注帧，跳过 mp4", flush=True)
        return False
    h, w = first.shape[:2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, max(1.0, fps), (w, h))
    if not vw.isOpened():
        print("    ! VideoWriter 打不开（缺 mp4v 编码器？），跳过 mp4", flush=True)
        return False
    for p in frames:
        img = cv2.imread(p)
        if img is None:
            continue
        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h))
        vw.write(img)
    vw.release()
    return os.path.exists(out_path) and os.path.getsize(out_path) > 0


# =====================================================================
# 4. 指令随时间变化曲线
# =====================================================================
def plot_timeline(run_recs: Sequence[FrameRec], cmds: Sequence[CmdRec],
                  out_path: str, run_idx: str,
                  enter_ms: Optional[int], stop_ms: Optional[int]) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception as e:                              # noqa: BLE001
        print(f"    ! 没有 matplotlib（{e}），跳过曲线图", flush=True)
        return False

    fp = find_cjk_font()
    if fp:
        try:
            font_manager.fontManager.addfont(fp)
            matplotlib.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=fp).get_name()]
        except Exception:                               # noqa: BLE001
            pass
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle(f"指令随时间变化  run {run_idx}（cmd = 实际发出的 10 Hz 指令，arg = 指令参数）",
                 fontsize=13)

    # ---- 上：cmd 状态阶梯图 ----
    if cmds:
        xs = [c.t / 1000.0 for c in cmds]
        ys = [CMD_ORDER.get(c.name, 0) for c in cmds]
        ax1.step(xs, ys, where="post", color="#1f77b4", linewidth=1.3, label="实际发出指令")
    elif run_recs:
        xs = [r.t / 1000.0 for r in run_recs]
        ys = [CMD_ORDER.get(r.cmd, 0) for r in run_recs]
        ax1.step(xs, ys, where="post", color="#1f77b4", linewidth=1.3, label="决策级指令")

    # 决策级指令点（能看到"决策"和"实际发出"的差别）
    if run_recs:
        ax1.plot([r.t / 1000.0 for r in run_recs],
                 [CMD_ORDER.get(r.cmd, 0) for r in run_recs],
                 linestyle="none", marker=".", markersize=4, color="#d62728",
                 label="决策帧")

    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels(["S(停)", "F(直行)", "L(左)", "R(右)"])
    ax1.set_ylim(-0.4, 3.4)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylabel("指令")
    ax1.legend(loc="upper left", fontsize=9)

    # ---- 下：arg ----
    if cmds:
        ax2.plot([c.t / 1000.0 for c in cmds], [c.arg for c in cmds],
                 color="#2ca02c", linewidth=1.0, label="arg（实际发出）")
    if run_recs:
        ax2.plot([r.t / 1000.0 for r in run_recs], [r.arg for r in run_recs],
                 linestyle="none", marker=".", markersize=4, color="#9467bd",
                 label="arg（决策帧）")
    ax2.set_ylabel("arg")
    ax2.set_xlabel("时间 t (s)   ← 与 run_*.jsonl 的 t 同一时间基准")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)

    # ---- 两条关键竖线 ----
    for ax in (ax1, ax2):
        if enter_ms is not None:
            ax.axvline(enter_ms / 1000.0, color="#ff7f0e", linestyle="--", linewidth=1.6)
        if stop_ms is not None:
            ax.axvline(stop_ms / 1000.0, color="#2ca02c", linestyle="-.", linewidth=1.8)
    if enter_ms is not None:
        ax1.annotate(f"进入判定成立 {enter_ms / 1000.0:.2f}s",
                     xy=(enter_ms / 1000.0, 3.2), xytext=(4, 0), textcoords="offset points",
                     color="#ff7f0e", fontsize=9, va="top")
    if stop_ms is not None:
        ax1.annotate(f"停稳 2 秒 {stop_ms / 1000.0:.2f}s",
                     xy=(stop_ms / 1000.0, 2.6), xytext=(4, 0), textcoords="offset points",
                     color="#2ca02c", fontsize=9, va="top")
    # 一条竖线都没有的时候要说清楚"不是画错了"，否则图看着像空的
    if enter_ms is None:
        ax1.text(0.99, 0.06, "本轮没有进入判定成立（enter 一直是 0）",
                 transform=ax1.transAxes, ha="right", fontsize=10, color="#d62728")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


# =====================================================================
# 5. 单轮回放
# =====================================================================
def replay_one(run_info: dict, frames_dir: str, out_dir: str, args) -> Tuple[bool, dict]:
    idx = run_info["index"]
    recs, bad = load_run(run_info["run"])
    cmds = load_cmds(run_info["cmd"]) if os.path.exists(run_info["cmd"]) else []
    meta = None
    if os.path.exists(run_info["meta"]):
        try:
            with open(run_info["meta"], "r", encoding="utf-8", errors="replace") as fh:
                meta = json.load(fh)
        except Exception:                              # noqa: BLE001
            meta = None

    print(f"\n[run {idx}] 记录 {len(recs)} 条"
          + (f"，坏行 {len(bad)} 条（行号 {bad[:5]}…）" if bad else "，无坏行")
          + (f"，10 Hz 指令 {len(cmds)} 条" if cmds else "，没有 cmd_*.jsonl"), flush=True)

    s = summarize(recs, cmds, idx)
    print_summary(s, meta, recs, cmds)

    if args.summary_only:
        return True, s

    # ---- 帧标注 ----
    ann_dir = os.path.join(out_dir, "frames_annotated")
    ann_paths: List[str] = []
    if recs:
        try:
            ann = FrameAnnotator(scale=args.scale)
        except Exception as e:                          # noqa: BLE001
            print(f"    ! 没装 Pillow（{e}），跳过帧标注", flush=True)
            ann = None
        if ann is not None:
            # 固件每 SAVE_EVERY_FRAMES(=5) 帧存一张，文件名用 g_frameSeq
            matched = 0
            for r in recs:
                src = os.path.join(frames_dir, f"f{r.f:05d}.jpg")
                if not os.path.exists(src):
                    continue
                out_p = os.path.join(ann_dir, f"run{idx}_f{r.f:05d}.png")
                if ann.annotate(src, r, out_p, meta):
                    ann_paths.append(out_p)
                    matched += 1
            saved = sum(1 for n in os.listdir(frames_dir)
                        if re.match(r"^f\d+\.jpg$", n)) if os.path.isdir(frames_dir) else 0
            print(f"    帧标注：{matched} 张（目录里共 {saved} 张 jpg）"
                  + ("，其余帧没落盘（固件每 5 帧存一张、单轮上限 60 张）"
                     if matched < s["records"] else ""), flush=True)

    # ---- mp4 ----
    video = None
    if ann_paths and not args.no_video:
        video = os.path.join(out_dir, f"replay_run{idx}.mp4")
        if write_video(ann_paths, video, args.fps):
            print(f"    视频：{video}（{len(ann_paths)} 帧 @ {args.fps} fps）", flush=True)
        else:
            video = None

    # ---- 指令曲线 ----
    tl = None
    if not args.no_plot:
        tl = os.path.join(out_dir, f"cmd_timeline_run{idx}.png")
        if not plot_timeline(recs, cmds, tl, idx,
                             s.get("enter_t_ms"), s.get("stop_t_ms")):
            tl = None
        else:
            print(f"    曲线：{tl}", flush=True)

    s["artifacts"] = {
        "frames_annotated": ann_dir if ann_paths else None,
        "n_annotated": len(ann_paths),
        "video": video,
        "cmd_timeline": tl,
    }
    return True, s


# =====================================================================
# 6. 命令行
# =====================================================================
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="replay_evidence.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="回放 export_evidence.py 导出的证据：给每帧画检测框/指令/时间戳，"
                    "画指令随时间变化曲线（标出进入判定成立、停稳 2 秒），并打印终端摘要。",
        epilog=(
            "典型用法：\n"
            "  .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src runs\\evidence_20261125_120000\n"
            "  .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src <dir> --summary-only\n"
            "  .\\.venv\\Scripts\\python.exe pc\\replay_evidence.py --src <dir> --only-run 1 --scale 3\n"
            "\n"
            "字段依据：固件 esp32\\zone2_nav\\zone2_nav.ino 里 snprintf(json, ...) 写出的\n"
            "  t/f/n/cls/conf/box/e/area/top/btm/yest/cmd/arg/enter/stop/inf/ims\n"
            "  cmd_*.jsonl：{\"t\":<ms>,\"line\":\"$CMD,<seq>,<NAME>,<arg>\"}\n"
            "退出码：0 成功 / 1 有 run 回放失败 / 2 输入目录没找到 run_*.jsonl\n"
        ),
    )
    p.add_argument("--src", required=True, metavar="DIR",
                   help="export_evidence.py 导出的目录（里面应有 logs\\ 和 frames\\）")
    p.add_argument("--out", default=None, metavar="DIR",
                   help="回放产物目录（默认 <src>\\replay）")
    p.add_argument("--only-run", default=None, metavar="N",
                   help="只回放第 N 轮（run_NNN.jsonl 的编号），不给就全部回放")
    p.add_argument("--scale", type=int, default=2, metavar="K",
                   help="标注帧放大倍数（默认 2；320×240 上直接写 13px 字太小）")
    p.add_argument("--fps", type=float, default=4.0, metavar="F",
                   help="生成 mp4 的帧率（默认 4；证据帧是每 5 帧一张，不是真实帧率）")
    p.add_argument("--no-video", action="store_true", help="不生成 mp4（只出标注帧和曲线）")
    p.add_argument("--summary-only", action="store_true",
                   help="只打印终端摘要，不产图（很快，先看一眼用这个）")
    p.add_argument("--no-plot", action="store_true", help="不画指令曲线")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)

    src = args.src
    if not os.path.isdir(src):
        print(f"[致命] 目录不存在：{src}", flush=True)
        return 2

    # 兼容 --src 直接指到 logs 目录
    logs_dir = os.path.join(src, "logs")
    frames_dir = os.path.join(src, "frames")
    if not os.path.isdir(logs_dir) and os.path.isdir(src):
        if any(re.match(r"^run_\d+\.jsonl$", n) for n in os.listdir(src)):
            logs_dir = src
            frames_dir = os.path.join(os.path.dirname(os.path.abspath(src)), "frames")

    runs = find_runs(logs_dir)
    if not runs:
        print(f"[致命] {logs_dir} 里没有 run_*.jsonl（先用 export_evidence.py 导出）", flush=True)
        return 2

    if args.only_run is not None:
        want = args.only_run.lstrip("0") or "0"
        runs = [r for r in runs if (r["index"].lstrip("0") or "0") == want]
        if not runs:
            print(f"[致命] 没有 run {args.only_run}", flush=True)
            return 2

    out_dir = args.out or os.path.join(src, "replay")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[回放] 源 {os.path.abspath(src)}", flush=True)
    print(f"[回放] 产物 {os.path.abspath(out_dir)}", flush=True)
    print(f"[回放] 找到 {len(runs)} 轮 run：{[r['index'] for r in runs]}", flush=True)

    all_summaries: List[dict] = []
    rc = 0
    for run_info in runs:
        try:
            ok, s = replay_one(run_info, frames_dir, out_dir, args)
            if not ok:
                rc = 1
            all_summaries.append(s)
        except Exception as e:                          # noqa: BLE001
            import traceback
            print(f"[失败] run {run_info['index']} 回放出错：{type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            rc = 1

    # ---- 落盘摘要 ----
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(all_summaries if len(all_summaries) > 1 else (all_summaries[0] if all_summaries else {}),
                  fh, ensure_ascii=False, indent=2)
    txt_path = os.path.join(out_dir, "summary.txt")
    with open(txt_path, "w", encoding="utf-8") as fh:
        for s in all_summaries:
            fh.write(json.dumps(s, ensure_ascii=False, indent=2) + "\n")

    print("", flush=True)
    print(f"[完成] 摘要 {os.path.join(out_dir, 'summary.json')}", flush=True)
    if not args.summary_only:
        print(f"[完成] 产物在 {os.path.abspath(out_dir)}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
