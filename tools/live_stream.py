#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""live_stream.py —— 一屏看"画面 + 识别 + 指令"，并把整轮过程落到电脑上

串口上同时有两类数据（固件 zone2_nav 发出来的）：
    ##F <len>\\n + <JPEG 原始字节> + \\n##E <seq>\\n      ← 实时画面（10 fps）
    其余文本行（[run] / [ctl] / [TX] / [det] / [ev]）  ← 决策过程

页面 http://localhost:8088/
    左：实时画面（车现在看到什么）
    右：**做决策的那一帧**，上面画了选中的蓝框和 yest/e/指令（和 [run] 行一一对应）
    下：HUD + 原始日志
    /stream  /dec  /stat  /logs  /cmd?c=r|x|s|c

落盘（默认 runs\\live\\）：
    live_<时间>.log     串口全部文本行，带毫秒时间戳
    live_<时间>.jsonl   每次决策一行 JSON（识别结果 + 下发的指令 + 耗时）
    dec_<时间>_<f>.jpg  做决策的那一帧（画了框），只存前 80 张，防爆盘

用法：
    & "C:\\Users\\张\\AppData\\Local\\Programs\\Python\\Python312\\python.exe" tools\\live_stream.py --port COM9
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import serial

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except Exception:                                    # 没装 Pillow 也能跑，只是不画框
    HAS_PIL = False

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>区域二 · 识别与指令</title>
<style>
 :root{--hud:#8f8;--bg:#0b0b0b;--line:#1c1c1c}
 html,body{margin:0;height:100%;background:var(--bg);overflow:hidden;
   font-family:Consolas,"Microsoft YaHei",monospace;color:#ddd}
 #wrap{display:flex;height:66vh;background:#000}
 #left,#right{flex:1;position:relative;min-width:0;border-right:1px solid #222}
 #left img,#right img{width:100%;height:100%;object-fit:contain;display:block}
 .tag{position:absolute;left:8px;top:6px;font-size:12px;color:#9cf;
   background:rgba(0,0,0,.55);padding:2px 7px;border-radius:3px}
 #hud{position:absolute;left:8px;bottom:6px;right:8px;font-size:13px;color:var(--hud);
   background:rgba(0,0,0,.55);padding:3px 8px;border-radius:3px;white-space:pre}
 #btns{position:absolute;right:8px;top:6px;display:flex;gap:6px}
 #btns button{background:#1d1d1d;color:#ddd;border:1px solid #444;border-radius:4px;
   padding:4px 10px;font:12px Consolas;cursor:pointer}
 #btns button:hover{background:#2a2a2a}
 #btns .stop{border-color:#a33;color:#f88}
 #logwrap{height:34vh;overflow:hidden;border-top:1px solid #222;background:#070707}
 #log{margin:0;padding:6px 8px;height:100%;overflow-y:auto;font-size:12px;
   line-height:1.35;white-space:pre-wrap;word-break:break-all;color:#c8c8c8}
 .k{color:#7cf}.v{color:#ffd479}.bad{color:#f77}
</style></head>
<body>
<div id="wrap">
  <div id="left"><img src="/stream"><div class="tag">实时画面</div></div>
  <div id="right"><img id="dec"><div class="tag">决策帧（框=选中的蓝区）</div>
    <div id="hud">connecting…</div></div>
  <div id="btns">
    <button onclick="cmd('r')">开始 r</button>
    <button onclick="cmd('s')">状态 s</button>
    <button class="stop" onclick="cmd('x')">停车 x</button>
  </div>
</div>
<div id="logwrap"><pre id="log"></pre></div>
<script>
 const logEl=document.getElementById('log'), hud=document.getElementById('hud'),
       dec=document.getElementById('dec');
 let stick=true, decT=0;
 logEl.addEventListener('scroll',()=>{stick=logEl.scrollTop+logEl.clientHeight>=logEl.scrollHeight-24;});
 setInterval(()=>{fetch('/logs').then(r=>r.text()).then(t=>{
   if(t!==logEl.textContent){logEl.textContent=t;if(stick)logEl.scrollTop=logEl.scrollHeight;}}).catch(()=>{});},400);
 setInterval(()=>{fetch('/stat').then(r=>r.text()).then(t=>hud.textContent=t).catch(()=>{});},500);
 setInterval(()=>{fetch('/decnt').then(r=>r.text()).then(t=>{
   if(t!==decT){decT=t;dec.src='/dec?t='+t;}}).catch(()=>{});},300);
 function cmd(c){fetch('/cmd?c='+c).then(()=>{}).catch(()=>{});}
</script>
</body></html>"""


class State:
    def __init__(self):
        self.jpg = None              # 最新实时帧
        self.seq = 0
        self.frames = collections.OrderedDict()   # seq -> jpeg
        self.dec_jpg = None          # 决策帧（画了框）
        self.dec_ver = 0
        self.hud = {}
        self.lines = collections.deque(maxlen=600)
        self.fps = 0.0
        self.n_win = 0
        self.w0 = time.time()
        self.last_ts = 0.0
        self.err = ""
        self.dec_count = 0


ST = State()
SER = None
LOCK = threading.Lock()
OUT = None
LOG_FH = None
JSON_FH = None
SAVED_DEC = 0


def now_str() -> str:
    return time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"


def add_line(s: str):
    s = s.rstrip("\r\n")
    if not s or s.startswith("##"):
        return
    ST.lines.append(s)
    if LOG_FH:
        try:
            LOG_FH.write(f"{now_str()} {s}\n")
        except Exception:
            pass


KV_RE = re.compile(r"([A-Za-z_]+)=([^\s]+)")


def parse_run(line: str) -> dict | None:
    if not line.startswith("[run]"):
        return None
    kv = dict(KV_RE.findall(line))
    if "f" not in kv:
        return None
    d = {"ts": round(time.time(), 3)}
    for k in ("t", "f", "n", "st", "stop", "dec", "infer", "cmd", "a"):
        if k in kv:
            try:
                d[k] = int(kv[k])
            except ValueError:
                pass
    for k in ("e", "area", "top", "btm", "cf", "cyc"):
        if k in kv:
            try:
                d[k] = float(kv[k])
            except ValueError:
                pass
    d["c"] = kv.get("c", "?")
    for k in ("yest", "lbY"):
        v = kv.get(k, "")
        try:
            d[k] = int(float(v))
        except ValueError:
            pass
    if "trn" in kv and "/" in kv["trn"]:
        c, m = kv["trn"].split("/", 1)
        d["trn_c"], d["trn_ms"] = int(c), int(m.replace("ms", "") or 0)
    box = kv.get("box", "")
    if box.count(",") == 3:
        try:
            d["box"] = [int(x) for x in box.split(",")]
        except ValueError:
            pass
    return d


STATE_NAME = {0: "BOOT 等待", 1: "SNAP 取帧", 2: "ACT 执行", 3: "CONFIRM 复核",
              4: "BENCH 台架", 5: "DONE 成功", 6: "FAIL 失败"}
CMD_NAME = {0: "F 前进", 1: "L 左转", 2: "R 右转", 3: "S 停"}


def draw_decision(jpg: bytes, d: dict) -> bytes:
    if not HAS_PIL or not jpg:
        return jpg
    try:
        im = Image.open(io.BytesIO(jpg)).convert("RGB")
        dr = ImageDraw.Draw(im)
        w, h = im.size
        dr.line([(w // 2, 0), (w // 2, h)], fill=(0, 200, 255), width=1)   # 中线：e=0
        box = d.get("box")
        if box and box[0] >= 0 and box[2] > box[0]:
            col = (0, 255, 0) if d.get("c") != "S" else (255, 200, 0)
            dr.rectangle(box, outline=col, width=2)
            dr.text((box[0] + 2, max(0, box[1] - 11)),
                    f"blue {d.get('cf', 0):.2f}", fill=col)
        txt = (f"t={d.get('t', 0)}ms  {CMD_NAME.get(d.get('cmd', -1), '?')} "
               f"arg={d.get('a', -1)}%  yest={d.get('yest', '?')}mm  "
               f"e={d.get('e', 0):+.2f}  st={STATE_NAME.get(d.get('st', -1), '?')}")
        dr.rectangle([0, h - 14, w, h], fill=(0, 0, 0))
        dr.text((3, h - 13), txt, fill=(0, 255, 120))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return buf.getvalue()
    except Exception:
        return jpg


def on_frame(seq: int, jpg: bytes):
    ST.jpg = jpg
    ST.seq = seq
    ST.last_ts = time.time()
    ST.frames[seq] = jpg
    while len(ST.frames) > 80:
        ST.frames.popitem(last=False)
    ST.n_win += 1
    now = time.time()
    if now - ST.w0 >= 1.0:
        ST.fps = ST.n_win / (now - ST.w0)
        ST.n_win = 0
        ST.w0 = now


def on_run(d: dict):
    """收到一次决策：记 JSON、画决策帧、更新 HUD"""
    global SAVED_DEC
    ST.dec_count += 1
    ST.hud = d
    if JSON_FH:
        try:
            JSON_FH.write(json.dumps(d, ensure_ascii=False) + "\n")
            JSON_FH.flush()
        except Exception:
            pass
    src = ST.frames.get(d.get("f", -1)) or ST.jpg
    if src:
        img = draw_decision(src, d)
        ST.dec_jpg = img
        ST.dec_ver = int(time.time() * 1000)
        if OUT and SAVED_DEC < 80:
            SAVED_DEC += 1
            try:
                p = os.path.join(OUT, f"dec_{time.strftime('%H%M%S')}_{d.get('f', 0):05d}.jpg")
                with open(p, "wb") as f:
                    f.write(img)
            except Exception:
                pass


def reader(port: str, baud: int):
    global SER
    try:
        SER = serial.Serial(port, baud, timeout=0.2)
        SER.reset_input_buffer()
    except Exception as e:
        ST.err = f"open {port} fail: {e}"
        add_line(f"[pc] !! {ST.err}")
        return
    add_line(f"[pc] 串口已打开 {port} {baud}")
    buf = b""
    while True:
        try:
            chunk = SER.read(8192)
        except Exception as e:
            ST.err = f"read fail: {e}"
            return
        if not chunk:
            continue
        buf += chunk
        while True:
            i = buf.find(b"##F ")
            if i < 0:
                if b"\n" in buf:
                    txt, buf = buf.rsplit(b"\n", 1)
                    for s in txt.split(b"\n"):
                        line = s.decode("utf-8", "replace")
                        add_line(line)
                        d = parse_run(line)
                        if d:
                            on_run(d)
                if len(buf) > 8192:
                    add_line(buf.decode("utf-8", "replace"))
                    buf = b""
                break

            head = buf[:i]
            if head:
                for s in head.split(b"\n"):
                    line = s.decode("utf-8", "replace")
                    add_line(line)
                    d = parse_run(line)
                    if d:
                        on_run(d)
            j = buf.find(b"\n", i)
            if j < 0:
                break
            try:
                length = int(buf[i + 4:j])
            except ValueError:
                buf = buf[j + 1:]
                continue
            if len(buf) < j + 1 + length:
                buf = buf[i:]
                break
            img = buf[j + 1:j + 1 + length]
            buf = buf[j + 1 + length:]
            seq = 0
            if buf.startswith(b"\n##E "):
                k = buf.find(b"\n", 1)
                if k > 0:
                    try:
                        seq = int(buf[5:k])
                    except ValueError:
                        seq = 0
                    buf = buf[k + 1:]
            on_frame(seq, img)


def hud_text() -> str:
    d = ST.hud
    if not d:
        base = "等待第一帧决策…（网页点「开始 r」或串口敲 r）"
    else:
        base = (f"{STATE_NAME.get(d.get('st', -1), '?')}   "
                f"指令 {CMD_NAME.get(d.get('cmd', -1), '?')} arg={d.get('a', -1)}%   "
                f"yest={d.get('yest', '?')} mm   e={d.get('e', 0):+.2f}   "
                f"conf={d.get('cf', 0):.2f}   area={d.get('area', 0):.2f}\n"
                f"t={d.get('t', 0)}ms  帧#{d.get('f', 0)}  推理 {d.get('infer', 0)}ms  "
                f"cyc={d.get('cyc', 0):.0f}ms  enter={1 if d.get('stop') else 0}  "
                f"决策数={ST.dec_count}  已存帧={SAVED_DEC}")
    if ST.err:
        base += "  ERR:" + ST.err
    return base


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        return

    def _send(self, body: bytes, ctype="text/plain; charset=utf-8"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if self.path == "/stat":
            self._send(hud_text().encode("utf-8"))
            return
        if self.path == "/decnt":
            self._send(str(ST.dec_ver).encode())
            return
        if self.path == "/logs":
            self._send("\n".join(ST.lines).encode("utf-8"))
            return
        if self.path == "/dec":
            jpg = ST.dec_jpg or ST.jpg
            if not jpg:
                self.send_response(404)
                self.end_headers()
                return
            self._send(jpg, "image/jpeg")
            return
        if self.path.startswith("/cmd"):
            c = ""
            if "c=" in self.path:
                c = self.path.split("c=", 1)[1].split("&")[0]
            if not c:
                self._send(b"bad")
                return
            try:
                if SER and SER.is_open:
                    SER.write((c + "\n").encode())
                    add_line(f"[pc] → {c}")
                    self._send(("sent " + c).encode())
                else:
                    self._send(b"serial not ready")
            except Exception as e:
                self._send(("err " + str(e)).encode())
            return
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while True:
                    jpg = ST.jpg
                    if jpg and jpg is not last:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        last = jpg
                    time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError):
                return
            return
        self.send_response(404)
        self.end_headers()


def main(argv=None) -> int:
    global OUT, LOG_FH, JSON_FH
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--http", type=int, default=8088)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "live"))
    args = ap.parse_args(argv)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    OUT = args.out
    try:
        os.makedirs(OUT, exist_ok=True)
        LOG_FH = open(os.path.join(OUT, f"live_{stamp}.log"), "a", encoding="utf-8")
        JSON_FH = open(os.path.join(OUT, f"live_{stamp}.jsonl"), "a", encoding="utf-8")
        print(f"[live] 记录到 {OUT}\\live_{stamp}.log / .jsonl", flush=True)
    except Exception as e:
        print(f"[live] 落盘目录不可用（只显示不记录）：{e}", flush=True)
        OUT = None

    threading.Thread(target=reader, args=(args.port, args.baud), daemon=True).start()

    srv = ThreadingHTTPServer(("127.0.0.1", args.http), Handler)
    print(f"[live] http://localhost:{args.http}/   (serial {args.port}, PIL={HAS_PIL})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
