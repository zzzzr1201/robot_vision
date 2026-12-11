#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""live_view.py —— 电脑上实时显示 ESP32 画面（串口 JPEG 流）

配合 live_cam 固件使用。开一个窗口持续刷新，不抓完再给图。

用法：
    python tools/live_view.py --port COM9
"""
from __future__ import annotations

import argparse
import io
import threading
import time
import tkinter as tk
from tkinter import Label

import serial
from PIL import Image, ImageTk


class State:
    def __init__(self):
        self.jpg: bytes | None = None
        self.frames = 0
        self.fps = 0.0
        self.err = ""


def reader(sp: serial.Serial, st: State, log_path: str):
    buf = b""
    n = 0
    t0 = time.time()
    last_log = 0.0
    while True:
        try:
            chunk = sp.read(8192)
        except Exception as e:
            st.err = f"read fail: {e}"
            break
        if not chunk:
            continue
        buf += chunk
        while True:
            i = buf.find(b"##F ")
            if i < 0:
                buf = buf[-8:] if len(buf) > 8 else buf
                break
            j = buf.find(b"\n", i)
            if j < 0:
                break
            try:
                length = int(buf[i + 4:j])
            except ValueError:
                buf = buf[j + 1:]
                continue
            if len(buf) < j + 1 + length:
                break
            img = buf[j + 1:j + 1 + length]
            buf = buf[j + 1 + length:]
            st.jpg = img
            n += 1
            if n % 10 == 0:
                st.fps = 10.0 / max(1e-3, time.time() - t0)
                t0 = time.time()
            now = time.time()
            if log_path and now - last_log > 2.0:
                last_log = now
                try:
                    with open(log_path, "w", encoding="utf-8") as f:
                        f.write(f"frames={n} fps={st.fps:.1f} last={len(img)}B t={time.strftime('%H:%M:%S')}\n")
                except Exception:
                    pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--log", default="")
    args = ap.parse_args(argv)

    sp = serial.Serial(args.port, args.baud, timeout=0.2)
    sp.reset_input_buffer()

    st = State()
    threading.Thread(target=reader, args=(sp, st, args.log), daemon=True).start()

    root = tk.Tk()
    root.title("ESP32 实时画面")
    root.configure(bg="black")
    root.geometry(f"{args.width}x{args.height + 26}")

    img_label = Label(root, bg="black")
    img_label.pack(fill="both", expand=True)
    status = Label(root, text="等待第一帧…", bg="#1e1e1e", fg="#ddd",
                   anchor="w", font=("Consolas", 10))
    status.pack(fill="x")

    def tick():
        if st.jpg:
            try:
                im = Image.open(io.BytesIO(st.jpg)).convert("RGB")
                im = im.resize((args.width, args.height), Image.BILINEAR)
                photo = ImageTk.PhotoImage(im)
                img_label.configure(image=photo)
                img_label.image = photo
                status.configure(
                    text=f"{st.fps:5.1f} fps   {len(st.jpg):6d} B/frame   frames={st.frames}   "
                         + ("ERR: " + st.err if st.err else "COM9 115200  QVGA")
                )
            except Exception as e:
                status.configure(text=f"解码失败: {e}")
        root.after(35, tick)

    def on_close():
        try:
            sp.close()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    tick()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
