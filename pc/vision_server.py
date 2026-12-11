#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PC 端视觉服务：接收 ESP32 图像 → 检测木块 → 换算场地坐标 → 回传结果。

用法：
    # 默认：TCP 连 ESP 热点 192.168.4.1:8888，YOLO 权重 weights/blocks.pt
    python vision_server.py --weights ../weights/blocks.pt --display

    # 联调：先在本机用模拟器跑通（另开一个终端）
    python simulate_esp.py --transport tcp

    # UDP 模式
    python vision_server.py --transport udp --port 9998
    python simulate_esp.py --transport udp --target 127.0.0.1:9998

    # 没有训练权重时，用颜色基线先跑通链路
    python vision_server.py --backend color --display

输出（发给 ESP）：
    $RV,<frame>,<n>,<x>,<y>,<c>,...*<xor>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import Frame, TcpClient, UdpServer  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


# ================================================================ 检测器
class BaseDetector:
    def detect(self, img: np.ndarray) -> list[dict]:
        """返回 [{'x1','y1','x2','y2','conf'}]，坐标是图像像素。"""
        raise NotImplementedError


class YoloDetector(BaseDetector):
    def __init__(self, weights: str, conf: float, iou: float, imgsz: int, device: str):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.names = dict(self.model.names or {})
        # 预热，避免第一帧耗时抖动
        self.model.predict(
            np.zeros((imgsz, imgsz, 3), np.uint8),
            imgsz=imgsz, conf=conf, device=device, verbose=False,
        )

    def detect(self, img: np.ndarray) -> list[dict]:
        res = self.model.predict(
            img, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            device=self.device, verbose=False,
        )[0]
        out = []
        if res.boxes is None:
            return out
        for box, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = (float(v) for v in box)
            out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": float(cf)})
        return out


class ColorDetector(BaseDetector):
    """颜色基线：蓝色场地内找“非蓝”的方块。

    没训练数据时先把整条链路跑通；正式比赛用 YOLO，颜色只做兜底/交叉校验。
    """

    def __init__(self, min_area: int = 400, max_area: int = 80000):
        self.min_area = min_area
        self.max_area = max_area
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, img: np.ndarray) -> list[dict]:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = img.shape[:2]

        # 1) 蓝色场地
        blue = cv2.inRange(hsv, (90, 60, 40), (135, 255, 255))
        blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, self.k_close)
        cnts, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        field = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(field) < 0.02 * w * h:
            return []
        field_mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(field_mask, [field], -1, 255, -1)

        # 2) 木块：暖色（木色）+ 低饱和（浅色/白色）
        wood = cv2.inRange(hsv, (5, 40, 40), (35, 255, 255))
        pale = cv2.inRange(hsv, (0, 0, 90), (180, 55, 255))
        cand = cv2.bitwise_or(wood, pale)
        cand = cv2.bitwise_and(cand, field_mask)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, self.k_open)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, self.k_close)

        num, _labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        out = []
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if not (self.min_area <= area <= self.max_area):
                continue
            if bh == 0:
                continue
            aspect = bw / bh
            if not (0.55 <= aspect <= 1.8):
                continue
            fill = area / float(bw * bh)          # 方块填充率应接近 1
            if fill < 0.55:
                continue
            conf = float(min(0.99, 0.55 + 0.3 * fill + 0.1 * (1.0 - abs(aspect - 1.0))))
            out.append({"x1": float(x), "y1": float(y), "x2": float(x + bw),
                        "y2": float(y + bh), "conf": conf})
        return out


# ================================================================ 坐标
def load_homography(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    H = np.array(data["H"], dtype=np.float64).reshape(3, 3)
    print(f"[calib] 已加载单应矩阵 {p}", flush=True)
    return H


def to_field_mm(box: dict, H: np.ndarray | None, mm_per_px: float) -> tuple[float, float]:
    """用木块底面中心做透视变换（抓取点）。"""
    cx = (box["x1"] + box["x2"]) / 2.0
    cy = box["y2"]                                   # 底面中心
    if H is None:
        return cx * mm_per_px, cy * mm_per_px
    p = H @ np.array([cx, cy, 1.0])
    if abs(p[2]) < 1e-9:
        return cx * mm_per_px, cy * mm_per_px
    return float(p[0] / p[2]), float(p[1] / p[2])


# ================================================================ 回包
def make_reply(frame_id: int, blocks: list[dict], fmt: str = "line", proc_ms: float = 0.0) -> bytes:
    if fmt == "json":
        payload = {
            "frame": frame_id,
            "n": len(blocks),
            "blocks": [{"x": b["x"], "y": b["y"], "c": b["c"]} for b in blocks],
            "ms": round(proc_ms, 1),
        }
        return (json.dumps(payload, separators=(",", ":")) + "\n").encode("ascii")

    n = len(blocks)
    body = f"$RV,{frame_id},{n}"
    for b in blocks:
        body += f",{b['x']},{b['y']},{b['c']}"
    cs = 0
    for ch in body[1:]:
        cs ^= ord(ch)
    return f"{body}*{cs:02X}\n".encode("ascii")


# ================================================================ 主服务
class VisionServer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.detector = self._build_detector()
        self.H = load_homography(args.calib)
        if self.H is None:
            print("[calib] 未加载标定，输出为像素×缩放系数（仅用于联调）", flush=True)
        self.latencies: deque[float] = deque(maxlen=120)
        self.frames = 0
        self.started = time.time()
        self.log_fh = open(args.jsonl, "a", encoding="utf-8") if args.jsonl else None
        self.save_dir = Path(args.save_dir) if args.save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            print(f"[rec] 采帧到 {self.save_dir}（每 {args.save_every} 帧存一张）", flush=True)
        self.rx = self._build_receiver()

    def _build_detector(self) -> BaseDetector:
        backend = self.args.backend
        if backend == "auto":
            backend = "yolo" if Path(self.args.weights).exists() else "color"
        if backend == "yolo":
            print(f"[det] YOLO 权重 {self.args.weights}", flush=True)
            return YoloDetector(self.args.weights, self.args.conf, self.args.iou,
                                self.args.imgsz, self.args.device)
        print("[det] 颜色基线（无权重时的临时方案）", flush=True)
        return ColorDetector(self.args.min_area, self.args.max_area)

    def _build_receiver(self):
        if self.args.transport == "tcp":
            return TcpClient(self.args.host, self.args.port)
        return UdpServer(self.args.port)

    def run(self) -> None:
        print(f"[srv] 传输 {self.args.transport}，等待图像帧 ...", flush=True)
        try:
            while True:
                frame = self.rx.poll(0.5)
                if frame is None:
                    continue
                self.handle(frame)
        except KeyboardInterrupt:
            print("\n[srv] 退出", flush=True)
        finally:
            self.rx.close()
            if self.log_fh:
                self.log_fh.close()

    def handle(self, frame: Frame) -> None:
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return

        raw = self.detector.detect(img)
        blocks = []
        for b in sorted(raw, key=lambda d: -d["conf"])[: self.args.max_blocks]:
            if b["conf"] < self.args.conf_min:
                continue
            x, y = to_field_mm(b, self.H, self.args.mm_per_px)
            blocks.append({"x": int(round(x)), "y": int(round(y)),
                           "c": int(round(b["conf"] * 100)), "box": b})

        proc_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies.append(proc_ms)
        self.frames += 1

        reply = make_reply(frame.frame_id, blocks, self.args.reply_format, proc_ms)
        self.rx.send(reply, frame)

        if self.args.display:
            self.render(img, blocks, proc_ms, frame.frame_id)

        if self.save_dir and self.frames % max(1, self.args.save_every) == 0:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                buf.tofile(str(self.save_dir / f"f{frame.frame_id:06d}.jpg"))

        if self.log_fh:
            self.log_fh.write(json.dumps({
                "t": round(time.time(), 3), "frame": frame.frame_id,
                "n": len(blocks), "ms": round(proc_ms, 1),
                "blocks": [{k: b[k] for k in ("x", "y", "c")} for b in blocks],
            }, ensure_ascii=False) + "\n")
            self.log_fh.flush()

        if self.args.print_every and self.frames % self.args.print_every == 0:
            fps = self.frames / max(time.time() - self.started, 1e-6)
            p50 = float(np.median(self.latencies)) if self.latencies else 0.0
            print(f"[stat] 帧 {self.frames}  处理 {proc_ms:5.1f} ms  "
                  f"中位 {p50:5.1f} ms  吞吐 {fps:4.1f} fps  检出 {len(blocks)}",
                  flush=True)
        elif self.args.verbose:
            print(f"[srv] frame {frame.frame_id}: {len(blocks)} 块, {proc_ms:.1f} ms", flush=True)

    def render(self, img: np.ndarray, blocks: list[dict], proc_ms: float, fid: int) -> None:
        for b in blocks:
            box = b["box"]
            p1 = (int(box["x1"]), int(box["y1"]))
            p2 = (int(box["x2"]), int(box["y2"]))
            cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
            label = f"{b['c']/100:.2f} ({b['x']},{b['y']})mm"
            cv2.putText(img, label, (p1[0], max(15, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"frame {fid}  {proc_ms:.0f} ms  blocks {len(blocks)}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("robot_vision", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise KeyboardInterrupt


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PC 视觉服务", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--transport", choices=["tcp", "udp"], default="tcp")
    p.add_argument("--host", default="192.168.4.1", help="TCP 模式下 ESP 的地址")
    p.add_argument("--port", type=int, default=0, help="TCP 默认 8888，UDP 默认 9998")
    p.add_argument("--backend", choices=["auto", "yolo", "color"], default="auto")
    p.add_argument("--weights", default="../weights/blocks.pt")
    p.add_argument("--conf", type=float, default=0.5, help="YOLO 置信度阈值")
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--conf-min", type=float, default=0.5, help="下发到 ESP 的最低置信度")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--max-blocks", type=int, default=8)
    p.add_argument("--calib", default="calib.json", help="单应矩阵文件")
    p.add_argument("--mm-per-px", type=float, default=1.0, help="未标定时的兜底比例")
    p.add_argument("--min-area", type=int, default=400)
    p.add_argument("--max-area", type=int, default=80000)
    p.add_argument("--reply-format", choices=["line", "json"], default="line")
    p.add_argument("--display", action="store_true", help="弹出可视化窗口")
    p.add_argument("--jsonl", default="", help="把每帧结果追加写入日志")
    p.add_argument("--save-dir", default="", help="边跑边把帧存下来（做数据集用）")
    p.add_argument("--save-every", type=int, default=5, help="每 N 帧存一张")
    p.add_argument("--print-every", type=int, default=30)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.port == 0:
        args.port = 8888 if args.transport == "tcp" else 9998
    return args


if __name__ == "__main__":
    VisionServer(parse_args()).run()
