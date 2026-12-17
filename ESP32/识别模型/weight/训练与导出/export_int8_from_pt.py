#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export_int8_from_pt.py —— 从一个已训好的 .pt 单独导出**全整数** int8 tflite

为什么不等 `train_zone2_offline.py` 里的导出
--------------------------------------------
本轮的 A2 训练跑到第 24 个 epoch 后，父进程的 stdout 管道被断（后台作业的壳先退出了），
脚本在打印 `[train] best →` 时抛 BrokenPipeError 直接死掉 —— **训练产物完好**
（`runs\\zone2_blA2\\weights\\best.pt`），只是没走到 val / export。
所以补一个"只做导出"的入口，参数和 `train_zone2_offline.py` 里那段完全一致
（`imgsz` 同、`int8=True`、`data` 用同一份 data.yaml，保证量化校准集一致）。

用法
----
    python pc\\export_int8_from_pt.py --pt runs\\zone2_blA2\\weights\\best.pt ^
        --data dataset\\zone2_bl_A2\\data.yaml --imgsz 128 ^
        --out weights\\zone2_int8_full_128.A2.tflite
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

# 本脚本四个参数都是必填（--pt/--data/--imgsz/--out），不需要推导项目根
HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    pt = Path(args.pt).resolve()
    data = Path(args.data).resolve()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[exp] {pt}  imgsz={args.imgsz} int8=True data={data}", flush=True)
    prod = Path(YOLO(str(pt)).export(format="tflite", imgsz=args.imgsz, int8=True,
                                     data=str(data)))
    cands = sorted(prod.parent.rglob("*_full_integer_quant.tflite"))
    if not cands:
        raise SystemExit(f"没找到 *_full_integer_quant.tflite（{prod.parent}）")
    shutil.copy2(cands[0], out)
    print(f"[exp] {cands[0].name} -> {out}  {out.stat().st_size} B  "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
