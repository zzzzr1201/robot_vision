#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""train_lit.py —— ④ 合成集（③）+ 真实照片（②）合并 → 训练 128 → 导出全整数 int8

超参固定（任务书的硬约束，不要改）：
    2 类、imgsz=128、batch≤8、amp=False、ultralytics 8.4.82、torch 不动

产物
----
    runs\\zone2_lit\\weights\\best.pt
    weights\\zone2_lit_full.tflite        ← 全整数（TFLM 只认这个，不是 dynamic-range 那个）
    runs\\lit\\train_lit.json              ← 指标 + 数据构成
然后必须再跑一次：
    .venv\\Scripts\\python.exe pc\\fix_depthwise.py --src weights\\zone2_lit_full.tflite \\
                                                   --out weights\\zone2_lit.tflite
（yolo11 注意力块里那个分组卷积不改成 DEPTHWISE_CONV_2D，TFLM 会 abort 重启）

用法
----
    .venv\\Scripts\\python.exe pc\\train_lit.py
    .venv\\Scripts\\python.exe pc\\train_lit.py --epochs 3 --tag smoke    # 冒烟
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

# 脚本在 weight/训练与导出/，父目录就是 weight/（模型与产物的根）
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT
RUNS = ROOT / "runs"
BASE_MODEL = ROOT / "yolo11n.pt"


def merge_datasets(parts: list[Path], out: Path) -> Path:
    """把几个 YOLO 目录按前缀合并成一个（syn_ / real_ / *）。"""
    for part in ("train", "val"):
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
    counts = {}
    for src in parts:
        if not (src / "images" / "train").is_dir():
            raise SystemExit(f"缺少数据集：{src}")
        tag = src.name.replace("zone2_lit_", "").replace("zone2_", "")
        n = {"train": 0, "val": 0}
        for part in ("train", "val"):
            for img in sorted((src / "images" / part).glob("*.jpg")):
                lab = src / "labels" / part / f"{img.stem}.txt"
                if not lab.exists():
                    continue
                name = f"{tag}_{img.stem}"
                shutil.copy2(img, out / "images" / part / f"{name}.jpg")
                shutil.copy2(lab, out / "labels" / part / f"{name}.txt")
                n[part] += 1
        counts[src.name] = n
    y = out / "data.yaml"
    y.write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: blue_zone\n  1: red_zone\n", encoding="utf-8")
    print(f"[merge] → {out}  构成为 {json.dumps(counts, ensure_ascii=False)}", flush=True)
    return y


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="lit 数据集训练 + 全整数 int8 导出")
    ap.add_argument("--synth", default=str(ROOT / "dataset" / "zone2_lit_synth"))
    ap.add_argument("--real", default=str(ROOT / "dataset" / "zone2_lit_real_aug"))
    ap.add_argument("--merged", default=str(ROOT / "dataset" / "zone2_lit"))
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-tflite", default="")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--no-merge", action="store_true", help="复用已有的 --merged")
    args = ap.parse_args(argv)

    tag = args.tag or "lit"
    merged_dir = Path(args.merged)
    if not args.no_merge:
        # merge_datasets 返回的就是 data.yaml 的路径，别再拼一次（踩过：
        # 拼成 ...\zone2_lit\data.yaml\data.yaml，ultralytics 报 "does not exist"）
        yaml_path = merge_datasets([Path(args.synth), Path(args.real)], merged_dir)
    else:
        yaml_path = merged_dir / "data.yaml"

    from ultralytics import YOLO

    data = Path(yaml_path).resolve()
    t0 = time.time()
    print(f"[train] data={data} imgsz={args.imgsz} batch={args.batch} epochs={args.epochs} "
          f"amp=False", flush=True)
    model = YOLO(str(BASE_MODEL))
    model.train(data=str(data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                device=args.device, workers=args.workers, plots=False, verbose=False,
                project=str(RUNS), name=f"zone2_{tag}", exist_ok=True, amp=False)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    train_min = (time.time() - t0) / 60
    print(f"[train] best → {best}  ({train_min:.1f} 分钟)", flush=True)

    m = model.val(data=str(data), imgsz=args.imgsz, device=args.device, plots=False,
                  verbose=False)
    rec = dict(tag=tag, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, amp=False,
               train_minutes=round(train_min, 1),
               mAP50=float(m.box.map50), mAP50_95=float(m.box.map),
               precision=float(m.box.mp), recall=float(m.box.mr),
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
               data=str(data))
    print("[val] " + json.dumps({k: rec[k] for k in
                                 ("mAP50", "mAP50_95", "precision", "recall")}), flush=True)

    if not args.no_export:
        print("[export] ultralytics tflite int8（取 full_integer_quant 那份）...", flush=True)
        prod = Path(YOLO(str(best)).export(format="tflite", imgsz=args.imgsz, int8=True,
                                           data=str(data)))
        cands = sorted(prod.parent.rglob("*_full_integer_quant.tflite"))
        if not cands:
            raise SystemExit(f"没找到 *_full_integer_quant.tflite（{prod.parent}）")
        out = Path(args.out_tflite) if args.out_tflite else WEIGHTS / "zone2_lit_full.tflite"
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cands[0], out)
        rec["tflite_full"] = str(out)
        rec["tflite_bytes"] = out.stat().st_size
        print(f"[export] {cands[0].name} -> {out}  ({out.stat().st_size} 字节)", flush=True)

        # 自检：全 int8 + 找到留给 fix_depthwise 的那一个分组卷积
        import numpy as np
        import ai_edge_litert.interpreter as litert
        it = litert.Interpreter(model_path=str(out))
        it.allocate_tensors()
        td = {t["index"]: t for t in it.get_tensor_details()}
        i0, o0 = it.get_input_details()[0], it.get_output_details()[0]
        print(f"[check] in  {list(i0['shape'])} {np.dtype(i0['dtype']).name} "
              f"q={i0['quantization']}", flush=True)
        print(f"[check] out {list(o0['shape'])} {np.dtype(o0['dtype']).name} "
              f"q={o0['quantization']}", flush=True)
        if np.dtype(i0["dtype"]).name != "int8" or np.dtype(o0["dtype"]).name != "int8":
            raise SystemExit("[check] 不是全 int8，TFLM 跑不了")
        grp = []
        for op in it._get_ops_details():
            if op["op_name"] != "CONV_2D":
                continue
            ish = list(td[int(op["inputs"][0])]["shape"])
            fsh = list(td[int(op["inputs"][1])]["shape"])
            if len(ish) == 4 and len(fsh) == 4 and fsh[3] == 1 and fsh[0] == ish[3]:
                grp.append((ish, fsh))
        print(f"[check] 分组卷积（交给 fix_depthwise.py）= {len(grp)} 个 {grp}", flush=True)

    js = RUNS / "lit" / "train_lit.json"
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[result] {js}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
