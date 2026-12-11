"""train_zone2_offline.py —— 输入尺寸扫描用：训练 + 验证 + 导出全 int8 tflite（离线版）。

和 pc\\train_zone2.py 的关系：
  超参、数据、调用顺序完全照抄 train_zone2.py（同一套 model.train()/model.val()/
  model.export() 参数），只改两件**必须**改的事：

  1. `amp=False`。train_zone2.py 走的是 ultralytics 默认 amp=True，而这台机器**没有可用
     外网**：AMP 自检要先下载 yolo26n.pt（`attempt_download_asset`），实测
     curl 52 / 远端的连接被关掉，即使拿到一个残包也会被 torch.load 判成
     "Corrupt cache ... re-downloading"，于是每次训练都在开头卡几分钟再失败。
     MX250（sm_61 / 2 GB）本来也不缺这点显存，关掉 AMP 只影响混合精度，不影响配方。
  2. 导出产物另存为 `weights\\zone2_int8_full_<imgsz>.tflite`（全整数那份），
     不覆盖 `weights\\zone2_int8.tflite`（320 的历史对照产物）。

用法：
    .venv\\Scripts\\python.exe pc\\train_zone2_offline.py --imgsz 192 --epochs 3 --tag i192
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
RUNS = ROOT / "runs"
BASE_MODEL = ROOT / "yolo_debt" / "weights" / "yolo11n.pt"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="输入尺寸扫描：训练 + 验证 + 全 int8 导出")
    ap.add_argument("--data", default=str(ROOT / "dataset" / "zone2" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    tag = args.tag or f"i{args.imgsz}"
    data = Path(args.data).resolve()
    t0 = time.time()
    print(f"[train] imgsz={args.imgsz} epochs={args.epochs} batch={args.batch} amp=False "
          f"data={data}", flush=True)
    model = YOLO(str(BASE_MODEL))
    model.train(
        data=str(data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        device=args.device, workers=args.workers, plots=False, verbose=False,
        project=str(RUNS), name=f"zone2_{tag}", exist_ok=True,
        amp=False,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    train_min = (time.time() - t0) / 60
    print(f"[train] best → {best}  ({train_min:.1f} 分钟)", flush=True)

    m = model.val(data=str(data), imgsz=args.imgsz, device=args.device,
                  plots=False, verbose=False)
    rec = {
        "tag": tag, "imgsz": args.imgsz, "epochs": args.epochs, "batch": args.batch,
        "amp": False, "train_minutes": round(train_min, 1),
        "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print("[val] " + json.dumps({k: rec[k] for k in
                                 ("mAP50", "mAP50_95", "precision", "recall")}), flush=True)

    if not args.no_export:
        print("[export] ultralytics tflite int8 ...", flush=True)
        prod = Path(YOLO(str(best)).export(format="tflite", imgsz=args.imgsz,
                                          int8=True, data=str(data)))
        cands = sorted(prod.parent.rglob("*_full_integer_quant.tflite"))
        if not cands:
            raise SystemExit(f"没找到 *_full_integer_quant.tflite（{prod.parent}）")
        out = WEIGHTS / f"zone2_int8_full_{args.imgsz}.tflite"
        shutil.copy2(cands[0], out)
        rec["tflite_full"] = str(out)
        rec["tflite_bytes"] = out.stat().st_size
        print(f"[export] {cands[0].name} -> {out}  ({out.stat().st_size} 字节)", flush=True)

    rp = RUNS / f"sweep_result_i{args.imgsz}.json"
    rp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[result] {rp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
