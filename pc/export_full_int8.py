"""export_full_int8.py —— 把某个 best.pt 按**指定输入尺寸**导出成 TFLM 能跑的全 int8 tflite。

为什么要单独一个脚本（而不是直接用 pc\\train_zone2.py 的导出）：
  1. train_zone2.py 里 export 那一行写死 `int8=True`，产物是 ultralytics 的
     `*_int8.tflite` —— 名字叫 int8，内容其实是 **dynamic-range**（int8 权重 +
     float32 激活），TFLM 直接拒收（"Hybrid models are not supported"）。
     真正全整数的是同目录的 `*_full_integer_quant.tflite`。
  2. 它还固定把产物拷到 `weights\\zone2_int8.tflite`，会把 320 那份历史产物覆盖掉。
     输入尺寸扫描要并排留三份（192/160/128），所以这里写到 `--out` 指定的文件。

这里**不改 train_zone2.py**，只是把它的 export 调用原样复刻一遍（同样的
format="tflite", int8=True, data=...），然后从 best_saved_model 里取全整数那份。

注意：这里**不**打开 disable_group_convolution。yolo11 注意力块里那个分组卷积要留给
pc\\fix_depthwise.py 做定点手术（改成 DEPTHWISE_CONV_2D）；如果这里拆开，会变成
128 路 CONCAT，TFLM 的 kMaxInputNum=10 直接 AllocateTensors 失败。

用法：
    .venv\\Scripts\\python.exe pc\\export_full_int8.py --imgsz 192
        # runs\\zone2_i192\\weights\\best.pt -> weights\\zone2_int8_full_192.tflite
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"


def main() -> int:
    ap = argparse.ArgumentParser(description="按指定 imgsz 导出全 int8 tflite")
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--pt", default="", help="默认 runs\\zone2_i<imgsz>\\weights\\best.pt")
    ap.add_argument("--data", default=str(ROOT / "dataset" / "zone2" / "data.yaml"))
    ap.add_argument("--out", default="", help="默认 weights\\zone2_int8_full_<imgsz>.tflite")
    args = ap.parse_args()

    imgsz = args.imgsz
    pt = Path(args.pt) if args.pt else ROOT / "runs" / f"zone2_i{imgsz}" / "weights" / "best.pt"
    out = Path(args.out) if args.out else WEIGHTS / f"zone2_int8_full_{imgsz}.tflite"
    if not pt.exists():
        raise SystemExit(f"{pt} 不存在，先训练：python pc\\train_zone2.py --imgsz {imgsz} --tag i{imgsz}")

    from ultralytics import YOLO

    print(f"[export] {pt} -> tflite int8 @ imgsz={imgsz}（复刻 train_zone2.py 的同一条调用）",
          flush=True)
    prod = YOLO(str(pt)).export(format="tflite", imgsz=imgsz, int8=True,
                                data=str(Path(args.data).resolve()))
    prod = Path(prod)
    print(f"[export] ultralytics 产物 {prod.name}（这份是 dynamic-range，板端不用它）", flush=True)

    # 同目录 best_saved_model/ 里才有全整数那份
    cands = sorted(prod.parent.rglob("*_full_integer_quant.tflite"))
    if not cands:
        raise SystemExit(f"没找到 *_full_integer_quant.tflite（{prod.parent}）")
    src = cands[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    print(f"[export] {src.name} -> {out}  ({out.stat().st_size} 字节)", flush=True)

    # ---- 自检：全 int8 + 找出留给 fix_depthwise 的分组卷积 ----
    import numpy as np
    import ai_edge_litert.interpreter as litert
    it = litert.Interpreter(model_path=str(out))
    it.allocate_tensors()
    td = {t["index"]: t for t in it.get_tensor_details()}
    i0, o0 = it.get_input_details()[0], it.get_output_details()[0]
    print(f"[check] in  {list(i0['shape'])} {np.dtype(i0['dtype']).name} q={i0['quantization']}")
    print(f"[check] out {list(o0['shape'])} {np.dtype(o0['dtype']).name} q={o0['quantization']}")
    if np.dtype(i0["dtype"]).name != "int8" or np.dtype(o0["dtype"]).name != "int8":
        raise SystemExit("[check] 不是全 int8，TFLM 跑不了")

    ops, group = {}, []
    for op in it._get_ops_details():
        ops[op["op_name"]] = ops.get(op["op_name"], 0) + 1
        if op["op_name"] != "CONV_2D":
            continue
        ish = list(td[int(op["inputs"][0])]["shape"])
        fsh = list(td[int(op["inputs"][1])]["shape"])
        if len(ish) == 4 and len(fsh) == 4 and fsh[3] == 1 and fsh[0] == ish[3]:
            group.append((ish, fsh))
    print(f"[check] 分组卷积（交给 fix_depthwise.py）= {len(group)} 个: {group}")
    print(f"[check] ops = {ops}")
    if len(group) != 1:
        print("[check] ⚠ 预期正好 1 个分组卷积，请确认模型结构没变")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
