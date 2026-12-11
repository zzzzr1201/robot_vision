"""export_int8_tflm.py —— 把已训好的 best.pt 重新导出成 **TFLM 能跑** 的全 int8 tflite。

为什么需要这个脚本：
  pc\\train_zone2.py 走的是 ultralytics 的 export(format="tflite", int8=True)，
  在 8.4.82 里这条路有两个问题，都会让板端跑不起来：

  1. 产物命名/内容是"动态范围量化"（int8 权重 + **float32 激活**）：
     ultralytics 把 onnx2tf 的 *_dynamic_range_quant.tflite 改名成了 *_int8.tflite。
     float32 进出的模型 TFLM 直接拒收（"Hybrid models are not supported"）。
     真正全 int8 的是同目录的 *_full_integer_quant.tflite。

  2. 更关键的：ultralytics 只在 format 是 tfjs/edgetpu 时才传
     disable_group_convolution=True，tflite 默认传 False。于是 yolo11 注意力块里
     的**分组卷积**被原样留在图里，变成 CONV_2D + filter 形状 [128,3,3,1]
     （input [1,10,10,128]）。这种 op 只有靠 TFLite 的 XNNPACK delegate 才跑得对，
     TFLM 的参考卷积会撞上 input_depth(128) != filter.dim3(1) 的断言 → abort()。
     板子上实测现象：`abort() was called at PC ...` 立刻重启。

所以本脚本 = 复刻 ultralytics 的导出参数，但显式打开 disable_group_convolution，
并直接从 onnx2tf 的输出目录取 *_full_integer_quant.tflite。

不升级/降级 ultralytics，也不改 train_zone2.py。

用法：
    .venv\\Scripts\\python.exe pc\\export_int8_tflm.py
        # 默认 runs\\zone2_smoke\\weights\\best.onnx -> weights\\zone2_int8_tflm.tflite
    加 --imgsz 192 可以把输入降到 192 重新导出（推理太慢时的备用方案）
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
SMOOTH = (114, 114, 114)


def letterbox_np(path: Path, imgsz: int) -> np.ndarray:
    """等比 letterbox 到 imgsz×imgsz（灰边 114），返回 0..255 的 BHWC float32。

    和训练/验证、以及固件里的预处理保持同一套几何。
    """
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (imgsz, imgsz), SMOOTH)
    canvas.paste(im, ((imgsz - nw) // 2, (imgsz - nh) // 2))
    return np.asarray(canvas, dtype=np.float32)


def build_calib(imgsz: int, count: int, out_npy: Path) -> np.ndarray:
    """从数据集 train 里抽 count 张做校准集（onnx2tf 的 cind 期望 BHWC 0..255）。"""
    src = ROOT / "dataset" / "zone2" / "images" / "train"
    files = sorted(src.glob("*.jpg"))[:count]
    if not files:
        raise SystemExit(f"校准集来源为空：{src}")
    arr = np.stack([letterbox_np(p, imgsz) for p in files])
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, arr)
    print(f"[calib] {len(files)} 张 -> {out_npy}  shape={arr.shape}  "
          f"range={arr.min():.0f}..{arr.max():.0f}")
    return arr


def main() -> int:
    ap = argparse.ArgumentParser(description="导出 TFLM 可用的全 int8 tflite")
    ap.add_argument("--onnx", default=str(ROOT / "runs" / "zone2_smoke" / "weights" / "best.onnx"))
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--calib-count", type=int, default=96)
    ap.add_argument("--out", default=str(WEIGHTS / "zone2_int8_tflm.tflite"))
    ap.add_argument("--work", default=str(ROOT / "runs" / "tflm_export"))
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        raise SystemExit(
            f"{onnx_path} 不存在。先生成 ONNX：\n"
            f'  .venv\\Scripts\\python.exe -c "from ultralytics import YOLO; '
            f"YOLO(r'runs\\\\zone2_smoke\\\\weights\\\\best.pt').export(format='onnx', imgsz={args.imgsz})\""
        )

    import onnx
    import onnx2tf

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    build_calib(args.imgsz, args.calib_count, work / "calib.npy")   # 只落盘校准集，返回值用不上

    # ONNX 输入张量名（onnx2tf 的 cind 要按这个名字对）
    m = onnx.load(str(onnx_path))
    in_name = m.graph.input[0].name
    print(f"[onnx] input={in_name} shape={[d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]}")

    np_data = [[in_name, str(work / "calib.npy"),
                [[[[0, 0, 0]]]], [[[[255, 255, 255]]]]]]   # (x-0)/255 -> 0..1

    out_dir = work / "saved_model"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    # onnx2tf 会顺手要一份"官方测试图" calibration_image_sample_data_20x128x128x3_float32.npy：
    # 优先用本地已有的（别人下过、在 pc\ 里），否则它会去 GitHub 下载；
    # 没网时下回来的是一段 HTML，np.load 会报 "pickled (object) data"。所以这里先兜住。
    sample = work / "calibration_image_sample_data_20x128x128x3_float32.npy"
    if not sample.exists():
        for cand in (ROOT / "pc" / sample.name, ROOT / sample.name):
            if cand.exists():
                shutil.copy2(cand, sample)
                print(f"[onnx2tf] 复用本地样本 {cand.name}")
                break
    os.chdir(work)   # onnx2tf 只在 os.getcwd() 里找这个文件

    print("[onnx2tf] 转换 + 全整数量化（disable_group_convolution=True）...")
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(out_dir),
        not_use_onnxsim=True,
        verbosity="error",
        output_integer_quantized_tflite=True,
        custom_input_op_name_np_data_path=np_data,
        disable_group_convolution=True,      # ★ 关键：把分组卷积拆开，TFLM 才认
        enable_batchmatmul_unfold=False,
        output_signaturedefs=True,
    )

    cands = sorted(out_dir.rglob("*_full_integer_quant.tflite"))
    if not cands:
        raise SystemExit(f"没找到 *_full_integer_quant.tflite（{out_dir}）")
    src = cands[0]
    dst = Path(args.out)
    shutil.copy2(src, dst)
    print(f"[done] {src.name} -> {dst}  ({dst.stat().st_size} 字节)")

    # ---- 自检：必须是全 int8，且每个 CONV_2D 的 input_depth == filter.dim3 ----
    import ai_edge_litert.interpreter as litert
    it = litert.Interpreter(model_path=str(dst))
    it.allocate_tensors()
    td = {t["index"]: t for t in it.get_tensor_details()}
    i0 = it.get_input_details()[0]
    o0 = it.get_output_details()[0]
    print(f"[check] in {list(i0['shape'])} {np.dtype(i0['dtype']).name} q={i0['quantization']}")
    print(f"[check] out {list(o0['shape'])} {np.dtype(o0['dtype']).name} q={o0['quantization']}")
    if np.dtype(i0["dtype"]).name != "int8" or np.dtype(o0["dtype"]).name != "int8":
        raise SystemExit("[check] 不是全 int8，TFLM 跑不了")

    bad = 0
    ops = set()
    for op in it._get_ops_details():
        ops.add(op["op_name"])
        if op["op_name"] != "CONV_2D":
            continue
        ish = list(td[int(op["inputs"][0])]["shape"])
        fsh = list(td[int(op["inputs"][1])]["shape"])
        osh = list(td[int(op["outputs"][0])]["shape"])
        if len(ish) != 4 or len(fsh) != 4 or fsh[3] != ish[3] or fsh[0] != osh[3]:
            bad += 1
            print(f"[check] ⚠ 分组卷积残留 op#{op['index']} in={ish} filter={fsh} out={osh}")
    print(f"[check] CONV_2D 形状一致性：{'OK（无分组卷积）' if bad == 0 else f'{bad} 个不一致'}")
    print(f"[check] ops = {sorted(ops)}")
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
