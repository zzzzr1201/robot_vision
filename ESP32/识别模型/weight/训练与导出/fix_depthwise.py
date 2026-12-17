"""fix_depthwise.py —— 把模型里那**一个**分组卷积改成标准的 DEPTHWISE_CONV_2D。

背景（实测踩坑过程见 docs\\板端推理接入记录.md）：
  yolo11 的注意力块里有一个 "分组卷积"，onnx2tf 导出成
      CONV_2D, input [1,10,10,128], filter [128,3,3,1], output [1,10,10,128]
  这在 TFLite 里 legit 的表示其实是 DEPTHWISE_CONV_2D（filter [1,3,3,128],
  depth_multiplier=1）。但 as-is 的 CONV_2D 只有 TFLite 的 XNNPACK delegate 能算对，
  TFLM 的参考卷积会撞上断言 input_depth(128) != filter.dim3(1) → abort() 重启。

  onnx2tf 的 --disable_group_convolution 能绕开，但它把这种 depthwise 拆成
  **128 个普通 conv + 一个 128 输入的 concat**（TFLM 的 concat 上限 kMaxInputNum=10，
  而且 op 数从 352 涨到 482），得不偿失。

  所以这里做最小的定点手术：只改这一个 op
    1. filter 数据重排 [C,kh,kw,1] → [1,kh,kw,C]（逐元素的置换，不是 reshape）
    2. filter tensor 形状改成 [1,kh,kw,C]
    3. 新增一个 DEPTHWISE_CONV_2D 的 opcode，让这个 operator 指向它
    4. builtin_options 从 Conv2DOptions 换成 DepthwiseConv2DOptions（沿用 stride/padding/激活）
  bias 和 per-channel 量化参数完全不动（输出通道集合没变）。

用法：
    .venv\\Scripts\\python.exe pc\\fix_depthwise.py
        # weights\\zone2_int8_full.tflite -> weights\\zone2_int8_tflm.tflite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# 脚本在 weight/训练与导出/，父目录就是 weight/（模型与产物的根）
WEIGHTS = Path(__file__).resolve().parent.parent


def main() -> int:
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as schema

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(WEIGHTS / "zone2_lit_full.tflite"))
    ap.add_argument("--out", default=str(WEIGHTS / "zone2_lit.tflite"))
    ap.add_argument("--tag", default="", help="日志标记（lit_pipeline 会传，方便对日志）")
    args = ap.parse_args()
    if args.tag:
        print(f"[fix] tag={args.tag}  {Path(args.src).name} → {Path(args.out).name}", flush=True)

    src = Path(args.src)
    buf = bytearray(src.read_bytes())
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(buf, 0))

    BUILTIN_CONV = schema.BuiltinOperator.CONV_2D
    BUILTIN_DW = schema.BuiltinOperator.DEPTHWISE_CONV_2D

    # 现成的 DEPTHWISE_CONV_2D opcode 版本（模型里本来就有 6 个 depthwise）
    dw_ver = None
    for oc in model.operatorCodes:
        if oc.builtinCode == BUILTIN_DW:
            dw_ver = oc.version
            break
    dw_ver = 1 if dw_ver is None else dw_ver

    fixed = 0
    for op in model.subgraphs[0].operators:
        oc = model.operatorCodes[op.opcodeIndex]
        if oc.builtinCode != BUILTIN_CONV:
            continue
        if op.builtinOptionsType != schema.BuiltinOptions.Conv2DOptions:
            continue
        in_t = model.subgraphs[0].tensors[op.inputs[0]]
        fil_t = model.subgraphs[0].tensors[op.inputs[1]]
        out_t = model.subgraphs[0].tensors[op.outputs[0]]
        ish, fsh, osh = list(in_t.shape), list(fil_t.shape), list(out_t.shape)
        if len(ish) != 4 or len(fsh) != 4 or fsh[3] != 1 or fsh[0] != ish[3]:
            continue   # 不是这种"分组=depthwise"的形状，跳过

        C, kh, kw = int(fsh[0]), int(fsh[1]), int(fsh[2])
        assert int(osh[3]) == C, (osh, fsh)
        print(f"[fix] op#{op.opcodeIndex} CONV_2D {ish} filter {fsh} -> DEPTHWISE_CONV_2D")

        # ---- 1) filter 数据重排 [C,kh,kw,1] -> [1,kh,kw,C] ----
        b = model.buffers[fil_t.buffer]
        raw = np.asarray(b.data, dtype=np.int8).reshape(C, kh, kw, 1)
        perm = np.ascontiguousarray(raw.transpose(1, 2, 0, 3)).reshape(-1)
        b.data = perm
        # ---- 2) filter 形状 ----
        fil_t.shape = np.array([1, kh, kw, C], dtype=np.int32)
        if fil_t.shapeSignature is not None:
            fil_t.shapeSignature = np.array([1, kh, kw, C], dtype=np.int32)
        # per-channel 量化轴也要跟着换：原来是 CONV 的 dim0(C_out)，现在 depthwise
        # 的输出通道在 dim3。不换的话解释器会报 "num_scales must be 1 ... got 128"。
        if fil_t.quantization is not None and \
                np.asarray(fil_t.quantization.scale).size > 1:
            fil_t.quantization.quantizedDimension = 3

        # ---- 3) 新增 opcode 并指向它 ----
        new_oc = schema.OperatorCodeT()
        new_oc.builtinCode = BUILTIN_DW
        new_oc.deprecatedBuiltinCode = BUILTIN_DW
        new_oc.version = dw_ver
        model.operatorCodes.append(new_oc)
        op.opcodeIndex = len(model.operatorCodes) - 1

        # ---- 4) options: Conv2DOptions -> DepthwiseConv2DOptions ----
        old = op.builtinOptions
        dw = schema.DepthwiseConv2DOptionsT()
        dw.padding = old.padding
        dw.strideW = old.strideW
        dw.strideH = old.strideH
        dw.depthMultiplier = 1
        dw.fusedActivationFunction = old.fusedActivationFunction
        dw.dilationWFactor = getattr(old, "dilationWFactor", 1) or 1
        dw.dilationHFactor = getattr(old, "dilationHFactor", 1) or 1
        dw.quantizedBiasType = schema.TensorType.INT32
        op.builtinOptions = dw
        op.builtinOptionsType = schema.BuiltinOptions.DepthwiseConv2DOptions
        fixed += 1

    if fixed != 1:
        print(f"[fix] ⚠ 改了 {fixed} 个 op（预期正好 1 个）")

    builder = flatbuffers.Builder(max(1024, len(buf) + 65536))
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    data = bytes(builder.Output())
    out = Path(args.out)
    out.write_bytes(data)
    print(f"[fix] 写出 {out}  {len(data)} 字节（原 {len(buf)}）")

    # ---- 自检 ----
    import ai_edge_litert.interpreter as litert
    it = litert.Interpreter(model_path=str(out))
    it.allocate_tensors()
    td = {t["index"]: t for t in it.get_tensor_details()}
    ops = {}
    for o in it._get_ops_details():
        ops[o["op_name"]] = ops.get(o["op_name"], 0) + 1
    i0 = it.get_input_details()[0]
    o0 = it.get_output_details()[0]
    print(f"[check] in {list(i0['shape'])} {np.dtype(i0['dtype']).name} q={i0['quantization']}")
    print(f"[check] out {list(o0['shape'])} {np.dtype(o0['dtype']).name} q={o0['quantization']}")
    print(f"[check] ops={ops}")
    dw = [o for o in it._get_ops_details() if o["op_name"] == "DEPTHWISE_CONV_2D"]
    for o in dw:
        f = list(td[int(o["inputs"][1])]["shape"])
        if f[3] == 128 and f[1] == 3:
            print(f"[check] 目标 depthwise filter 形状 = {f}  OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
