"""patch_esp_tf.py —— 给 ESP_TF 库打两个必须的补丁（可重复运行，幂等）。

两个补丁都是"这个库按原样在 Arduino 上没法用/慢到不可用"导致的，不是我们的模型问题：

补丁 1：去掉 dot_a_linkage
    library.properties 里的 dot_a_linkage=true 会让 arduino-cli 把整个库打成
    静态库 ESP_TF.a。`ar` 只用 basename 存成员名，而这个库里有 6 组同名源文件：
        common.cc / kernel_util.cc / tensor_utils.cc / portable_tensor_utils.cc /
        comparisons.cc / circular_buffer.cc
    于是同名 .o 互相覆盖，链接时报一堆 undefined reference：
        TfLiteTypeGetName / TfLiteIntArrayGetSizeInBytes /
        tflite::PopulateConvolutionQuantizationParams /
        tflite::CalculateActivationRangeQuantized / tflite::HaveSameShapes /
        tflite::tensor_utils::UnpackDenseInt4IntoInt8
    去掉这个属性后，库源码直接参与 sketch 编译链接，同名文件各归各。

补丁 2：int8 Logistic 改查表
    tensorflow/lite/kernels/internal/reference/integer_ops/logistic.h 里，
    int8 Logistic 对**每个元素**跑一次 gemmlowp::logistic 多项式 exp（~260 cycles/元素）。
    yolo11 的图里有 77 个 LOGISTIC，实测占 34/46 秒（单帧 46 秒里最大的那块）。
    但 int8 输入只有 256 种取值 → 先算 256 项查表再逐元素查表，结果逐字节一致，
    耗时从 441ms/算子降到 ~1ms/算子。

用法：
    .venv\\Scripts\\python.exe pc\\patch_esp_tf.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

LIB = Path(os.environ["USERPROFILE"]) / "Documents" / "Arduino" / "libraries" / "ESP_TF"
if os.environ.get("ESP_TF_LIB"):
    LIB = Path(os.environ["ESP_TF_LIB"])
elif not LIB.exists():
    # 本机 ESP_TF 实际装在 D 盘（C 盘不放东西），自动回退
    _alt = Path(r"D:\文档\Arduino\libraries\ESP_TF")
    if _alt.exists():
        LIB = _alt

LUT_PATCH_MARK = "ZONE2_LOGISTIC_LUT"

LUT_BODY = """inline void Logistic(int32_t input_zero_point, int32_t input_range_radius,
                     int32_t input_multiplier, int32_t input_left_shift,
                     int32_t input_size, const int8_t* input_data,
                     int8_t* output_data) {
  // ---- 区域二补丁 ZONE2_LOGISTIC_LUT ------------------------------------
  // int8 输入只有 256 种取值，而原实现对每个元素都跑一次 gemmlowp 多项式 exp
  // （~260 cycles/元素）。这里先把 256 种取值的结果算成查表，再逐元素查表：
  // 数学路径和原来完全一样（逐字节一致），但每个元素只剩一次数组访问。
  // yolo11@320 实测：77 个 LOGISTIC 从 34 s 降到 ~0.1 s。
  static constexpr int32_t kInputIntegerBits = 4;
  static constexpr int32_t kOutputIntegerBits = 8;
  static constexpr int8_t kMinInt8 = std::numeric_limits<int8_t>::min();
  static constexpr int8_t kMaxInt8 = std::numeric_limits<int8_t>::max();
  static constexpr int32_t kOutputZeroPoint = -128;

  int8_t lut[256];
  for (int u = 0; u < 256; ++u) {
    const int32_t input = static_cast<int32_t>(static_cast<int8_t>(u)) - input_zero_point;
    if (input <= -input_range_radius) {
      lut[u] = kMinInt8;
    } else if (input >= input_range_radius) {
      lut[u] = kMaxInt8;
    } else {
      const int32_t input_in_q4 = MultiplyByQuantizedMultiplier(
          input, input_multiplier, input_left_shift);
      using FixedPoint4 = gemmlowp::FixedPoint<int32_t, kInputIntegerBits>;
      const int32_t output_in_q0 =
          gemmlowp::logistic(FixedPoint4::FromRaw(input_in_q4)).raw();
      using gemmlowp::RoundingDivideByPOT;
      int32_t output_in_q23 =
          RoundingDivideByPOT(output_in_q0, 31 - kOutputIntegerBits);
      output_in_q23 = std::min(std::max(output_in_q23 + kOutputZeroPoint,
                                        static_cast<int32_t>(kMinInt8)),
                               static_cast<int32_t>(kMaxInt8));
      lut[u] = static_cast<int8_t>(output_in_q23);
    }
  }
  for (int i = 0; i < input_size; ++i) {
    output_data[i] = lut[static_cast<uint8_t>(input_data[i])];
  }
}
// ---- 补丁结束 ----------------------------------------------------------
"""


def patch1_dot_a_linkage() -> str:
    p = LIB / "library.properties"
    if not p.exists():
        return f"[1] 跳过：找不到 {p}"
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "dot_a_linkage" not in txt:
        return "[1] dot_a_linkage 已经不存在（OK）"
    bak = p.with_suffix(".properties.bak")
    if not bak.exists():
        bak.write_text(txt, encoding="utf-8")
    out = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("dot_a_linkage"))
    p.write_text(out + "\n", encoding="ascii")
    return "[1] 已去掉 dot_a_linkage（避免 ar 同名 .o 互相覆盖）"


def patch2_logistic_lut() -> str:
    p = (LIB / "src" / "tensorflow" / "lite" / "kernels" / "internal" / "reference"
         / "integer_ops" / "logistic.h")
    if not p.exists():
        return f"[2] 跳过：找不到 {p}"
    txt = p.read_text(encoding="utf-8", errors="replace")
    if LUT_PATCH_MARK in txt:
        return "[2] Logistic 查表补丁已存在（OK）"

    start_marker = ("inline void Logistic(int32_t input_zero_point, "
                    "int32_t input_range_radius,")
    i = txt.find(start_marker)
    if i < 0:
        return "[2] ⚠ 没找到 int8 Logistic 函数签名，未打补丁"
    j = txt.find("\n}\n", i)
    if j < 0:
        return "[2] ⚠ 没找到函数结尾，未打补丁"
    bak = p.with_suffix(".h.bak")
    if not bak.exists():
        bak.write_text(txt, encoding="utf-8")
    txt = txt[:i] + LUT_BODY + txt[j + 3:]
    p.write_text(txt, encoding="utf-8")
    return "[2] 已把 int8 Logistic 换成 256 项查表"


def main() -> int:
    if not LIB.exists():
        print(f"ESP_TF 没装：{LIB}", file=sys.stderr)
        return 1
    print(patch1_dot_a_linkage())
    print(patch2_logistic_lut())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
