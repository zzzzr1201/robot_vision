"""pack_model.py —— 把 int8 tflite 打包成 C 数组源文件，供固件编进程序分区。

为什么不放在数据分区：见 docs\\板端推理接入记录.md。结论是模型编进 app 更省事
（没有偏移量要同步、不用开机拷 2.9 MB 进 PSRAM、单个 .bin 一次烧完）。

用法：
    .venv\\Scripts\\python.exe pc\\pack_model.py
        # 默认 weights\\zone2_int8_full.tflite -> esp32\\zone2_nav\\zone2_model_data.cpp

生成物是 `const` 数组，链接进 .rodata（flash，XIP），TFLM 直接把它当 flatbuffer 用，
不需要任何 RAM 拷贝。数组按 16 字节对齐（TFLM/ESP-NN 都要求对齐）。
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
SKETCH = ROOT / "esp32" / "zone2_nav"

BYTES_PER_LINE = 16


def emit(data: bytes, out_cpp: Path, out_h: Path, symbol: str, source_name: str) -> None:
    lines = [
        "// 由 pc/pack_model.py 自动生成，不要手改。",
        f"// 源模型：{source_name}（{len(data)} 字节）",
        "",
        f'#include "{out_h.name}"',
        "",
        "// const → .rodata → 留在 flash 里被 XIP 读取，不进 RAM。",
        f"alignas(16) const unsigned char {symbol}[] = {{",
    ]
    for i in range(0, len(data), BYTES_PER_LINE):
        chunk = data[i : i + BYTES_PER_LINE]
        lines.append("  " + "".join(f"0x{b:02x}," for b in chunk))
    lines.append("};")
    lines.append(
        f"const unsigned int {symbol}_len = {len(data)}u;"
    )
    lines.append("")
    out_cpp.write_text("\n".join(lines), encoding="utf-8")

    sha8 = hashlib.sha256(data).hexdigest()[:8].upper()
    header = [
        "// 由 pc/pack_model.py 自动生成，不要手改。",
        "#pragma once",
        "",
        f"extern const unsigned char {symbol}[];",
        f"extern const unsigned int {symbol}_len;",
        "",
        "// 模型指纹：固件把它写进 meta，保证「证据自证」成立",
        f'#define MODEL_FILE "{source_name}"',
        f'#define MODEL_SHA8 "{sha8}"',
        f"#define MODEL_LEN  {len(data)}u",
        "",
    ]
    out_h.write_text("\n".join(header), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="把 tflite 打包成 C 数组")
    ap.add_argument("--model", default=str(WEIGHTS / "zone2_B_gray.tflite"))
    ap.add_argument("--cpp", default=str(SKETCH / "zone2_model_data.cpp"))
    ap.add_argument("--header", default=str(SKETCH / "zone2_model_data.h"))
    ap.add_argument("--symbol", default="zone2_model_tflite")
    args = ap.parse_args()

    model = Path(args.model)
    data = model.read_bytes()
    # flatbuffer 的文件标识符在偏移 4..8（前面 4 字节是 root table 偏移）
    if data[4:8] != b"TFL3":
        raise SystemExit(f"{model} 不是 tflite（offset 4 处的魔数不是 TFL3）")
    emit(data, Path(args.cpp), Path(args.header), args.symbol, model.name)
    print(f"[pack] {model}  {len(data)} 字节 -> {args.cpp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
