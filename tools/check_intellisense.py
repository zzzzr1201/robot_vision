# -*- coding: utf-8 -*-
"""用真实编译器验证 .vscode/c_cpp_properties.json 的 includePath 是否够用。

思路：VSCode 的 C/C++ 插件用的就是这份 includePath。只要本脚本能让编译器
在**同一套路径**下把 zone2_nav 的真实翻译单元（arduino-cli 生成并合并过的 .ino.cpp）
跑过 -fsyntax-only，那 IntelliSense 也不会再报 "cannot open source file"。

用法（先跑一次编译，让它生成 _build/sketch/*.ino.cpp）：
    python tools/check_intellisense.py
    python tools/check_intellisense.py --sketch zone2_color
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / ".vscode" / "c_cpp_properties.json"

# 找不到编译产物时的兜底探针：把固件真正 include 的头都列一遍
FALLBACK = r"""
#include <Arduino.h>
#include <esp_camera.h>
#include <img_converters.h>
#include <esp_heap_caps.h>
#include <LittleFS.h>
#include <SD_MMC.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <esp_timer.h>
"""


def load_cfg() -> dict:
    if not CFG.exists():
        sys.exit(f"[失败] 没有 {CFG}，先跑 python tools/gen_vscode_config.py")
    return json.loads(CFG.read_text(encoding="utf-8"))["configurations"][0]


def find_tu(sketch: str) -> Path | None:
    """arduino-cli 会把 .ino 预处理成 <build>/sketch/<sketch>.ino.cpp（多文件时还有 _merged）。"""
    for base in ROOT.glob("esp32/build_*/_build/sketch"):
        for pat in (f"{sketch}.ino.cpp", f"{sketch}.ino.cpp.merged"):
            for f in sorted(base.glob(pat)):
                return f
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="验证 VSCode IntelliSense 的 include 路径")
    ap.add_argument("--sketch", default="zone2_nav")
    args = ap.parse_args()

    cfg = load_cfg()
    tu = find_tu(args.sketch)
    tmpdir = ROOT / "esp32" / "_verify_syntax"
    tmpdir.mkdir(parents=True, exist_ok=True)

    if tu is None:
        tu = tmpdir / "probe.cpp"
        tu.write_text(FALLBACK, encoding="utf-8")
        print(f"[提示] 没找到 {args.sketch} 的编译产物，改用兜底探针 {tu.name}")
    else:
        print(f"[提示] 用真实翻译单元 {tu.relative_to(ROOT)}")

    compiler = cfg["compilerPath"]
    if not compiler or not Path(compiler).exists():
        sys.exit("[失败] compilerPath 无效，检查 arduino-esp32 是否装在 E:\\tools\\arduino-data")

    cmd = [compiler, "-fsyntax-only", "-std=gnu++17", "-mlongcalls", "-w"]
    cmd += [f"-D{d}" for d in cfg["defines"]]
    cmd += [f"-I{i}" for i in cfg["includePath"]]
    cmd.append(str(tu))

    env = dict(os.environ, TEMP=str(tmpdir), TMP=str(tmpdir))
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)

    if r.returncode == 0:
        print(f"[通过] {len(cfg['includePath'])} 条 includePath 能让编译器无错解析这个 TU")
        return 0

    print("[失败] 编译器报错（多半是少了某个组件的 include）：")
    print((r.stderr or r.stdout)[:4000])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
