# -*- coding: utf-8 -*-
"""生成 .vscode/c_cpp_properties.json（ESP32-S3 / arduino-esp32 3.3.13）。

为什么需要：arduino-cli 编译时靠 `-iprefix` + `@flags/includes` 拼出 400 多条 -I，
VSCode 的 C/C++ 插件不知道这些路径，打开 .ino/.cpp 就会满屏
"cannot open source file esp_camera.h / freertos/FreeRTOS.h" 红波浪线。

做法：先按「核心 + 变体 + 44 个核心库 + 本工程会碰到的 IDF 组件」列一份候选，
然后**真编译一遍兜底探针**（把固件用到的头全 include 一次），缺哪个头就自动把
它所在的目录补进 includePath，直到编译通过——生成的配置天然是"够用的"，不会漏。

工具链升级 / 换 PSRAM 模式后重跑：
    python tools/gen_vscode_config.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARD_DATA = Path(r"E:\tools\arduino-data\packages\esp32")
ARD_USER_LIBS = Path(r"E:\tools\arduino-user\libraries")
CORE_VER = "3.3.13"
PSRAM_MODE = "qio_opi"      # 预编译 IDF 库目录（本板 PSRAM=opi，工具链仍用 qio_opi 这套）

CORE = ARD_DATA / "hardware" / "esp32" / CORE_VER
SDK = ARD_DATA / "tools" / "esp32s3-libs" / CORE_VER
TOOLCHAIN_CANDIDATES = [
    ARD_DATA / "tools" / "esp-x32" / "2610" / "bin" / "xtensa-esp32s3-elf-g++.exe",
    ARD_DATA / "tools" / "esp-x32" / "2610" / "bin" / "xtensa-esp-elf-g++.exe",
]

DEFINES = [
    "ARDUINO=10607",
    "ARDUINO_ARCH_ESP32",
    "ARDUINO_ESP32S3_DEV",
    "ESP32=ESP32",
    "BOARD_HAS_PSRAM",
    "CORE_DEBUG_LEVEL=0",
    "F_CPU=240000000L",
    "ARDUINO_RUNNING_CORE=1",
    "ARDUINO_EVENT_RUNNING_CORE=1",
    # CDCOnBoot=cdc：板子走原生 USB，Serial 即 CDC
    "ARDUINO_USB_CDC_ON_BOOT=1",
    "ARDUINO_USB_MODE=1",
    "ARDUINO_USB_DFU_ON_BOOT=0",
    "ARDUINO_USB_MSC_ON_BOOT=0",
    # build_opt.h 里的 esp-nn 开关（少了这三行推理会慢一个数量级）
    "ESP_NN",
    "CONFIG_NN_OPTIMIZED",
    "ARCH_ESP32_S3",
]

# 兜底探针：把主固件真正 include 的头都走一遍，缺谁补谁
PROBE_SRC = r"""
#include <Arduino.h>
#include <esp_camera.h>
#include <img_converters.h>
#include <esp_heap_caps.h>
#include <LittleFS.h>
#include <SD_MMC.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <esp_timer.h>
#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "rec_parse.h"
"""


def posix(p: Path | str) -> str:
    return Path(p).as_posix()


def candidates() -> list[Path]:
    """候选 includePath：先给一批"肯定要"的，剩下的交给自动补齐。"""
    inc: list[Path] = [
        ROOT / "esp32" / "zone2_nav",       # rec_parse.h / zone2_model_data.h
        ROOT / "pc",                         # test_rec_parse.cpp 要 include 的头
        CORE / "cores" / "esp32",
        CORE / "variants" / "esp32s3",
        ARD_USER_LIBS / "ESP_TF" / "src",
        SDK / PSRAM_MODE / "include",
    ]
    inc += sorted(lib / "src" for lib in (CORE / "libraries").iterdir() if (lib / "src").is_dir())

    # 按 arduino-cli 的 flags/includes（-iwithprefixbefore 的路径拼上 <SDK>/include/）先全铺一遍，
    # 再靠下面的自动补齐做减法不现实——这里只取"常见且必需"的子集，其余按需补。
    base = SDK / "include"
    for rel in (
        "freertos/config/include", "freertos/config/include/freertos",
        "freertos/config/xtensa/include",
        "freertos/FreeRTOS-Kernel/include", "freertos/FreeRTOS-Kernel/include/freertos",
        "freertos/FreeRTOS-Kernel/portable/xtensa/include",
        "freertos/FreeRTOS-Kernel/portable/xtensa/include/freertos",
        "freertos/esp_additions/include",
        "esp_common/include", "esp_system/include", "esp_timer/include",
        "esp_hw_support/include", "esp_hw_support/include/soc",
        "esp_hw_support/include/soc/esp32s3", "esp_hw_support/port/esp32s3",
        "esp_hw_support/port/esp32s3/include",
        "heap/include", "log/include", "soc/include", "soc/esp32s3/include",
        "soc/esp32s3/register", "hal/include", "hal/platform_port/include",
        "hal/esp32s3/include", "newlib/platform_include", "xtensa/include",
        "xtensa/esp32s3/include", "esp_rom/include", "esp_rom/esp32s3/include",
        "esp_rom/esp32s3/include/esp32s3",
        "vfs/include", "esp_partition/include", "spi_flash/include",
        "sdmmc/include", "esp_driver_sdmmc/include", "esp_driver_gpio/include",
        "esp_driver_uart/include", "esp_driver_cam/include", "driver/deprecated",
        "espressif__esp32-camera/driver/include",
        "espressif__esp32-camera/conversions/include",
        "espressif__esp-tflite-micro",
        "espressif__esp-tflite-micro/third_party/flatbuffers/include",
        "espressif__esp-nn/include", "espressif__esp-nn/src/common",
    ):
        inc.append(base / rel)
    return [p for p in inc if p.exists()]


def find_header_dir(header: str) -> Path | None:
    """在 SDK include 树 / 核心库里找一个以 `header` 结尾的头文件，返回它的 include 根目录。"""
    tail = header.replace("\\", "/")
    roots = [SDK / "include", CORE / "libraries", CORE / "cores" / "esp32", CORE / "variants"]
    for root in roots:
        if not root.exists():
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            dfiles = Path(dirpath).relative_to(root).as_posix() + "/"
            for fn in filenames:
                full = dfiles + fn
                if full.endswith(tail):
                    # dirpath 对应 full 的前缀，砍掉 tail 长度就得到 include 根
                    depth = tail.count("/")
                    p = Path(dirpath)
                    for _ in range(depth):
                        p = p.parent
                    return p
    return None


def compile_probe(include: list[Path], compiler: str, workdir: Path) -> tuple[bool, str]:
    """用 response file 传参（400+ 条 -I 会超 Windows 命令行长度上限）。"""
    tu = workdir / "probe.cpp"
    tu.write_text(PROBE_SRC, encoding="utf-8")
    args = ["-fsyntax-only", "-std=gnu++17", "-mlongcalls", "-w"]
    args += [f"-D{d}" for d in DEFINES]
    args += [f"-I{posix(p)}" for p in include]
    args.append(posix(tu))
    rsp = workdir / "probe.rsp"
    # 响应文件里必须用正斜杠：GCC 会把反斜杠当转义字符吃掉
    rsp.write_text("\n".join(args), encoding="utf-8")
    env = dict(os.environ, TEMP=str(workdir), TMP=str(workdir))
    r = subprocess.run([compiler, f"@{rsp}"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return r.returncode == 0, (r.stderr or "") + (r.stdout or "")


def main() -> int:
    compiler = next((posix(p) for p in TOOLCHAIN_CANDIDATES if p.exists()), "")
    if not compiler:
        print("[失败] 找不到 xtensa 工具链，先装 esp32 core")
        return 2

    workdir = ROOT / "esp32" / "_verify_syntax"
    workdir.mkdir(parents=True, exist_ok=True)

    include = candidates()
    added: list[Path] = []
    for _ in range(20):
        ok, err = compile_probe(include, compiler, workdir)
        if ok:
            break
        m = re.search(r"fatal error: ([^:\n]+): No such file", err)
        if not m:
            print("[失败] 探针编译报错，但不是缺头文件：")
            print(err[:1500])
            return 1
        header = m.group(1).strip()
        d = find_header_dir(header)
        if d is None or d in include:
            print(f"[失败] 找不到 {header} 所在的目录（或已加过仍报错）")
            print(err[:800])
            return 1
        include.append(d)
        added.append(d)
        print(f"[补] {header:42s} ← {posix(d)}")
    else:
        print("[警告] 补了 20 轮还没收敛，停在这里，请手工检查")
        return 1

    paths = [posix(p) for p in include]
    cfg = {
        "version": 4,
        "configurations": [
            {
                "name": f"ESP32-S3 (arduino-esp32 {CORE_VER})",
                "compilerPath": compiler,
                "cStandard": "gnu17",
                "cppStandard": "gnu++17",
                "intelliSenseMode": "windows-gcc-x86",
                "includePath": paths,
                "defines": DEFINES,
                "browse": {"path": paths, "limitSymbolsToIncludedHeaders": True},
            }
        ],
    }
    out = ROOT / ".vscode" / "c_cpp_properties.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    print(f"[完成] {out}：{len(paths)} 条 includePath，探针编译通过"
          f"（自动补了 {len(added)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
