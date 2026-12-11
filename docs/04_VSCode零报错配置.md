# VSCode 零报错配置说明

## 0. 用之前先确认

```powershell
code E:\robot_vision_clean          # 或者 VSCode → 文件 → 打开文件夹
```

打开后左下角应该没有"解释器未选择"的提示；右下角 C/C++ 配置名显示 **ESP32-S3 (arduino-esp32 3.3.13)**。

## 1. 原来为什么会满屏红

| 症状 | 原因 | 现在怎么解决 |
| --- | --- | --- |
| `.ino` / `.cpp` 里 `#include <Arduino.h>` 全红 | C/C++ 插件不知道 arduino-cli 用的那 400 多条 `-I`（它走 `-iprefix` + `@flags/includes`） | `.vscode/c_cpp_properties.json` 里写死 127 条关键路径（由脚本生成） |
| `.ino` 没有语法高亮/补全 | 默认 `.ino` 不关联 C++ | `settings.json` 里 `files.associations` 把 `*.ino` 绑到 `cpp` |
| `.py` 里 `import cv2 / torch / ultralytics` 全红 | 默认解释器没装这些重依赖 | `pyrightconfig.json` 关掉 `reportMissingImports`；解释器固定到装了 pyserial/numpy 的那个 |
| 一打开就卡、转圈 | 15 MB 的 `zone2_model_data.cpp` + 34 MB 构建产物被 IntelliSense 解析 | `C_Cpp.files.exclude` + `files.exclude` / `search.exclude` |

## 2. 要装的扩展（`.vscode/extensions.json` 已推荐）

| 扩展 | 作用 | 不装会怎样 |
| --- | --- | --- |
| **Python** + **Pylance** | 解释器、导入解析、类型提示 | `.py` 没有任何提示 |
| **C/C++**（ms-vscode.cpptools） | `.ino/.cpp/.h` 的解析与跳转 | `.ino` 里全是红波浪线 |
| **Ruff** | 用 `ruff.toml` 的口径实时提示 | 只能手动 `ruff check` |
| **EditorConfig** | 按 `.editorconfig` 统一缩进/换行 | 保存时可能被改成 CRLF |

> 打不开 `.ino` 的补全？确认 C/C++ 插件的"配置"选的是 **ESP32-S3 (arduino-esp32 3.3.13)**，
> 不是 "Win32"（打开任意 `.cpp` 后，右下角状态栏点一下就能选）。

## 3. 四份配置分别干什么

| 文件 | 解决什么 |
| --- | --- |
| `.vscode/settings.json` | 解释器路径、`.ino → cpp`、排除构建产物、制表符/标尺 |
| `.vscode/c_cpp_properties.json` | **核心**：127 条 includePath + ESP32S3 宏（含 `ESP_NN`/`ARCH_ESP32_S3`）+ 编译器路径 |
| `pyrightconfig.json` | Pylance 口径：`typeCheckingMode=off`、关掉"第三方包没装"、保留未定义名/无效转义为 error |
| `ruff.toml` | 命令行与 Ruff 插件共用的规则集（当前 0 条） |

## 4. 这份 includePath 是怎么来的（别手改）

`tools/gen_vscode_config.py` 按下面的顺序生成，和 arduino-cli 真实编译**同一套路径**：

1. 工程内头文件目录：`esp32/zone2_nav`（`rec_parse.h`、`zone2_model_data.h`）、`pc/`（单测用）
2. Arduino 核心与板型变体：`cores/esp32`、`variants/esp32s3`
3. 核心自带 44 个库的 `src/`（`esp_camera.h`、`img_converters.h`、`LittleFS`、`SD_MMC` …）
4. ESP-IDF 组件头（按 `flags/includes` 里的相对路径展开：FreeRTOS / heap / driver / soc / sdmmc …）
5. 板端推理栈：`arduino-user/libraries/ESP_TF/src`
6. 预编译 IDF 库目录 `esp32s3-libs/3.3.13/qio_opi/include`

改完工具链或换 PSRAM 模式后重跑：

```powershell
python tools\gen_vscode_config.py
python tools\check_intellisense.py      # 用真实编译器验证，必须输出 [通过]
```

`check_intellisense.py` 干的事：拿 arduino-cli 生成并合并过的真实翻译单元
（`esp32/build_zone2/_build/sketch/zone2_nav.ino.cpp.merged`），用**同一份 includePath**
跑 `-fsyntax-only`。它能过，IntelliSense 就不会报"cannot open source file"。本次验证结果：**127 条路径，通过**。

## 5. 想恢复"真·类型检查"

装完 `requirements_frozen.txt` 的依赖后，把 `pyrightconfig.json` 里的 `typeCheckingMode` 改回 `"basic"`，
并把 `reportMissingImports` 打开。当前 `basic` 下会冒出 135 条噪声（几乎全是 numpy/cv2 没有 stub 导致的
`np.random.uniform` 被推成 `float | tuple`），**不是代码错**，所以默认关掉。

同理，`ruff.toml` 想更严就加 `UP`/`SIM`/`BLE`，但建议一次只加一族并当场清零。

## 6. 常见问题

| 现象 | 处理 |
| --- | --- |
| 编译报 `fork/exec ... powershell.exe: Access to %1 has been restricted` | 你用的是 PowerShell 5.1。改用 `pwsh`（PowerShell 7）跑脚本；VSCode 任务已经固定用 `pwsh` |
| 换了盘符/工程目录后全红 | 重跑 `python tools\gen_vscode_config.py` |
| `Arduino.h` 能找到，但 `freertos/FreeRTOS.h` 找不到 | `SDK_RELPATHS` 少了对应组件 → 在 `gen_vscode_config.py` 里补一行再生成 |
| `zone2_model_data.h` 报"文件太大" | 正常，已在 `C_Cpp.files.exclude` 里跳过；要读内容用文本打开即可 |
| 打开工程仍在索引 34 MB 构建产物 | 删掉 `esp32\build_*\`（编译产物，可重建），或等首次索引跑完 |
| 右下角显示 "Win32" 配置 | 打开任一 `.cpp` → 状态栏点配置名 → 选 **ESP32-S3 (arduino-esp32 3.3.13)** |
