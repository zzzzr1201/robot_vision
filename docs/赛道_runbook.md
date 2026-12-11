# 区域二 · 赛道现场 Runbook（v3 / 2026-11-27）

> 一页速查 + 一页处置卡。打印出来放工具箱。

---

## 0. 速查

| 项 | 值 |
|---|---|
| 板子 | ESP32-S3 rev2 · 16 MB Flash · 8 MB OPI PSRAM · OV3660 |
| 端口 | COM9（VID_303A PID_1001） |
| 模型 | `zone2_B_gray.tflite` · sha8 `836300EF` · int8 128×128 |
| 推理 | `yolo(tflm+esp-nn)`，arena 在 PSRAM，约 448 KB |
| 固件 | `zone2_nav.ino` v3（2026-11-27） |
| 关键时间 | 上电倒计时 8 s · 单轮限时 60 s · 停稳确认 2 s |

---

## 1. 烧录（两条命令，可直接粘）

```powershell
$fqbn = "esp32:esp32:esp32s3:CDCOnBoot=cdc,USBMode=hwcdc,FlashSize=16M,PSRAM=opi,PartitionScheme=custom,UploadSpeed=921600,CPUFreq=240"

& "E:\tools\arduino-cli\arduino-cli.exe" compile --fqbn $fqbn --build-path "E:\robot_vision\esp32\build_zone2" "E:\robot_vision\esp32\zone2_nav"

& "E:\tools\arduino-cli\arduino-cli.exe" upload -p COM9 --fqbn $fqbn --input-dir "E:\robot_vision\esp32\build_zone2" "E:\robot_vision\esp32\zone2_nav"
```

**成功的标志**：`Sketch uses 3555xxx bytes (21%)` 和 `Hash of data verified`。

**必须确认 FQBN 里有这两个**：`CDCOnBoot=cdc`（否则串口全哑）、`PSRAM=opi`（否则模型加载失败）。

> **编译报一堆 `undefined reference to TfLiteTypeGetName` / `TfLiteIntArrayGetSizeInBytes` / `PopulateConvolutionQuantizationParams`**：
> 是 ESP_TF 的 `library.properties` 里又出现了 `dot_a_linkage=true`（库被打成 `ESP_TF.a`，`ar` 用 basename 存成员，同名 `common.cc` / `kernel_util.cc` 互相覆盖）。
> 处置：删掉那一行，重编。幂等脚本：`python pc\patch_esp_tf.py`。
> 这个坑 2026-12-07 踩过一次，重装/更新库之后必复发。

---

## 2. 装车检查（6 项，逐条打勾）

1. **镜头**朝正前方、保护膜撕掉、无反光遮挡。
2. **相机位姿**：高度约 250 mm，俯角按当日标定值（当前代码写死 20°）。
3. **串口接线**：GPIO43(TX)→PA3、GPIO44(RX)→PA2、**必须共地**。
4. **底盘**：上电、轮子落地、电量充足（低压会让转向角度偏小）。
5. **蓝区方位**：蓝在左 → `side 0`；蓝在右 → `side 1`（只影响盲转首方向）。
6. **上电自检**：串口看到 `[cam] 传感器 PID=0x66`（OV3660 是 `0x3660`）。

---

## 3. 起跑

- **上电不自动跑**（`AUTO_START_ON_BOOT=0`，2026-12-11 改）：插 USB 只进 `run=WAIT`，10 Hz 发 `S,0` 心跳，车不动。
- 要开始时串口敲 `r`（或网页「开始」）；比赛前若想改成上电自动，把 `AUTO_START_ON_BOOT` 改回 1，倒计时仍是 8 s。
- `r` 会**新开一个 run 文件**（编号递增，不覆盖历史）。
- 起跑后盯 `[run]` 行：`yest` 应逐步上升，`cyc` 应稳定在 2600 附近；`a=` 是真正发出去的占空比（应 ≤40），`box=` 是选中的蓝框坐标（上位机画框用）。
- 第一次看不见蓝区时会先走一段 450 mm 开环直行（`APPROACH_MM`），只走一次；能看到蓝区就完全不触发。

---

## 4. 处置卡（出问题先看这张）

| 现象 | 先查 | 处置 |
|---|---|---|
| 串口**完全没有**输出 | FQBN 的 `CDCOnBoot` | 用第 1 节命令重烧，别用 IDE 默认参数 |
| 能读、写指令超时 | 串口监视器占用 COM9 | 关掉 IDE 监视器/别的上位机 |
| 摄像头黑屏、取帧失败 | PWDN/RST 未接，卡死只能断点 | **拔插 USB**（不要 DTR/RTS 复位） |
| 原地盲转两次后判失败 | 蓝区方位、车朝向 | 改 `side`、把车摆正；确认能看见半个画面的蓝 |
| 60 秒到判失败 | 速度常量偏小 | 记日志，赛后调 `SPEED_MM_S_AT_ARG100` |
| `模型加载失败` 大字报 | `zone2_model_data.cpp` / arena | 重烧固件；比赛固件不得开 `ALLOW_COLOR_FALLBACK=1` |
| 停不下来 / 冲出垫子 | `ENTER_Y_MM` 与相机位置不匹配 | 相机装车头才是 950；挪到车中要减 200 |

---

## 5. 证据导出（赛后 3 分钟）

1. `l` 列目录，确认 `run_00N.jsonl` / `cmd_00N.jsonl` / `stm32_00N.jsonl` / `meta_00N.json` / `frames/`。
2. 取文件：

```powershell
python "E:\robot_vision\tools\board_getfile.py" --port COM9 --path /logs/run_008.jsonl --out "E:\robot_vision\runs\run_008.jsonl" --secs 20
```

3. 核对 `meta_00N.json` 里的 `model` 与 `model_sha8`，确认就是当场上场的那个模型。
4. **对账**：`run_00N.jsonl` 末尾有一行 `"stm32":1`，里面的 `rec` / `total` / `gapN` / `acked` 就是 STM32 回传的对账结果。
   `gapN=0` 且 `rec==total` 才算证据链闭合；不为 0 就把缺口区间写进报告，别改数字。

---

## 6. 关键常量（改之前先看注释）

| 常量 | 值 | 依赖 |
|---|---|---|
| `ENTER_Y_MM` | 950 | **绑死「相机在车头」**，挪位置必须同步改 |
| `ENTER_AREA_MIN` | 0.18 | 面积下限，防小色块误判 |
| `ENTER_E_MAX` | 0.30 | 横向对准 |
| `CONF_MIN` | 0.45 | 转向用；进区用 0.35 |
| `RUN_TIMEOUT_MS` | 60000 | 赛制强制，不可放宽 |
| `STOP_CONFIRM_MS` | 2000 | 停稳确认，不可缩短 |
| `PHOTO_MAX` | 16 | 正常一轮 6~8 次推理 |
| `LOST_STOP_MS` | 16000 | 必须盖住「起步 2.9 s + 两次盲转 ≈9.6 s + 推理」 |
| `SPEED_MM_S_AT_100` | 780 | JGA25-370-1260（21.3:1，Ø80 轮）额定 921×0.85 折 |
| `SPEED_DUTY_DEADZONE` | 15 | 低于它轮子不转；速度模型 `v=780×(d-15)/85` |
| `CRUISE_ARG` | 35 | 巡航占空比（235 mm/s）；不够距离就少发一段时间，不降占空比 |
| `FWD_ARG_MAX` / `ARG_WIRE_MAX` | 40 | **对齐电控 `CMD_DUTY_LIMIT=40`**，超了会被 STM32 硬削 |
| `APPROACH_MM` / `APPROACH_ARG` | 450 / 32 | 起步直行段，只在首帧看不见蓝区时触发一次 |
| `CAM_PITCH_DEG` | 20（**未标定**） | 决定 `yest` 准不准 |

> **台架标定**：`go F 35 2000`（前进）、`go L 30 800`（原地转）、`go F 10 400`（死区扫描）——不推理、不计 60 s、到点自停。
> **SD 卡**：`sd` 列出板载卡的文件；`[model] 来源=` 会告诉你这一轮用的是 SD 上的还是内置 flash 的模型。
>
> **SD 挂不上的唯一原因（2026-12-11 实测）**：必须**显式** `SD_MMC.setPins(39, 38, 40)` 再 `begin()`。
> 不设引脚就是一路 `sdmmc_init_ocr / sdmmc_card_init failed (0x107)`，卡再好也挂不上。
> 另外必须**在摄像头初始化之前**挂（摄像头会把这批脚配走），且只能 1 线（4 线的 D3=GPIO43 抢串口 TX）。
> 扫引脚的只读工具：`esp32\sd_probe3`（不格式化、不写卡）。

---

## 7. 赛后待办（当前已知缺口）

1. **俯角标定** —— 唯一还没量的几何量，`yest` 全靠它（仿真实测偏低 100–120 mm）。
2. **速度/转速标定** —— 780 mm/s@arg100、200 °/s@arg100 都是按电机铭牌推算，要用 `go` 实测。
3. **电控侧环形记录** —— 算法侧接收端已实现（`rec_parse.cpp` + `$RECACK`），待电控做出 `$REC` 回传后实测；缓冲建议 ≥800 条（600 条/轮）。
4. **真垫子识别** —— 纸片 conf 0.76 不代表织物垫子也是。

> **ESP_TF 的 Logistic 查表补丁**：库每次被重装/覆盖都会还原，表现为单帧从 2.3 s 掉到 7.5 s（`[bench] LOGISTIC 77 个 5.3 s`）。
> 重装后跑一次 `python E:\robot_vision\pc\patch_esp_tf.py`（会自动找 `D:\文档\Arduino\libraries\ESP_TF`），再全量重编。
