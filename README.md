# 乙组算法—— 视觉识别 + 决策 + 上下位机联动

ESP32-S3-EYE 独立完成全流程：下位机发 `tp` → 拍图做 YOLO 推理 → 识别蓝区/红区并画框存卡 → 按结果直接给 STM32 发行进指令字。**不需要连电脑**。STM32 由遥控 SWF（CH10）在「遥控 / ESP32」两模式间切换，ESP32 模式下按 KEY2 才发 `tp`（见第 8 节）。

---

## 1. 文件职责

两个顶层目录按**烧到哪个芯片**分开：

```
robot_vision/
├─ ESP32/   ← 烧到 ESP32 的代码
│  ├─ 识别模型/
│  ├─ 上位机和下位机通信/
│  └─ 决策方案/
└─ STM32/   ← 烧到 STM32 的代码
   ├─ Core/   参考仓库 robocon/work 的固件源码 + 双模式改动（Inc + Src）
   └─ END/    ESP32 链路：心跳 / tp / 指令 / 运行日志
```

| 目录 | 文件 | 行数 | 跑在哪 | 干什么 |
|---|---|---|---|---|
| `ESP32/识别模型/` | `zone2_detect.cpp` | 167 | ESP32 | 相机、推理、画框、存图、输出两类检测结果。对外 `zone2_init()`、`zone2_run()`、`zone2_line_blue/red()` |
| `ESP32/识别模型/` | `detect.py` | 327 | **PC（可选）** | 同一模型的 PC 版推理，读板子拍的 `z*.jpg` 出框与左右判定。**不进固件**，用于答辩演示 / 板端对照 |
| `ESP32/上位机和下位机通信/` | `Evidence_Save.cpp` | 102 | ESP32 | **主程序**：串口收发、`tp` / `hi` / 运行日志处理、发指令 |
| `ESP32/决策方案/` | `Move.cpp` | 8 | ESP32 | **决策**：`move_side(x)` 判蓝区在左还是右->小车往左还是往右 |
| `STM32/Core/` | `Inc/` + `Src/` | — | STM32 | 参考仓库 `robocon/work/Core` 的固件源码 + 双模式改动（`control.c`：CH10 模式切换 / CH12 KEY2；`main.c` 主循环；`sbus.c` SBUS 解析） |
| `STM32/END/` | `Chassis_Command.c/.h` | — | STM32 | ESP32 链路：心跳 `hi`、`tp`、`L/R/F` 指令、运行日志 `L/R/F/S` |

`ESP32/识别模型/zone2_detect/` 是编译目录：`zone2_detect.ino` 按顺序把三个 `.cpp` 和 `zone2_model_data.cpp` include 成一个编译单元（Arduino 只编译 sketch 目录内的文件）。

`detect.py` 是 **PC 端单张 / 目录 / 摄像头推理脚本**：默认用 `weight/zone2_yolov8n_128_best.pt` 跑 ultralytics `predict(imgsz=128)`，按 `x<160` 判左右。它默认的 ultralytics 预处理不是固件的面积平均流程，**不能直接拿它的分数当板端 int8 分数**；加 `--parity` 时才会按固件同款 letterbox 跑同一份 `.tflite`，并列出两边分数做对照。

**职责边界（重要）**：

- `zone2_detect.cpp` 报告蓝框中心的 x 坐标（`-1` = 没看到蓝区）。
- `Move.cpp` 拿到 x，判 `x < 160` 记 `Blue_L`，否则 `Blue_R`，`-1` 返回 `None`。
- `Evidence_Save.cpp` 按结果发指令字。
- 三个文件都在 ESP32 上，决策不经过 PC。

---

## 2. 硬件与引脚

| 用途 | 引脚 / 参数 |
|---|---|
| 相机 XCLK | GPIO 15 |
| 相机 SCCB | SDA=4, SCL=5 |
| 相机数据 D0–D7 | 11, 9, 8, 10, 12, 18, 17, 16 |
| 相机同步 | VSYNC=6, HREF=7, PCLK=13 |
| TF 卡（SD_MMC 1 线） | CLK=39, CMD=38, D0=40（**必须先 `setPins` 再 `begin`**） |
| 下位机 UART1 | ESP32 RX=44 ← STM32 TX，ESP32 TX=43 → STM32 RX，115200 8N1 |
| 与 PC 通信 | 原生 USB（USB-Serial-JTAG），枚举为 COM 口。**仅调试用，拔掉不影响运行** |

---

## 3. 模型规格

**模型来源（本机重训版）**：`weight/zone2_yolov8n_128_best.pt`（6,200,746 B）→ `export_int8_from_pt.py` 导出全整数 int8 → `weight/zone2_yolov8n_128_int8.tflite`（3,222,605 B）→ `pack_model.py` → `zone2_model_data.cpp`（16,717,602 B 文本）。当前 YOLOv8n 模型不含分组卷积 / `DEPTHWISE_CONV_2D`，不需要跑 `fix_depthwise.py`。仓库只保留这一套模型，完整环境与命令见第 10 节。

| 项 | 值 |
|---|---|
| 训练数据 | `dataset/zone2_mix`（不在仓库内；1910 训练 / 470 验证） |
| 训练配置 | imgsz=128、80 epochs、batch=32、amp=False |
| 验证集成绩 | best epoch 64（按 fitness）：**mAP50 = 0.9942**、mAP50-95 = 0.9676、精确率 0.9908、召回 0.9977 |
| 模型文件 | `weight/zone2_yolov8n_128_best.pt`（6,200,746 B）→ `zone2_model_data.cpp`（16,717,602 B 文本） |

| 项 | 值 |
|---|---|
| 输入 | int8 `[1, 128, 128, 3]`，量化 scale=1/255，zp=−128（等价于 rgb−128） |
| 输出 | int8 `[1, 6, 336]`，6 行依次是 `cx, cy, w, h, c0, c1` |
| anchor 数 | 336 = 16×16 + 8×8 + 4×4（三个 stride） |
| 类别 | 行 4 = 类别 0（`CH_BLUE`），行 5 = 类别 1（`CH_RED`）；`tp` 实测确认行 4 是蓝 |
| 置信度门 | 蓝 `CONF_BLUE = 0.35`、红 `CONF_RED = 0.45`（沿用旧版实测值） |
| arena | 实测 330 KB，给 1 MB（PSRAM） |
| 算子 | 注册 17 种（`MicroMutableOpResolver<17>`，逐条 `Add*`）；当前模型实际用到 14 种，DepthwiseConv2D / BatchMatMul / Split 只是预留 |

**预处理**：QVGA 320×240 RGB565 → 等比 letterbox 到 128×96，上下各补 16 行灰边（**灰值 114**，ultralytics 约定）。缩放必须用**面积平均**（等价 `cv2.INTER_AREA`，逐目标像素覆盖的源矩形取均值）。
**后处理**：每个类别取 int8 最高分的 anchor，反量化出 `cx,cy,w,h`，再把归一化坐标映射回 320×240（横向 ×2.5；纵向先减 16 再 ×2.5），画 1 像素框：颜色常量按蓝 `0x001F`、红 `0xF800`（当前 `uint16_t` 写入会大小端翻转，见第 4 节已知问题）。

**坑一（识别全失败）**：`fb->buf` 里的 RGB565 是**大端**存的，必须按字节读 `(p[0] << 8) | p[1]`。若按 `uint16_t*` 小端读，R 和 B 会互换——蓝垫被识别成红、两类都过不了阈值。判定方法：对同一帧调 `fmt2rgb888()` 取平均色当基准，只有一种读法的平均色能和它对上。

**坑二（识别全失败，分数只有 0.2）**：320→128 是 2.5 倍下采样，**不能用最近邻**。最近邻跳着取样会破坏信号，实测同一帧蓝类只有 0.198；改成面积平均后同一帧跳到 **0.870**。旧代码输入 320、与原图同尺寸所以不需要缩放，这个坑只有小输入模型才会遇到。

---

## 4. 串口协议

### 下位机 → ESP32（UART1）

| 收到 | 动作 | 回复 |
|---|---|---|
| `tp` | **有效 tp**：追加到 `/sdcard/rec.log` → 拍一张：推理 → 画框 → 存图 → **判左右 → 发指令**；**整轮做完才回 `OK`**（STM32 收到后恢复心跳）；处理期间串口里积压的其余 `tp` 全部丢弃（不执行、不存卡） | `OK\r\n`（处理完后） |
| `hi` | 心跳：**不写 rec.log**；累计 100 条或遇到其他行时写一条 `毫秒 hi*次数` 到 `/sdcard/hb.log`（时间戳取这一批最后一条） | `OK\r\n` |
| 其他任意行 | 追加到 `/sdcard/rec.log`，`flush()`（= STM32 运行日志 `L/R/F/S`） | `OK\r\n` |

### `tp` 之后 ESP32 → PC（USB）与 `/sdcard/out.log` 的识别输出

USB 每次有效 `tp` 固定输出 **3 行**（两类检测结果 + 决策）；`out.log` 也写这 3 行，并在真正发指令时再逐条追加发出的 `L`/`R`/`F` 行。类别固定在行首，位置单位是 320×240 像素，`ok=0` 时位置给 `-1`、置信度仍给实际值。

```
blue cls=0 ok=1 cx=198 cy=179 w=72 h=34 conf=0.369
red  cls=1 ok=0 cx=-1 cy=-1 w=-1 h=-1 conf=0.000
Blue_R
```

| 字段 | 含义 |
|---|---|
| `cls` | 0 = 蓝区（`blue_zone`），1 = 红区（`red_zone`） |
| `cx, cy` | 框中心在 320×240 原图上的像素坐标 |
| `w, h` | 框宽高（像素） |
| `conf` | 该类最高分 anchor 的置信度（0~1） |
| `ok` | 是否过阈值（蓝 0.35 / 红 0.45） |
| 第 3 行 | 决策结果 `Blue_L` / `Blue_R` / `None` |

`out.log` 里额外每行带毫秒时间戳，USB 上不带。

### 单张耗时（实测）

| 阶段 | 耗时 |
|---|---|
| 取帧 | 0 ms（相机持续出帧） |
| **推理（TFLM int8）** | **1057 ms**（91%） |
| JPEG 编码 | 76 ms |
| 写 SD 卡 | 22 ms |
| **合计** | **1156 ms** |

一次 `tp` ≈ 1.2 s；若判出方向，再加约 5.5 s 发指令（90+700 条 × 7 ms）。

> 推理 1.06 s 偏慢：固件里 `esp_nn_depthwise_conv_s8_opt` 已链接，但**普通卷积走的是 `esp_nn_conv_s8_ansi`（纯 C）**。换 ESP_TF 2.1.2 + `build_opt.h` 的三个宏（`-DESP_NN -DCONFIG_NN_OPTIMIZED -DARCH_ESP32_S3`）理论上可压到 0.3~0.5 s。


### 现场实测（2026-12-13，出发点朝向蓝垫）

连拍 50 张的蓝类置信度统计：

| 项 | 值 |
|---|---|
| 平均 | **0.5948** |
| 最小 / 最大 | 0.013 / **0.923** |
| 过 0.35 阈值 | 36 / 50（72%） |
| 红类平均 | 0.299（最大 0.791） |
| 判定分布 | `Blue_R` 36 次 / `None` 14 次 |

分布是**双峰**：32 张 ≥0.7（集中在 0.80~0.92），12 张 <0.3（其中 5 张 0.013）。低分组推测是曝光跳变或画面被瞬间遮挡，不是模型随机性。

> ⚠ 已知问题：`rect()` 写框颜色时用了 `uint16_t*`（小端），而帧缓冲是大端，导致**蓝框显示成绿色、红框显示成蓝色**。不影响识别和决策，但存进 SD 的证据图颜色是错的。修法：按字节写 `q[2i]=c>>8; q[2i+1]=c&0xFF`。

### ESP32 → 下位机（UART1，仅在 `tp` 之后）

| 识别结果 | 依次发送 |
|---|---|
| `Blue_L` | `L\n` × `L_TIMES`（现 90） → `F\n` × `LF_TIMES`（现 700），每条间隔 `STEP_MS` = 7 ms |
| `Blue_R` | `R\n` × `R_TIMES`（现 90） → `F\n` × `RF_TIMES`（现 700），每条间隔 7 ms |
| `None` | 不发行进指令（仍回 `OK`） |

另外两个方向还有：STM32 → ESP32 每 **250 ms** 的 `hi` 心跳（`tp` 后暂停，收到上面的 `OK` 才恢复）；ESP32 模式下动作变化时 STM32 回 `L/R/F/S` 运行日志。STM32 收到不认识的行一律忽略。

### ESP32 → PC（USB，仅调试）

每次 `tp` 固定输出 3 行：`blue cls=0 ...`、`red cls=1 ...` 和决策行 `Blue_L` / `Blue_R` / `None`；`out.log` 里每行额外带毫秒时间戳。

### PC → ESP32（USB，后门，不影响脱机运行）

| 收到 | 动作 |
|---|---|
| 任意行 | 去掉首尾空白后原样转发到 UART1（用于手工往 STM32 插指令） |

---

## 5. 完整流程

```
        下位机 STM32
             │  "tp\n"
             ▼
      ┌────────────────────────────────────────────┐
      │ ESP32（独立运行，不需要 PC）                  │
      │                                            │
      │  zone2_run():                              │
      │    取帧 → letterbox 128×128 → TFLM 推理      │
      │    → 蓝/红各取最高分 anchor                  │
      │    → 画框 → fmt2jpg(80) → /sdcard/z000xx.jpg│
      │    → 返回蓝框中心 x（-1 = 没蓝区）            │
      │                                            │
      │  move_side(x) → Blue_L / Blue_R / None      │
      │                                            │
      │  Blue_L → 发 L×90 → F×700                   │
      │  Blue_R → 发 R×90 → F×700                   │
      │  None   → 不发行进指令（仍回 OK）             │
      │           （每条隔 7 ms，发完回 OK）          │
      └──────────────────┬─────────────────────────┘
                         │  UART1（TX=43）
                         ▼
                   下位机执行动作
                         │
                         └── 下一轮再来 "tp"
```

### 时序

1. **上电**：挂 SD、打开 `/rec.log`、初始化相机与模型，然后停在 `loop()` 等串口。
2. **下位机发 `tp`**（以 `\n` 结尾）——STM32 只在 **ESP32 模式（SWF=+100）** 下按 KEY2 才发 `tp`；发完暂停心跳等 `OK`。
3. **ESP32 拍一张**：取帧 → letterbox → 推理 → 双类解码 → 画框 → `fmt2jpg` → 存图（约 10 KB/张，quality 80）。耗时约 1–2 秒。
4. **判左右**：`move_side(zone2_run())`。
5. **发指令**：`Blue_L` 先发 `L_TIMES` 个 `L` 再发 `LF_TIMES` 个 `F`；`Blue_R` 同理用 `R`；`None` 不发。每条间隔 7 ms；整轮结束后回 `OK`，STM32 恢复心跳。
6. **调试输出**：同时往 USB 打三行结果（蓝、红、决策；不接电脑也无妨）。
7. 下位机执行完动作，再按 KEY2 发下一个 `tp`。

---

## 6. 文件产物（TF 卡根目录）

| 文件 | 内容 |
|---|---|
| `/sdcard/z00000.jpg`、`z00001.jpg`… | 每个 `tp` 一张，带蓝/红框，约 10 KB |
| `/sdcard/rec.log` | **入站**：下位机发来的内容（含被执行的**有效 `tp`** 和运行日志 `L/R/F/S`），逐行追加（行尾 CRLF） |
| `/sdcard/hb.log` | **心跳**：合并存卡，每行 `毫秒 hi*次数`（如 `123456 hi*100`），时间戳是这一批最后一条 `hi` 的 `millis()` |
| `/sdcard/out.log` | **出站**：识别结果 + 实际发给下位机的指令，每行 `毫秒 内容`，整轮 flush 一次 |

**注意**：`z*` 的编号计数器不持久化，每次上电从 0 重新开始，会覆盖同名旧图。

**坑（踩过一次）**：代码里传给 `SD_MMC.open()` 的路径**不能带 `/sdcard` 前缀**。`SD_MMC` 自己会拼挂载点，写成 `/sdcard/x.jpg` 会变成 `/sdcard/sdcard/x.jpg`，`open()` 直接返回失败且**不报错**——照片曾经因此一张都没写成功，卡上只有日志（日志路径恰好没带前缀）。正确写法是 `/z00000.jpg`、`/rec.log`、`/out.log`。

---

## 7. 编译与烧录

`arduino-cli.exe` 就在 `ESP32/识别模型/` 下。

```powershell
$repo = "E:\robot_vision_repo"                   # 改成你的仓库路径
$cli = "$repo\ESP32\识别模型\arduino-cli.exe"
$fqbn = "esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M,PartitionScheme=custom"
$sk = "$repo\ESP32\识别模型\zone2_detect"
$build = "E:\robot_vision_build"

& $cli compile --fqbn $fqbn --build-path $build $sk
& $cli upload -p COM4 --fqbn $fqbn --build-path $build $sk
```

`-p` 后面换成板子枚举出来的 COM 口（原生 USB 口，`USB 串行设备 (COMx)`）；`$repo` 按自己的仓库路径改。
`--build-path`（`$build`）放在仓库外，编译产物不会弄脏仓库（这台机器 core/库在默认目录；另一台机器需 `$env:ARDUINO_DIRECTORIES_DATA = "E:\tools\arduino-data"`）。

### STM32（源码，需自行补齐构建文件）

- 仓库只包含 `STM32/Core/{Inc,Src}` 和 `STM32/END`，**不含 startup 文件、链接脚本、HAL Drivers 和 Makefile**；编译前需从参考仓库 `robocon/work` 补齐（HAL 驱动放工作区 `refrepo/`，不进本仓库）。
- 工具链：`Arm.GnuArmEmbeddedToolchain` 14.2（`winget install Arm.GnuArmEmbeddedToolchain`）
- 构建产物在工作区 `stm32build/`：`firmware.bin` / `firmware.hex` / `firmware.elf`
- 烧录走串口 bootloader：**BOOT0=1 复位**，CH340 TX→PA10、RX→PA9（115200 8N1）

```powershell
python -m stm32loader -p COM6 -b 115200 -e -w firmware.bin -v
```

烧完 **BOOT0=0 复位**运行（这块克隆板 bootloader 的 Go 命令不生效）。

---

## 8. STM32 双状态：遥控 / ESP32

STM32 一套程序两种模式，由**遥控 SWF 拨杆（SBUS CH10）**决定：

| SWF（CH10） | 模式 | 行为 |
|---|---|---|
| −100（默认，值 ≤ 992） | 遥控模式 | 摇杆 / SWC（CH7 舵机）控制底盘，`control.c` 原逻辑；KEY2 无效 |
| +100（值 > 992） | ESP32 模式 | 遥控摇杆忽略；底盘只听 ESP32 的 `L/R/F`；舵机停止响应 |

- 模式切换需**连续 3 帧**确认；上电默认遥控，SWF 已在 +100 时约 3 帧后进 ESP32 模式。
- 切换瞬间执行 `Chassis_Stop()` + `Servo_Stop()`；切回遥控时摇杆要重新回中 3 帧才 armed。
- SBUS 丢帧 / failsafe 不会用旧通道值误切换；遥控模式下仍是 50 ms 超时停车。

### 接线与串口

| 用途 | STM32F103C8T6 引脚 |
|---|---|
| 接收机 SBUS 信号 → USART1_RX | PA10 |
| STM32 USART2_TX → ESP32 UART1_RX | PA2 → GPIO44 |
| STM32 USART2_RX ← ESP32 UART1_TX | PA3 ← GPIO43 |
| 共地 | STM32 GND 与 ESP32 GND 相连 |

| 串口 | 配置 |
|---|---|
| USART1（接收机） | **100000、8 数据位、偶校验、2 停止位**，RX IT + IDLE（`sbus.c`） |
| USART2（ESP32） | **115200、8N1** |

SBUS 是**反相信号**，STM32F103 没有硬件反相，PA10 前面需要反相电路（接收机若已自带反相则直连）。

### SBUS 帧与通道

```
字节 0      : 0x0F 帧头
字节 1..22  : 16 个通道 × 11 位（小端位流）
字节 23     : 标志位（bit0/1 = CH17/18，bit2 = 丢帧，bit3 = failsafe）
字节 24     : 0x00 帧尾
```

- **CH12（KEY2）**：位偏移 `11×11 = 121`，值 **> 1024** 判按下；**仅 ESP32 模式下**按下时产生一次 `tp` 事件。
- **CH10（SWF）**：值 **> 992** 判 ESP32 模式（见上）。

### 心跳与 tp

- STM32 每 **250 ms** 发一行 `hi\n`（两种模式都发）；ESP32 回 `OK\r\n`。STM32 收到不认识的行一律忽略。
- ESP32 模式下按 KEY2：STM32 发 `tp\n` 并**暂停心跳**，直到收到 ESP32 的 `OK`（ESP32 拍完照、发完指令后才回）再恢复。
- 运行日志：ESP32 模式下动作状态变化时 STM32 发一行 `L/R/F/S`，ESP32 写进 `/rec.log`。

### 接入 `main.c`

```c
#include "Chassis_Command.h"
#include "control.h"
#include "motor.h"
#include "sbus.h"
#include "servo.h"

Motor_Init();
Servo_Init();
Control_Init();
SBUS_Init();
END_ChassisCommand_Init(&huart2);

while (1)
{
    const uint32_t now = HAL_GetTick();
    const SBUS_State receiver = SBUS_GetState();
    Control_Update(now, &receiver);
    if (Control_TakeKey2())
    {
        END_ChassisCommand_SendTp();
    }
    END_ChassisCommand_Poll();
}
```

---

## 9. ESP32 链路：指令 / 心跳 / 日志

`STM32/END/Chassis_Command.c/.h` 是 STM32F103C8T6 + HAL 的 USART2 链路模块。

| USART2 收到的整行 | 动作 |
|---|---|
| `L\n` | 原地左转（仅 ESP32 模式） |
| `R\n` | 原地右转（仅 ESP32 模式） |
| `F\n` | 向前行驶（仅 ESP32 模式） |
| `OK` | 心跳暂停中 → 恢复心跳 |
| 其他任意行 | 忽略（不做任何处理） |

- `Chassis_Drive()` 的正 `right_turn` 是顺时针，所以左转用负旋转量；占空比上限 **40%**。
- 每条 `L/R/F` 刷新 300 ms 超时；超时停车并回一行 `S`。无效行不再触发停车。
- 仅 ESP32 模式下、动作状态变化时回一行运行日志 `L/R/F/S`。
- 每 250 ms 发一行 `hi\n` 心跳；`END_ChassisCommand_SendTp()` 发 `tp\n` 并暂停心跳。
- 模式切换（`Control_IsEsp32Mode()` 变化）时模块自动停车并清掉残留指令状态。

### 接入主循环

同第 8 节 `main.c`：`END_ChassisCommand_Poll()` 每个主循环调用一次；每次最多等 1 ms 接收一个字节，无数据时返回 `HAL_TIMEOUT`（正常）。

---

## 10. 训练与模型转换环境

训练和模型转换成 `.tflite` 在**电脑**上做（赛规允许），板端只跑转换后的 int8 模型。

### 10.1 版本（本机实测环境，生成仓库模型时使用）

| 件 | 版本 |
|---|---|
| Python | 3.11.15（`E:\robot_vision\.venv`） |
| torch / torchvision | 2.12.1+cpu / 0.27.1+cpu |
| ultralytics | **8.4.78** |
| tensorflow / tf_keras | 2.19.1 / 2.19.0 |
| onnx / onnx2tf | 1.22.0 / 1.28.8 |
| onnxruntime / ai-edge-litert | 1.32.0 / 2.4.1 |
| numpy / opencv-python | 2.1.3 / 4.13.0.92 |
| flatbuffers / pyserial | 26.12.11 / 3.5 |

⭐ **导出 int8 时注意**：要确认产出的是 `*_full_integer_quant.tflite`（全整数 int8，输入输出都是 int8）。如果只拿到 `dynamic_range_quant`（int8 权重 + float 激活），**TFLM 会拒收**，表现为板子启动即 abort 重启。仓库这份模型实测输入 `[1, 128, 128, 3] int8`、输出 `[1, 6, 336] int8`。

### 10.2 当前模型（zone2_yolov8n_128）的生成命令

当前权重来自 `zone2_v8n128`（`dataset/zone2_mix`，imgsz=128、80 epochs、batch=32、amp=False），best checkpoint 存在 `weight/zone2_yolov8n_128_best.pt`。需要从 `.pt` 重导或重新打包时，在仓库根目录执行：

```powershell
$repo = "E:\robot_vision_repo"                              # 改成你的仓库路径
$data = "E:\robot_vision\dataset\zone2_mix\data.yaml"      # 训练数据不在仓库里，改成自己的路径
$py   = "E:\robot_vision\.venv\Scripts\python.exe"
$w    = "$repo\ESP32\识别模型\weight"

# 从 .pt 导出全整数 int8
& $py "$w\训练与导出\export_int8_from_pt.py" `
    --pt "$w\zone2_yolov8n_128_best.pt" `
    --data $data --imgsz 128 `
    --out "$w\zone2_yolov8n_128_int8.tflite"

# 打包成 C 数组（默认输出到 ..\zone2_model_data.cpp / .h）
& $py "$w\训练与导出\pack_model.py" --model "$w\zone2_yolov8n_128_int8.tflite"
```

- 当前 YOLOv8n 模型不含分组卷积 / `DEPTHWISE_CONV_2D`，**不需要**跑 `fix_depthwise.py`（它是给 `train_lit.py` 的 yolo11 模型用的）。
- 仓库里的 `weight/训练与导出/train_lit.py` 是早先 `zone2_lit` + yolo11n 的训练脚本（默认合并 `zone2_lit_synth` + `zone2_lit_real_aug`，yolo11n 起点、40 epochs、batch=8）；不是生成当前 `zone2_yolov8n_128` 用的配置，不要误当成本模型的复现命令。
- 重新打包后必须重新编译烧录，模型是编译期嵌进固件的。
