# robot_vision

RoboMaster / ROBOCON 2027 赛季「区域二」视觉系统：摄像头看蓝色场地上的 5×5×5 cm 木块，算出木块和色垫的坐标，交给决策层。

- **主线（v2）**：ESP32-S3 板内 TFLM int8 推理，算完直接串口 `$CMD` 给 STM32，已上板跑通。
- **对照（v1）**：早期在电脑上跑 YOLO 的链路，仍可运行，用于比对和兜底。

两条链路用的固件、脚本完全不同，**别混着用**。

| | v2 板端推理（主线） | v1 PC 推理（对照） |
| --- | --- | --- |
| 推理在哪 | ESP32-S3 板内（TFLM，128×128 全 int8） | 电脑（YOLO / 颜色基线） |
| 板上传什么 | 框和决策结果，串口发给 STM32 | 640×480 JPEG，Wi-Fi 发给电脑 |
| 固件 | `esp32/zone2_nav/zone2_nav.ino` | `esp32/robot_cam/robot_cam.ino` |
| 入口 | `tools/build_zone2.ps1` | `pc/vision_server.py` + `pc/simulate_esp.py` |

## 目录

```
esp32/    固件：zone2_nav 是主线，其余是探针和备选方案
pc/       电脑侧：训练、导出 int8、决策仿真、证据回放、串口联调
tools/    构建与辅助脚本（PowerShell / Python）
docs/     文档，先看 00_项目总览 和 01_文档索引
.vscode/  IntelliSense 与任务配置，工程打开即零报错
```

## 上手

终端用 **PowerShell 7（`pwsh`）**，别用系统自带的 5.1——本机 AppLocker 会拦 arduino-cli 派生的进程，5.1 下编译必失败。

```powershell
.\tools\build_zone2.ps1               # 编译主固件
.\tools\build_zone2.ps1 -Port COM4    # 烧录
.\tools\build_zone2.ps1 -Monitor COM4 # 看串口日志

python -m pyflakes pc tools           # 代码自检，应无输出
ruff check pc tools
```

v1 链路不用板子也能跑（模拟器发帧 + PC 推理），完整用法见 `docs/05_v1_PC链路说明.md`。

## 实测数字

| 项 | 数字 |
| --- | --- |
| 主固件体积 | 3,574,542 B（16 MB Flash 的 21%） |
| 板端整体帧率 | 0.23 fps（每 3 帧解码 + 推理一次） |
| QVGA JPEG 解码 | 79~81 ms，当前瓶颈 |
| tensor arena | 1,364,444 B，只能放 PSRAM |
| 模型精度 | 训内 val mAP50 0.9979，边界集 0.9974 |
| v1 往返延迟 | UDP 中位 9.9 ms，换 YOLO 后端 35.9 ms |

## 已知限制

- 板端 0.23 fps 卡在 JPEG 解码，不是模型算不动。
- 决策阈值按合成 + 实拍混合数据标定，真机光照仍需复核（`docs/失败案例摘要.md`）。
- 颜色基线检测器只用于联调，不是比赛方案。

## 文档

| 文档 | 解决什么 |
| --- | --- |
| `docs/00_项目总览.md` | 全量目录地图、每条链路的入口、命令速查 |
| `docs/01_文档索引.md` | 二十多篇文档分别什么时候翻 |
| `docs/02_代码规范.md` | 这个仓库现行的写法约定 |
| `docs/03_代码体检与优化报告.md` | 这次梳理改了什么、怎么验证的 |
| `docs/04_VSCode零报错配置.md` | 打开工程不再满屏红波浪线 |
| `docs/05_v1_PC链路说明.md` | v1 链路完整用法：标定、数据闭环、训练、排障 |
