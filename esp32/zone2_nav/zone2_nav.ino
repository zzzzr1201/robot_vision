/*
 * zone2_nav.ino —— 区域二：板端视觉导航固件（规则 V1.3）
 *
 * 链路：OV3660 采集 → 板端 YOLO(int8, TFLM+ESP-NN) → 决策 → UART 指令给 STM32
 *       → LittleFS 落盘留证（原帧 / 检测结果 / 发出的指令 / 运行日志）
 *
 * 规则依据（V1.3）：
 *   4.6  摄像、YOLO 推理、导航决策必须在车载 ESP32 完成；断开电脑和无线仍能跑
 *   4.6  输出红区/蓝区的类别、位置、置信度；据此向 STM32 发转向/前进/停车
 *   4.6  必须保存带时间戳的摄像原帧、板端 YOLO 输出、STM32 接收指令、运行日志
 *   6.2  成功 = 底盘投影 >50% 进入蓝区 且连续停稳 2 秒
 *
 * 本固件不连 Wi-Fi、不连电脑，纯机载闭环。
 *
 * ─────────────────────────────────────────────────────────────────────
 * 编译/烧录（实测可用；custom 分区表 + 16M + opi PSRAM + CDC：
 *             "custom" 方案见同目录 partitions.csv，模型见 zone2_model_data.cpp）
 *   $fqbn = "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=custom,CDCOnBoot=cdc"
 *   arduino-cli compile --fqbn $fqbn --output-dir esp32\build_zone2 esp32\zone2_nav
 *   arduino-cli upload  --fqbn $fqbn -p COM4 --input-dir esp32\build_zone2 esp32\zone2_nav
 *
 * 推理栈：ESP_TF 2.1.2（Espressif esp-tflite-micro 的 Arduino 封装）+ esp-nn 的
 *         ESP32-S3 汇编内核。开法在同目录 build_opt.h：
 *             -DESP_NN -DCONFIG_NN_OPTIMIZED -DARCH_ESP32_S3
 *         （少了这三行也能跑，但会退回纯 C 参考内核，慢一个数量级，务必确认
 *          启动日志里出现 "esc-nn" 那行和实测 infer 毫秒数）
 *
 * 串口命令（115200，USB CDC）：
 *   d / dump      把 evidence 目录里的文件名列出来
 *   l / ls        同上
 *   p <path>      打印（hex+ascii）一个小文件，用于把日志拷回电脑
 *   r / run       提前开始一轮（跳过倒计时）
 *   s / stat      打印当前状态（含推理统计）
 *   v             切换"每次推理都打印检测框"（cls conf x0 y0 x1 y1）
 *   u <nbytes>    接收一张 320×240 JPEG（紧跟 nbytes 个原始字节）做一次板端推理，
 *                 打印检测结果。用于离线验证框对不对，不需要摆场地。
 *                 电脑侧：tools\push_image.ps1
 *   b / bench     诊断：打印 CPU 频率、PSRAM 拷贝带宽，并跑一次 Invoke 后按算子
 *                 聚合耗时（定位"慢在哪一层"用，实测靠它抓到 LOGISTIC 吃掉 34 秒）
 *   c / clear     删掉 /logs 和 /frames 里的证据文件（LittleFS 只有 1 MB）
 *
 * 推理节奏：SNAP/CONFIRM 每帧都推理（实测单帧 ~2.3 s），ACT 段直接 return 不推理。
 *           旧的"每 INFER_EVERY_FRAMES 帧推理一次"跳帧已不适用台阶式状态机，
 *           该常量只做日志/元数据标注，不参与跳帧控制。
 *           $CMD 发送在 core 0 的独立任务里，主循环卡在推理里也不影响 10 Hz。
 *
 * ⚠ 推理有两种实现，见下方 Infer 抽象：
 *   ColorInfer —— 颜色阈值，只用于联调和"模型没上板"时兜底，**不是比赛方案**
 *   TflmInfer  —— 板端 YOLO（int8 tflite），比赛用这个
 */

#include "esp_camera.h"
#include "img_converters.h"          // fmt2rgb888：JPEG → RGB888
#include "esp_heap_caps.h"
#include <LittleFS.h>
#include <SD_MMC.h>                  // 现场换模型：从 SD 卡读 /zone2/model.tflite
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

// 板端推理栈（ESP_TF = esp-tflite-micro + esp-nn）
#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "esp_timer.h"

#include "zone2_model_data.h"        // const unsigned char zone2_model_tflite[]
#include "rec_parse.h"               // STM32 上行证据解析（纯 C++，PC 有单测）

// =====================================================================
// 1. 要改的地方（几乎全是等电控/机械给数的 TODO）
// =====================================================================

// ---- 和 STM32 的串口（TODO(电控) E2/E3/E4）----
#define STM32_BAUD     115200     // TODO(电控) E3
#define STM32_TX_PIN   43         // TODO(电控) E2：ESP32 的 TX → STM32 的 RX
#define STM32_RX_PIN   44         // TODO(电控) E2：ESP32 的 RX ← STM32 的 TX
#define CMD_PERIOD_MS  100        // 指令发送周期 10 Hz（STM32 侧 300ms 失联停车）

// ---- 摄像头引脚：已在本机实测可用（OV3660, PID=0x3660），别乱改 ----
#define CAM_PIN_PWDN  -1
#define CAM_PIN_RESET -1
#define CAM_PIN_XCLK  15
#define CAM_PIN_SIOD  4
#define CAM_PIN_SIOC  5
#define CAM_PIN_D7    16
#define CAM_PIN_D6    17
#define CAM_PIN_D5    18
#define CAM_PIN_D4    12
#define CAM_PIN_D3    10
#define CAM_PIN_D2    8
#define CAM_PIN_D1    9
#define CAM_PIN_D0    11
#define CAM_PIN_VSYNC 6
#define CAM_PIN_HREF  7
#define CAM_PIN_PCLK  13

// 采集用 QVGA（320×240）：模型输入 320，VGA 解码一帧要 ~200 ms，
// 会导致 cam_hal:FB-OVF 刷屏且拖慢决策；QVGA 视场角不变、证据文件也小 4 倍
#define FRAME_SIZE    FRAMESIZE_QVGA
#define JPEG_QUALITY  12

// 训练/导出的输入尺寸，必须和模型一致（模型里写死了，对不上 begin() 直接返回 false）。
// 2026-11-24 的输入尺寸扫描（192/160/128）结论：128 最快（实测 2.2 s/帧）且 mAP50 不掉，
// 所以默认值定 128。换尺寸 = 改下面这一个数字 + 重新 pack 模型 + 重新编译烧录。
// ⚠ 别用 build_opt.h 的 -D 来传这个值：改动 build_opt.h 不会让 arduino-cli 重编 .ino，
//    实测会出现"模型是 128、固件还按 160 编译"的错配（begin() 会报输入形状不一致）。
#ifndef ZONE2_INPUT
#define ZONE2_INPUT   128             // 默认值 = 扫描后的推荐配置
#endif
#define MODEL_INPUT   ZONE2_INPUT

// ---- 推理节奏 ----
// 单帧推理实测 ~1 s（见 docs\板端推理接入记录.md），逐帧解码（83ms）+ 推理会把
// 帧率拖到 1 fps 以下、还会让 FB 排队溢出。所以每 N 帧才解码+推理一次，
// 其余帧只把 JPEG 帧取走丢掉（保帧新鲜，避免驱动里积压旧帧）。
#define INFER_EVERY_FRAMES  1     // 实际 SNAP/CONFIRM 每帧都推理（ACT 不推理），仅作日志标注

// 模型加载失败时的行为：0 = 直接判 FAIL（比赛固件必须用 0），1 = 退回颜色兜底（仅联调）
#ifndef ALLOW_COLOR_FALLBACK
#define ALLOW_COLOR_FALLBACK 0
#endif

// ---- 推理 tensor arena ----
// 实测（docs\板端推理接入记录.md）：320 输入要 1,364,444 B，只能放 PSRAM，而这块板子
// PSRAM 拷贝带宽只有 19 MB/s → 卷积被带宽拖死（12.88 s/帧）。
// 所以策略是 **内部 SRAM 优先**：内部 SRAM 的读写是 ~1 GB/s 量级，激活值只要进去，
// 卷积立刻从"带宽瓶颈"变回"算力瓶颈"（这正是 esp-dl 快的真正原因）。
// 装不下（或内部堆不够）才退回 PSRAM —— 两个选择都在串口打印出来，不许猜。
//
// ★ 坑（2026-11-24 实测）：**不能**用"从小往大试 AllocateTensors"的办法找最小 arena。
//   这个 TFLM 版本在 arena 不够时不会干净地返回 kTfLiteError，而是在
//   micro_allocator.cc:222 的 TFLITE_DCHECK(result != nullptr) 直接 abort()：
//     Failed to allocate tail memory. Requested: 36, available 4, missing: 32
//     abort() was called at PC 0x4200c1ad  → 板子复位重启
//   所以改成两步：
//     ① ZONE2_ARENA_BYTES == 0（试算模式）：给一个**肯定够大**的 PSRAM arena，
//        AllocateTensors 成功后打印 arena_used_bytes() 的实测值；
//     ② ZONE2_ARENA_BYTES == 实测值+余量（正式模式）：按这个数选址，内部 SRAM 优先。
//   同一份模型两次 AllocateTensors 的规划是确定的，所以②不会再触发上面的 abort。
#define ZONE2_ARENA_BYTES   524288   // 0 = 试算模式；正式烧录时填①量出来的字节数
#define ARENA_ANCHOR_320_USED (1364444u)  // 320 输入在 PSRAM 上实测的 arena_used_bytes()
#define ARENA_PROBE_FACTOR  3   // 试算模式给 估算值×3，保证一定能成功
#define ARENA_INTERNAL_FLOOR (40u << 10)  // 内部 SRAM 装完 arena 后至少还要剩这么多给系统

// 从 SD 卡加载模型（现场换 A/B 两套模型用，见 docs\多视角重训报告.md）
//   SD：CLK=39 / CMD=38 / D0=40，1 线模式，SD_MMC.begin("/sdcard", true)
//   路径固定 /zone2/model.tflite；找不到/读不出来/不是 tflite 就退回内置模型
#define SD_MODEL_PATH        "/zone2/model.tflite"
#define SD_MODEL_MAX_BYTES   (4u << 20)   // 4 MB 上限，防止误放了别的文件把 PSRAM 吃光

// ---- 相机安装常数（★ 俯角是唯一还没给机械的数，见 docs\阈值标定记录.md）----
// 这三个数只影响"把画面比例换算成物理位置"这一步（estYFromTop）。俯角给了一改就行，
// 不用重标任何比例阈值 —— 这是本轮把阈值写成物理量而不是像素比例的原因。
#define CAM_HEIGHT_MM     250.0f   // 机械口头：≈250 mm（已确认参数 第 4 节）
#define CAM_PITCH_DEG      20.0f   // ★ 未确认；合成数据里的假设值。实测后改这一行
#define CAM_FOV_H_DEG      65.0f   // OV3660 大致水平视场（未标定）
#define PAD_FAR_Y_MM     1500.0f   // 蓝垫**远边** y=1500（场地几何，固定）

// ---- 进入判定（把旧的"像素比例"换成"物理位置 + 比例"，都是分辨率无关量）----
// 为什么不再用面积阈值：实测（docs\阈值标定记录.md 表 A1）蓝区框面积占比
// **先升后降**，峰值 0.30 在 y≈525，进入蓝区时反而掉到 0.15 以下；旧阈值
// ENTER_AREA_RATIO=0.42 在这条轨迹上**永远不可能达到**（峰值只有 0.30）。
#define ENTER_Y_MM         950.0f   // 判定"已进入"的纵向位置（底盘投影>50% 的最坏情况）
#define ENTER_BOTTOM_MIN    0.95f   // 仅日志参考，**不参与进入判定**：画面底沿看不到车脚下 245mm，贴底≠压上垫子
#define ENTER_AREA_MIN      0.18f   // 面积下限，只用来挡"细长碎片"误检（不是主判据）
#define ENTER_E_MAX         0.30f   // 横向必须已对准（= 不再处于"正在转向"的状态）
#define NEAR_Y_MM          700.0f   // 末段起点：从这里开始减速（采样要密）
#define STOP_CONFIRM_MS     2000    // 进入判定连续满足 ≥2 秒（用时间戳累加，不用帧数）

// ---- 转向：小步修正（开环、无航向闭环，一次多转 1° 都是事故）----
// 死区做滞环：|e| 超过 DEAD_ON 才开始转，低于 DEAD_OFF 才停止 —— 避免左右反复横跳。
// 单次转角由"时间截断"限住（见 planDrive）：主循环一次决策要 2.6 秒，光限制 arg
// 限不住角度，必须在 10 Hz 指令任务里把转向**只发一小段**，然后回直行。
#define DEAD_ON             0.30f   // 滞环上沿：|e| 大于这个 → 开始转
#define DEAD_OFF            0.15f   // 滞环下沿：|e| 小于这个 → 停止转（死区）
#define TURN_ARG              30    // 转向强度（旧值 60 太大，见记录"新旧对照"）
#define TURN_GAIN_DEG_PER_E  30.0f  // 每 1.0 的 |e| 误差对应 30° 修正
#define TURN_MIN_DEG          2.0f  // 单次最小转角（太小的 burst 到不了 10 Hz 粒度）
#define TURN_MAX_DEG_FAR     12.0f  // 远段单次最大转角
#define TURN_MAX_DEG_NEAR     8.0f  // 末段单次最大转角（离得近，角度更敏感）

// ---- 车速与帧率匹配：一次决策最多走多远 ----
// 实测（已确认参数 第 5 节）：单帧推理 1.9~2.1 s，两次决策间隔 **2.634 s**。
// 所以"单帧位移 ≤ 250 mm" ⇒ 平均速度 ≤ 95 mm/s；末段取 120 mm/帧 ⇒ 46 mm/s。
//
// 2026-12-11 重写：速度不再假设成过零点的直线，改成"死区 + 斜率"（见下）。
// 关键改动是**位移不够时不再把占空比压到死区以下**，而是保持 CRUISE_ARG（35%）、
// 只发一段更短的时间（duty 就是"占空比 × 时间"的那个时间比例）。
// 这样 25%~35% 的扭矩都在死区之上，软垫上也推得动，而单帧位移的上界仍由
// budget ÷ 实测速度 卡住 —— 速度估错只影响走多快，不影响最多走多远。
#define STEP_MM_FAR        250.0f   // 远段每帧位移预算
#define STEP_MM_NEAR       120.0f   // 末段每帧位移预算

// ===== 速度模型（2026-12-11 按实车电机重算，替换旧的线性 600mm/s 假设）=====
// 实车件：JGA25-370-1260（12V / 21.3:1 / 堵转1.3A）+ Ø80 麦轮
//   轮周长 251.3 mm；空载 280 rpm = 1173 mm/s；额定 220 rpm = 921 mm/s
//   实车按额定再打 0.85 折（垫面滚阻 + 滚子侧滑）→ 100% 占空比约 780 mm/s
// 真实曲线不是过零点的直线，而是有死区：
//     v(d) = K * (d - DEADZONE)，  K = SPEED_MM_S_AT_100 / (100 - DEADZONE)
// 旧写法有两个致命叠加：SPEED=600 把速度低估近一倍，发送前又 ×0.4，
// 结果"预算 250 mm/帧"算出来是 6% 占空比 —— 连死区都没过，轮子根本不转。
#define SPEED_MM_S_AT_100    780.0f  // ★ 100% 占空比车速（待实测：F,35 跑 2 s 量位移）
#define SPEED_DUTY_DEADZONE   15.0f  // ★ 电机死区（占空比%）；F,10 起每次 +2 实测
#define YAW_DEG_S_AT_100     200.0f  // ★ 100% 占空比原地转角速度（待实测：L,30 跑 1 s 量角度）
#define CRUISE_ARG            35     // 巡航占空比：位移不够时不降占空比，改为"少发一段"
                                     // （25% 占空比扭矩只剩 4 N，软垫上可能推不动）
#define FWD_ARG_MIN           18     // arg 托底：必须明显高于死区，否则轮子不转
#define FWD_ARG_MAX           40     // 内部 arg 上限 = 上线硬上限（电控 CMD_DUTY_LIMIT=40，超了也被它削）

// ---- 起步直行段（2026-12-11 新增）----
// 起点固定在 y≈75，蓝垫边 y=750，隔着 675 mm。这个距离上蓝垫在画面里只有一条窄带，
// 模型可能连续几帧检不到 —— 旧逻辑"看不见就原地盲转"，车一动不动，最后 12 s 判失败。
// 现在改成：第一次看不见蓝区时，先直线推进一段（开环、有上界），把距离压到 250 mm 左右，
// 再交给视觉。这一段就是"区域二路径"的第一段，也是唯一一段开环直行。
#define APPROACH_MM          450.0f  // 起步直行距离（y 75 → 525，蓝垫边还剩 225 mm）
#define APPROACH_ARG          32     // 起步占空比（35% 左右扭矩够、又不至于冲太快）
#define LAUNCH_SAFE_MS       6000    // 起步段时长上限：算出来超过它就不发，防算错冲出去

// ---- 上线 arg 的口径（2026-12-11 改：内部 arg 就是占空比，只折算一次）----
// 电控侧 CCR = 上线 arg（占空比百分比），自动模式不限幅。
// 旧版这里是 0.4：内部 arg 按"100 = 40% 占空比"设计，发送时再 ×0.4。
// 但速度常量同样是按"arg100 = 600mm/s"推的，两边都缩一半 → 实际只发 6% 占空比，
// 低于电机死区，车完全不动。现在统一成"内部 arg 直接就是占空比%"，只留这一处硬上限。
// 想整体改口径（比如以后满幅跑），只改 ARG_WIRE_MAX 这一个数。
#define ARG_WIRE_SCALE     1.0f    // 上线 arg = 内部 arg × 1.0（不再二次折算）
#define ARG_WIRE_MAX        40     // 上线 arg 硬上限（占空比 40%，对齐电控 CMD_DUTY_LIMIT）
#define CYCLE_MS_INIT      2634.0f  // 帧周期初值（实测 2.634 s），运行中按实测平滑

// ---- 检测解码参数 ----
// CONF_MIN 是"转向用"的门（要 e 可信，所以严一点）。
// CONF_MIN_ENTER 是"进入判定用"的门：板端实测（喂 y1000_ctr 那张图）int8 模型
// 给出 conf=0.516，而 PC 上同一张图的浮点模型是 0.73 —— int8 在"蓝垫铺满画面"
// 这种分布外位姿上掉分明显。进入判定另有 yest≥950 / area≥0.18 / |e|≤0.30
// 三道几何约束兜底（bottomY 只进日志、不参与判定），误检很难同时满足，所以这里放宽到 0.35，换来的是
// "接近入口时不会因为某一帧 0.44 就把 2 秒计时打断"。
#define CONF_MIN        0.45f         // 转向/找目标的置信度门
#define CONF_MIN_ENTER  0.35f         // 进入判定的置信度门（更低，靠几何约束兜底）
#define NMS_IOU         0.45f         // 同类框 IoU 超过这个就抑制
#define MAX_DET         8             // 最多留给决策几个框（Det dets[8]）
#define LOST_STOP_MS    16000         // 连续看不见蓝区这么久 → 停车
                                      // 必须盖住：起步直行 3.2 s + 两次盲转 ≈ 1.5 s + 中间 3 次推理
                                      //（旧值 12000 是按"没有起步段"算的，加了起步段会误杀）

// ---- 台阶式状态机（v2）：步数与盲转上限 ----
#define PHOTO_MAX        16      // 单轮最多推理/拍照次数（正常一轮 6~8 步，留一倍余量）
#define DEBUG_STREAM_FRAMES 1    // 1=每步把用于推理的原始帧推给 PC（tools/live_stream.py 显示）；比赛可设 0
#define BLIND_MAX        2       // 未见蓝区的盲转次数上限
#define BLIND_DEG_FIRST  45.0f   // 第 1 次盲转 45°（成本 1.67 s）
#define BLIND_DEG_SECOND 90.0f   // 第 2 次反向 90°，从 -45° 扫到 +45°，覆盖 ±77.5°
#define BLIND_ARG        30      // 盲转转向强度（★待真机标定）
#define BLIND_FIRST_LEFT 1       // 首次盲转方向默认：1=左 0=右（可被串口 side 命令覆盖）
#define ACT_TIMEOUT_MS   8000    // 动作段最长容忍：planMs 是开环推算，底盘卡死/超预估时强制退出，不熬到 60s 总超时

// ---- 旧参数（本轮被替换，名字留在记录里方便对照，代码里不再使用）----
// DEADBAND 0.22 / TURN_ARG 60 / FWD_ARG 55 / CRAWL_ARG 35 / STABLE_FRAMES 3
// ENTER_AREA_RATIO 0.42 / ENTER_BOTTOM_Y 0.72 / STOP_HOLD_MS 2000

#define RUN_TIMEOUT_MS  60000          // 一轮限时 60 秒
#define START_DELAY_MS  8000           // 上电到发令的等待（TODO(队长) C3）
// 上电后是否自动起跑：
//   1 = 上电倒计时 8 s 自动开跑（比赛现场）
//   0 = 一直等串口/网页敲 r（上车调试、台架标定）—— 避免"插上 USB 车就自己冲出去"
#define AUTO_START_ON_BOOT 0

// ---- 证据落盘 ----
#define MAX_SAVED_FRAMES   60          // 单轮最多存 60 张（spiffs 已扩到 2 MB）

// ---- 串口喂图验证 ----
#define UPLOAD_MAX_BYTES  (96 * 1024)  // 一张 320×240 q30 JPEG 约 10~20 KB

// =====================================================================
// 2. 检测结果与推理接口
// =====================================================================

// ---- 逐算子计时器（只为诊断用，命令 b 会打印）----
// TFLM 会在每个算子前后调 BeginEvent/EndEvent，tag 就是算子名（"CONV_2D" 等）。
class OpProf : public tflite::MicroProfilerInterface {
 public:
  static const int MAXE = 640;
  const char *tag[MAXE];
  uint32_t    st[MAXE], du[MAXE];
  int         n = 0;
  void reset() { n = 0; }
  uint32_t BeginEvent(const char *t) override {
    if (n >= MAXE) return 0xFFFFFFFFu;
    int s = n++;
    tag[s] = t;
    st[s] = (uint32_t)esp_timer_get_time();
    du[s] = 0;
    return (uint32_t)s;
  }
  void EndEvent(uint32_t h) override {
    if (h >= (uint32_t)n) return;
    du[h] = (uint32_t)esp_timer_get_time() - st[h];
  }
};
OpProf g_prof;

struct Det {
  int   cls;          // 0=blue_zone(目标) 1=red_zone
  float conf;
  float x0, y0, x1, y1;   // 原图像素坐标
};

struct Decision {
  int   cmd;          // 主指令 0=F 1=L 2=R 3=S（占空比段之后的那一段）
  int   arg;
  int   turnCmd;      // 周期**前段**的转向（0/1/2；3 表示不转）
  int   turnArg;
  uint32_t turnMs;    // 前段持续多久（"小步"就是靠它把角度截断的）
  uint32_t runMs;     // 中段直行多久（= 占空比 × 周期）
  float e;            // 横向偏差
  float areaRatio;    // 蓝区框面积 / 画面
  float bottomY;      // 蓝区框底边 / 画面高
  float topY;         // 蓝区框顶边 / 画面高  ← 随接近**单调**上升
  float yEst;         // 由 topY 反推的自车纵向位置(mm)，负=还没进场，大=已深入
  float conf;         // 蓝区框置信度（0 = 没看见）
  int   pickIdx;      // 选中框在 dets 里的下标（证据/日志用，-1=没选中）
  bool  hasBlue;
};

#define DEG2RAD 0.017453293f
#define RAD2DEG 57.295780f

// 由"蓝区框顶边比例"反推自车纵向位置 y(mm)。
//
// 原理：蓝区框的顶边 = 蓝垫**远边**（场地 y=1500，固定不变）在画面里的位置。
// 相机看得见的最近地面点在 height/tan(pitch+vfov/2) 处，所以远边一旦滑到
// 画面顶外/顶边上，就说明车已经深入蓝区（实测 pitch=20° 时 y>1255 蓝垫整个
// 滑出近场，框会消失 —— 这是"停车必须发生在 1255 之前"的硬约束）。
//
//     u = (top - 0.5) * (h/w) * 2*tan(fov/2)   = tan(theta - pitch)
//     theta = atan(u) + pitch                  # 该地面点的视线俯角
//     y = PAD_FAR_Y - height/tan(theta)
//
// 只用到**比例**（h/w 是画面宽高比、top 是 0~1 比例），所以对分辨率完全不敏感：
// 320×240 和 640×480 算出来一模一样。
float estYFromTop(float topRatio, int w, int h) {
  const float k = ((float)h / (float)w) * 2.0f *
                  tanf(0.5f * CAM_FOV_H_DEG * DEG2RAD);
  const float u = (topRatio - 0.5f) * k;
  const float theta = atanf(u) * RAD2DEG + CAM_PITCH_DEG;
  if (theta <= 0.05f) return -1.0e6f;         // 远边在水平线以上 → 远得没边
  return PAD_FAR_Y_MM - CAM_HEIGHT_MM / tanf(theta * DEG2RAD);
}

// 按"每帧位移预算"算 (arg, 时间比例)。
//   arg  = 上线占空比%（1 计数 = 1%），直接发，不再二次折算
//   duty = 这一帧里真正发 F/L 的时间比例（0~1），剩下时间发 S
// 规则：
//   需要的占空比 ≥ CRUISE_ARG → 直接按需要的占空比跑满整个周期
//   需要的占空比 <  CRUISE_ARG → 保持 CRUISE_ARG（扭矩够），只跑 duty 那么长的时间
// 为什么不再往 15% 以下压：25% 占空比时四轮合计推力只剩约 4 N，
// 5 kg 的车在垫面上滚阻就有 2.5~5 N，压下去就是"指令发了、车不动"。
void speedForBudget(float budgetMm, float cycleMs, int *arg, float *duty) {
  if (cycleMs < 300.0f) cycleMs = 300.0f;
  const float want = budgetMm * 1000.0f / cycleMs;                        // mm/s
  const float K = SPEED_MM_S_AT_100 / (100.0f - SPEED_DUTY_DEADZONE);     // mm/s 每 1%
  const float dNeed = SPEED_DUTY_DEADZONE + want / K;                     // 需要的占空比
  if (dNeed >= (float)CRUISE_ARG) {
    *arg  = (int)lroundf(fminf(dNeed, (float)FWD_ARG_MAX));
    *duty = 1.0f;
  } else {
    *arg  = (int)CRUISE_ARG;
    const float vCruise = K * ((float)CRUISE_ARG - SPEED_DUTY_DEADZONE);
    *duty = (vCruise > 1.0f) ? fmaxf(0.15f, want / vCruise) : 1.0f;
  }
}


class Infer {
 public:
  virtual ~Infer() {}
  virtual bool begin() = 0;
  virtual int  run(const uint8_t *rgb, int w, int h, Det *out, int maxOut) = 0;
  virtual const char *name() = 0;
  virtual uint32_t lastMs() { return 0; }     // 上一次 run() 的耗时（含预处理+NMS）
  virtual uint32_t arenaUsed() { return 0; }  // TFLM 的 tensor arena 实际占用
  virtual uint32_t arenaSize() { return 0; }
  virtual const char *arenaLoc() { return "-"; }  // "INTERNAL" / "PSRAM"
  virtual uint32_t allocMs() { return 0; }
  virtual int      ops() { return 0; }
  virtual uint32_t modelBytes() { return 0; }        // 实际加载的模型字节数
  virtual const char *modelSource() { return "-"; }  // "SD" / "内置flash"
  virtual const char *modelName() { return "-"; }    // 文件名
};

// ---------------------------------------------------------------- 颜色兜底
// 只用于联调 / 模型未上板时验证链路。比赛方案必须是 TflmInfer。
class ColorInfer : public Infer {
 public:
  bool begin() override { return true; }
  const char *name() override { return "color(fallback)"; }

  int run(const uint8_t *rgb, int w, int h, Det *out, int maxOut) override {
    // 极简做法：RGB 三个通道的对比度就够判红了 —— 蓝垫 B 明显大于 R，
    // 红垫 R 明显大于 B。这里不用 HSV，省掉 3 次浮点转换。
    int cnt = 0;
    long sumBx = 0, sumBy = 0, nBlue = 0;
    long sumRx = 0, sumRy = 0, nRed = 0;
    for (int y = 0; y < h; y += 2) {
      const uint8_t *row = rgb + (size_t)y * w * 3;
      for (int x = 0; x < w; x += 2) {
        int r = row[x * 3 + 0], g = row[x * 3 + 1], b = row[x * 3 + 2];
        if (b > r + 35 && b > 70) { sumBx += x; sumBy += y; nBlue++; }
        else if (r > b + 45 && r > 90) { sumRx += x; sumRy += y; nRed++; }
      }
    }
    int total = (w / 2) * (h / 2);
    // 用"质心 + 固定比例框"凑一个框出来，只为把链路跑通
    if (nBlue > total * 0.03 && cnt < maxOut) {
      int cx = sumBx / nBlue, cy = sumBy / nBlue;
      float half = sqrtf((float)nBlue) * 3.0f;
      out[cnt++] = {0, 0.90f,
                    (float)fmax(0, cx - half), (float)fmax(0, cy - half),
                    (float)fmin(w - 1, cx + half), (float)fmin(h - 1, cy + half)};
    }
    if (nRed > total * 0.03 && cnt < maxOut) {
      int cx = sumRx / nRed, cy = sumRy / nRed;
      float half = sqrtf((float)nRed) * 3.0f;
      out[cnt++] = {1, 0.90f,
                    (float)fmax(0, cx - half), (float)fmax(0, cy - half),
                    (float)fmin(w - 1, cx + half), (float)fmin(h - 1, cy + half)};
    }
    return cnt;
  }
};

// ---------------------------------------------------------------- 板端 YOLO
// 模型：weights\zone2_int8_full.tflite（由 pc\train_zone2.py 导出后，取
//       best_saved_model\best_full_integer_quant.tflite —— 那个才是全 int8；
//       目录里的 *_int8.tflite 是 fp32 进出的"动态范围量化"，TFLM 直接拒收）
//   - 输入 int8 [1,320,320,3]，量化 (scale=1/255, zp=-128) → 等价于 rgb-128
//   - 输出 int8 [1,6,2100]，行 = cx,cy,w,h,c0,c1（归一化到 320×320），
//     2100 = 40×40 + 20×20 + 10×10 三个 stride 的 anchor 数
//
// 预处理：QVGA 320×240 → 等比 letterbox 到 320×320（scale=1.0，上下各补 20...40 行灰边）
//        letterbox 参数记下来，出框后按同一套参数逆映射回 320×240。
// 后处理：在 int8 空间直接比阈值（省 2100 次反量化），贪心取最大分框 → 抑制同类
//        重叠 anchor（把它们的分数改写成 zp 就地抹掉）→ 循环取下一个，天然按置信度降序。
// SD 卡必须在摄像头初始化之前挂载：这颗板子 SD 用 39/38/40，摄像头一 init 就把这批脚配走，
// 之后 SD_MMC.begin 会一直失败（实测：先挂 SD 能挂上，后挂就挂不上）
bool g_sdPreMounted = false;
int  g_sdKhz = 0;             // 最终挂上的时钟（kHz），0=没挂上

// 逐档降频试挂（只用 1 线：4 线的 D3=GPIO43 会抢串口 TX）。
// 2026-12-11 实测（sd_probe3 只读扫引脚）：**必须显式 setPins(39,38,40)**，
// 不设就一路 sdmmc_card_init failed (0x107)；设上之后 20 MHz 一次就挂上，SDHC 15000 MB。
static bool sdMountBest(const char *tag) {
  static const int kKhz[] = {20000, 10000, 4000};
  for (int i = 0; i < 3; ++i) {
    SD_MMC.end();
    delay(30);
    const bool pinOk = SD_MMC.setPins(39, 38, 40);
    const bool r = pinOk && SD_MMC.begin("/sdcard", true, false, kKhz[i]);
    Serial.printf("[sd] %s setPins=%d %d kHz -> %s type=%d\n", tag, (int)pinOk, kKhz[i],
                  r ? "OK" : "fail", (int)SD_MMC.cardType());
    if (r) {
      g_sdKhz = kKhz[i];
      return true;
    }
  }
  SD_MMC.end();
  return false;
}

class TflmInfer : public Infer {
 public:
  const char *name() override { return "yolo(tflm+esp-nn)"; }
  uint32_t lastMs() override { return m_lastMs; }
  uint32_t arenaUsed() override { return m_arenaUsed; }
  uint32_t arenaSize() override { return m_arenaSize; }
  const char *arenaLoc() override { return m_arenaInternal ? "INTERNAL" : "PSRAM"; }
  uint32_t allocMs() override { return m_allocMs; }
  int      ops() override { return m_ops; }
  uint32_t parseMs() { return m_parseMs; }
  uint32_t modelBytes() override { return m_modelLen; }
  const char *modelSource() override { return m_source.c_str(); }
  const char *modelName() override { return m_modelName.c_str(); }

  bool begin() override {
    // --- 0) 模型来源：SD 卡优先，找不到退回编进 flash 的内置模型 ---
    //     现场"两套模型换着用"就是靠这里：把 A 或 B 改名成 /zone2/model.tflite
    //     覆盖到 SD 卡上，重启即可，**不用重编译、不用重烧**。
    //     app 分区只有 5 MB，装不下两套 2.9 MB 的 int8 模型，所以只能从 SD 读。
    const uint8_t *modelData = zone2_model_tflite;
    uint32_t modelLen = zone2_model_tflite_len;
    m_source = "内置flash";
    m_modelName = "zone2_model_data.cpp";

    if (loadModelFromSd(&modelData, &modelLen)) {
      m_source = "SD";
    }

    // --- 1) 模型：内置的那份就在 flash 里被 XIP 读；SD 那份已经拷进 PSRAM ---
    uint32_t t0 = millis();
    m_model = tflite::GetModel(modelData);
    m_parseMs = millis() - t0;
    if (!m_model || m_model->version() != TFLITE_SCHEMA_VERSION) {
      Serial.printf("[infer] 模型 schema 不对（%d != %d）\n",
                    m_model ? (int)m_model->version() : -1, TFLITE_SCHEMA_VERSION);
      if (m_source.equals("SD")) {
        Serial.println("[infer] SD 模型不可用 → 退回内置模型");
        modelData = zone2_model_tflite;
        modelLen = zone2_model_tflite_len;
        m_source = "内置flash";
        m_modelName = "zone2_model_data.cpp";
        m_model = tflite::GetModel(modelData);
        if (!m_model || m_model->version() != TFLITE_SCHEMA_VERSION) return false;
      } else {
        return false;
      }
    }
    m_modelLen = modelLen;
    Serial.printf("[model] 来源=%s  文件名=%s  大小=%u B\n",
                  m_source, m_modelName.c_str(), (unsigned)m_modelLen);

    // --- 2) 算子解析器：只注册这个模型真正用到的 16 个算子 ---
    //     （用 all_ops_resolver 会把几 MB 的算子全链进来，app 分区放不下）
    m_ops = 0;
    if (resolver.AddConv2D() != kTfLiteOk)                { Serial.println("[infer] +CONV_2D 失败"); return false; }
    if (resolver.AddDepthwiseConv2D() != kTfLiteOk)       { Serial.println("[infer] +DEPTHWISE_CONV_2D 失败"); return false; }
    if (resolver.AddAdd() != kTfLiteOk)                   { Serial.println("[infer] +ADD 失败"); return false; }
    if (resolver.AddMul() != kTfLiteOk)                   { Serial.println("[infer] +MUL 失败"); return false; }
    if (resolver.AddSub() != kTfLiteOk)                   { Serial.println("[infer] +SUB 失败"); return false; }
    if (resolver.AddLogistic() != kTfLiteOk)              { Serial.println("[infer] +LOGISTIC 失败"); return false; }
    if (resolver.AddSoftmax() != kTfLiteOk)               { Serial.println("[infer] +SOFTMAX 失败"); return false; }
    if (resolver.AddMaxPool2D() != kTfLiteOk)             { Serial.println("[infer] +MAX_POOL_2D 失败"); return false; }
    if (resolver.AddReshape() != kTfLiteOk)               { Serial.println("[infer] +RESHAPE 失败"); return false; }
    if (resolver.AddConcatenation() != kTfLiteOk)         { Serial.println("[infer] +CONCATENATION 失败"); return false; }
    if (resolver.AddStridedSlice() != kTfLiteOk)          { Serial.println("[infer] +STRIDED_SLICE 失败"); return false; }
    if (resolver.AddPad() != kTfLiteOk)                   { Serial.println("[infer] +PAD 失败"); return false; }
    if (resolver.AddTranspose() != kTfLiteOk)             { Serial.println("[infer] +TRANSPOSE 失败"); return false; }
    if (resolver.AddBatchMatMul() != kTfLiteOk)           { Serial.println("[infer] +BATCH_MATMUL 失败"); return false; }
    if (resolver.AddResizeNearestNeighbor() != kTfLiteOk) { Serial.println("[infer] +RESIZE_NEAREST_NEIGHBOR 失败"); return false; }
    if (resolver.AddQuantize() != kTfLiteOk)              { Serial.println("[infer] +QUANTIZE 失败"); return false; }
    // SPLIT 是 pc\export_int8_tflm.py 打开 disable_group_convolution 之后才出现的
    //（分组卷积被拆成 64 个普通 conv + split），不注册会 "Didn't find op"
    if (resolver.AddSplit() != kTfLiteOk)                 { Serial.println("[infer] +SPLIT 失败"); return false; }
    m_ops = 17;

    // --- 3) tensor arena：内部 SRAM 优先，装不下才退回 PSRAM ---
    //     为什么不能"从小往大试"见上面 ZONE2_ARENA_BYTES 的注释（会 abort 重启）。
    //     两种模式：
    //       ZONE2_ARENA_BYTES == 0 → 试算：给 PSRAM 一大块，成功即打印 arena_used
    //       ZONE2_ARENA_BYTES >  0 → 正式：按这个字节数选址（内部 SRAM 优先）
    {
      const size_t inFree    = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      const size_t inLargest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      Serial.printf("[infer] arena 选址开始：internal free=%u KB largest=%u KB  psram free=%u KB\n",
                    (unsigned)(inFree / 1024), (unsigned)(inLargest / 1024),
                    (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));

      // 面积比估算（锚点就是 320 那份实测值；只用来做合理性检查/日志）
      const size_t est = (size_t)((double)ARENA_ANCHOR_320_USED *
                                  (double)MODEL_INPUT * (double)MODEL_INPUT / (320.0 * 320.0));

      size_t want;
      bool wantInternal = false;
      if (ZONE2_ARENA_BYTES == 0) {
        want = est * ARENA_PROBE_FACTOR;
        Serial.printf("[infer] 试算模式：面积比估算 arena≈%u B，先给 %u B PSRAM 拿实测值\n",
                      (unsigned)est, (unsigned)want);
      } else {
        want = (size_t)ZONE2_ARENA_BYTES;
        wantInternal = (want <= inLargest) && (inFree >= want + ARENA_INTERNAL_FLOOR);
        Serial.printf("[infer] 正式模式：arena 指定 %u B（面积比估算 %u B）→ 内部 SRAM %s\n",
                      (unsigned)want, (unsigned)est,
                      wantInternal ? "装得下，先试内部" : "装不下，用 PSRAM");
      }

      const int nTry = wantInternal ? 2 : 1;
      for (int i = 0; i < nTry && !m_interp; ++i) {
        const bool internal = wantInternal && (i == 0);
        const uint32_t caps = internal ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : MALLOC_CAP_SPIRAM;
        uint8_t *buf = (uint8_t *)heap_caps_aligned_alloc(16, want, caps);
        if (!buf) {
          Serial.printf("[infer] arena %u B 在 %s 申请失败（连续块不够）\n",
                        (unsigned)want, internal ? "内部 SRAM" : "PSRAM");
          continue;
        }
        tflite::MicroInterpreter *ip =
            new tflite::MicroInterpreter(m_model, resolver, buf, want, nullptr, &g_prof);
        uint32_t ta = millis();
        TfLiteStatus st = ip->AllocateTensors();
        if (st == kTfLiteOk) {
          m_arena = buf; m_interp = ip; m_arenaSize = want;
          m_arenaUsed = (uint32_t)ip->arena_used_bytes();
          m_allocMs = millis() - ta;
          m_arenaInternal = internal;
          Serial.printf("[infer] arena 选中 %s  给了 %u B，实测需要 %u B（AllocateTensors %lums）\n",
                        internal ? "内部 SRAM" : "PSRAM", (unsigned)want,
                        (unsigned)m_arenaUsed, (unsigned long)m_allocMs);
          break;
        }
        Serial.printf("[infer] arena %u B 在 %s 上 AllocateTensors 失败（status=%d）\n",
                      (unsigned)want, internal ? "内部 SRAM" : "PSRAM", (int)st);
        delete ip;
        heap_caps_free(buf);
      }
      if (!m_interp) {
        Serial.printf("[infer] arena %u B 放不下（内部 SRAM + PSRAM 都试过）\n", (unsigned)want);
        return false;
      }
      if (ZONE2_ARENA_BYTES == 0) {
        // 试算模式：把"下一版固件该填什么数"直接打出来，省得再算
        Serial.printf("[infer] >>> 实测需要 %u B；内部 SRAM largest=%u KB free=%u KB → %s\n",
                      (unsigned)m_arenaUsed, (unsigned)(inLargest / 1024), (unsigned)(inFree / 1024),
                      ((m_arenaUsed + 4096 <= inLargest) &&
                       (inFree >= m_arenaUsed + 4096 + ARENA_INTERNAL_FLOOR))
                          ? "装得下，把 ZONE2_ARENA_BYTES 设成它（+4096）再烧一次"
                          : "装不下，只能留在 PSRAM");
      }
    }

    // --- 4) 记下输入输出的量化参数和形状 ---
    m_in  = m_interp->input(0);
    m_out = m_interp->output(0);
    if (!m_in || !m_out) { Serial.println("[infer] 取不到输入/输出张量"); return false; }
    if (m_in->type != kTfLiteInt8 || m_out->type != kTfLiteInt8) {
      Serial.printf("[infer] 模型不是全 int8（in=%d out=%d）→ TFLM 跑不了混合模型\n",
                    (int)m_in->type, (int)m_out->type);
      return false;
    }
    if (m_in->dims->size != 4 || m_in->dims->data[1] != MODEL_INPUT ||
        m_in->dims->data[2] != MODEL_INPUT || m_in->dims->data[3] != 3) {
      Serial.printf("[infer] 输入形状 [1,%d,%d,%d] 和编译期 MODEL_INPUT=%d 不一致"
                    "（build_opt.h 的 -DZONE2_INPUT 要和模型对得上）\n",
                    (int)m_in->dims->data[1], (int)m_in->dims->data[2],
                    (int)m_in->dims->data[3], MODEL_INPUT);
      return false;
    }
    if (m_out->dims->size != 3) { Serial.println("[infer] 输出形状异常"); return false; }
    m_rows    = m_out->dims->data[1];        // 6 = cx,cy,w,h + 两类分数
    m_anchors = m_out->dims->data[2];        // 2100
    m_inScale  = m_in->params.scale;
    m_inZp     = m_in->params.zero_point;
    m_outScale = m_out->params.scale;
    m_outZp    = m_out->params.zero_point;

    // 预处理查表：raw 0..255 → 量化后的 int8
    for (int v = 0; v < 256; ++v) {
      int q = (int)lroundf((v / 255.0f) / m_inScale) + m_inZp;
      if (q < -128) q = -128; else if (q > 127) q = 127;
      m_lut[v] = (int8_t)q;
    }
    m_padQ = m_lut[114];                     // letterbox 灰边（ultralytics 用 114）

    Serial.printf("[infer] yolo ready model=%u B parse=%lums alloc=%lums arena=%u/%u B(%s) "
                  "in=int8[1,%d,%d,3] in_q=(%.6f,%d) out=int8[1,%d,%d] out_q=(%.6f,%d) ops=%d\n",
                  (unsigned)m_modelLen, (unsigned long)m_parseMs,
                  (unsigned long)m_allocMs, (unsigned)m_arenaUsed, (unsigned)m_arenaSize,
                  arenaLoc(),
                  MODEL_INPUT, MODEL_INPUT, m_inScale, m_inZp,
                  (int)m_rows, (int)m_anchors, m_outScale, m_outZp, m_ops);
    return true;
  }

  int run(const uint8_t *rgb, int w, int h, Det *out, int maxOut) override {
    if (!m_interp) return 0;
    m_srcW = w; m_srcH = h;
    uint32_t t0 = millis();

    // ---- 预处理：等比 letterbox 到 320×320，直接写进解释器的输入张量 ----
    // 320×240 → 320×320 时 scale 正好 = 1.0，所以下面是"整行拷贝 + 上下补灰边"，
    // 一个像素都不用插值；只有换 FRAME_SIZE 时才会走通用缩放分支。
    float s = fminf((float)MODEL_INPUT / (float)w, (float)MODEL_INPUT / (float)h);
    int nw = (int)lroundf(w * s), nh = (int)lroundf(h * s);
    int ox = (MODEL_INPUT - nw) / 2, oy = (MODEL_INPUT - nh) / 2;
    m_lbS = s; m_lbOx = ox; m_lbOy = oy;

    int8_t *dst = m_in->data.int8;
    memset(dst, m_padQ, (size_t)MODEL_INPUT * MODEL_INPUT * 3);
    int8_t *lut = m_lut;
    if (nw == w && nh == h) {
      for (int y = 0; y < h; ++y) {
        const uint8_t *srow = rgb + (size_t)y * w * 3;
        int8_t *drow = dst + ((size_t)(y + oy) * MODEL_INPUT + ox) * 3;
        const int n = w * 3;
        for (int i = 0; i < n; ++i) drow[i] = lut[srow[i]];
      }
    } else {   // 通用最近邻（换 VGA 之类才用得上）
      for (int y = 0; y < nh; ++y) {
        int sy = (int)(y / s); if (sy >= h) sy = h - 1;
        const uint8_t *srow = rgb + (size_t)sy * w * 3;
        int8_t *drow = dst + ((size_t)(y + oy) * MODEL_INPUT + ox) * 3;
        for (int x = 0; x < nw; ++x) {
          int sx = (int)(x / s); if (sx >= w) sx = w - 1;
          drow[x * 3 + 0] = lut[srow[sx * 3 + 0]];
          drow[x * 3 + 1] = lut[srow[sx * 3 + 1]];
          drow[x * 3 + 2] = lut[srow[sx * 3 + 2]];
        }
      }
    }
    uint32_t tPre = millis() - t0;

    // ---- 推理 ----
    uint32_t ti = millis();
    TfLiteStatus st = m_interp->Invoke();
    uint32_t tInf = millis() - ti;
    if (st != kTfLiteOk) { Serial.println("[infer] Invoke 失败"); m_lastMs = tInf; return 0; }

    // ---- 后处理：阈值 + 贪心 NMS ----
    int n = decode(out, maxOut);
    m_lastMs = millis() - t0;
    if (m_firstRun) {
      m_firstRun = false;
      Serial.printf("[infer] 首次推理 pre=%lums invoke=%lums post=%lums total=%lums dets=%d\n",
                    (unsigned long)tPre, (unsigned long)tInf,
                    (unsigned long)(m_lastMs - tPre - tInf), (unsigned long)m_lastMs, n);
    }
    return n;
  }

  // 诊断用：填一个固定测试图跑一次 Invoke，按算子聚合耗时（命令 b）
  void bench() {
    if (!m_interp) { Serial.println("[bench] 没有解释器"); return; }
    int8_t *d = m_in->data.int8;
    for (int i = 0; i < MODEL_INPUT * MODEL_INPUT * 3; ++i)
      d[i] = (int8_t)((i * 37) & 0x7f);          // 非平凡的灰阶图，只为测时间
    g_prof.reset();
    uint32_t t0 = millis();
    TfLiteStatus st = m_interp->Invoke();
    uint32_t ms = millis() - t0;
    Serial.printf("[bench] invoke=%lums events=%d status=%d\n",
                  (unsigned long)ms, g_prof.n, (int)st);

    struct Agg { const char *t; uint32_t us; int n; };
    Agg agg[24];
    int na = 0;
    for (int i = 0; i < g_prof.n; ++i) {
      int k = -1;
      for (int j = 0; j < na; ++j) if (agg[j].t == g_prof.tag[i]) { k = j; break; }
      if (k < 0) {
        if (na >= 24) continue;
        k = na++; agg[k].t = g_prof.tag[i]; agg[k].us = 0; agg[k].n = 0;
      }
      agg[k].us += g_prof.du[i]; agg[k].n++;
    }
    for (int i = 0; i < na; ++i)
      for (int j = i + 1; j < na; ++j)
        if (agg[j].us > agg[i].us) { Agg tmp = agg[i]; agg[i] = agg[j]; agg[j] = tmp; }
    for (int i = 0; i < na && i < 12; ++i)
      Serial.printf("[op] %-24s n=%3d total=%7lums avg=%6lums\n", agg[i].t, agg[i].n,
                    (unsigned long)(agg[i].us / 1000),
                    (unsigned long)(agg[i].us / 1000 / (agg[i].n ? agg[i].n : 1)));
  }

 private:
  // ---- SD 卡加载模型：/zone2/model.tflite → PSRAM ----
  //     为什么要拷进 PSRAM 而不是"边读边用"：TFLM 把 flatbuffer 当只读内存直接索引，
  //     需要一个连续、稳定的地址；SD 卡的 File 接口不能随机访问。
  //     2.9 MB 在 8 MB PSRAM 里放得下（arena 还要 0.5 MB）。拷完就把文件关掉。
  bool loadModelFromSd(const uint8_t **outData, uint32_t *outLen) {
    uint32_t t0 = millis();
    // 1 线模式（实测可用）：CLK=39 / CMD=38 / D0=40
    // 注意：这一步必须在 setup 里"摄像头之前"先挂上（见 g_sdPreMounted），
    // 否则摄像头初始化会把这批脚配走，这里再 begin 会失败。
    if (!g_sdPreMounted) {
      Serial.println("[model] SD 没挂上（没插卡/接线松）→ 用内置模型");
      return false;
    }
    m_sdOk = true;
    File f = SD_MMC.open(SD_MODEL_PATH, FILE_READ);
    if (!f) {
      Serial.printf("[model] SD 上没有 %s → 用内置模型\n", SD_MODEL_PATH);
      return false;
    }
    const size_t n = (size_t)f.size();
    if (n < 1024 || n > (size_t)SD_MODEL_MAX_BYTES) {
      Serial.printf("[model] /zone2/model.tflite 大小 %u B 不合理 → 用内置模型\n", (unsigned)n);
      f.close();
      return false;
    }
    uint8_t *buf = (uint8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM);
    if (!buf) {
      Serial.printf("[model] PSRAM 申请 %u B 失败 → 用内置模型\n", (unsigned)n);
      f.close();
      return false;
    }
    size_t got = f.read(buf, n);
    f.close();
    if (got != n) {
      Serial.printf("[model] 只读到 %u/%u B → 用内置模型\n", (unsigned)got, (unsigned)n);
      heap_caps_free(buf);
      return false;
    }
    // flatbuffer 魔数在偏移 4..8
    if (memcmp(buf + 4, "TFL3", 4) != 0) {
      Serial.println("[model] SD 文件不是 tflite（偏移 4 不是 TFL3）→ 用内置模型");
      heap_caps_free(buf);
      return false;
    }
    m_sdModelBuf = buf;
    m_modelName = SD_MODEL_PATH;
    *outData = buf;
    *outLen = (uint32_t)n;
    Serial.printf("[model] 从 SD 读到 %u B（%.0f ms）\n", (unsigned)n,
                  (double)(millis() - t0));
    return true;
  }

  //   row 0..3 = cx,cy,w,h（归一化到 320×320 网络输入，不是像素！）
  //   row 4,5  = 两类分数，模型里已经过 sigmoid/softmax，是概率
  // 贪心 NMS：每次取当前最高分 anchor，把同类里 IoU 超阈的分数**就地**改写成 zp
  //          抹掉，于是下一次扫描自然取到第二高 —— 不需要排序、不需要候选数组。
  int decode(Det *out, int maxOut) {
    int8_t *o = m_out->data.int8;
    const int S = (int)m_anchors;
    // 在 int8 域里直接比阈值：量化值是单调的，省掉 2100 次反量化
    // 解码放宽到 CONF_MIN_ENTER（进区判定门）；是否用它转向由 decide() 的 CONF_MIN 把关
    int thrQ = (int)ceilf(CONF_MIN_ENTER / m_outScale) + m_outZp;
    if (thrQ < -128) thrQ = -128; else if (thrQ > 127) thrQ = 127;
    const int8_t *sc0 = o + 4 * S, *sc1 = o + 5 * S;
    const int8_t zp = (int8_t)m_outZp;

    int cnt = 0;
    while (cnt < maxOut) {
      // ---- 找当前最高分（两类一起找）----
      int bi = -1, bq = thrQ - 1, bcls = 0;
      for (int i = 0; i < S; ++i) {
        int q0 = sc0[i], q1 = sc1[i];
        if (q0 > bq) { bq = q0; bi = i; bcls = 0; }
        if (q1 > bq) { bq = q1; bi = i; bcls = 1; }
      }
      if (bi < 0) break;

      // ---- 反量化成 320×320 网络坐标（letterbox 空间）----
      float nx = ((o[0 * S + bi] - m_outZp) * m_outScale) * MODEL_INPUT;
      float ny = ((o[1 * S + bi] - m_outZp) * m_outScale) * MODEL_INPUT;
      float nw = ((o[2 * S + bi] - m_outZp) * m_outScale) * MODEL_INPUT;
      float nh = ((o[3 * S + bi] - m_outZp) * m_outScale) * MODEL_INPUT;
      float nx0 = nx - nw * 0.5f, ny0 = ny - nh * 0.5f;
      float nx1 = nx + nw * 0.5f, ny1 = ny + nh * 0.5f;

      // ---- 同类抑制（在 letterbox 坐标里算 IoU，跟坐标映射无关）----
      int8_t *sc = o + (4 + bcls) * S;
      for (int j = 0; j < S; ++j) {
        if (j == bi || sc[j] < thrQ) continue;
        float jx = ((o[0 * S + j] - m_outZp) * m_outScale) * MODEL_INPUT;
        float jy = ((o[1 * S + j] - m_outZp) * m_outScale) * MODEL_INPUT;
        float jw = ((o[2 * S + j] - m_outZp) * m_outScale) * MODEL_INPUT;
        float jh = ((o[3 * S + j] - m_outZp) * m_outScale) * MODEL_INPUT;
        if (iou(nx0, ny0, nx1, ny1, jx - jw * 0.5f, jy - jh * 0.5f,
                jx + jw * 0.5f, jy + jh * 0.5f) > NMS_IOU)
          sc[j] = zp;
      }
      sc[bi] = zp;              // 抹掉自己，避免同一 anchor 被反复选中

      // ---- 逆 letterbox 映射回采集分辨率，并夹到图像范围内 ----
      float x0 = (nx0 - m_lbOx) / m_lbS, y0 = (ny0 - m_lbOy) / m_lbS;
      float x1 = (nx1 - m_lbOx) / m_lbS, y1 = (ny1 - m_lbOy) / m_lbS;
      if (x1 <= 0 || y1 <= 0 || x0 >= m_srcW || y0 >= m_srcH) continue;  // 落在灰边里
      if (x0 < 0) x0 = 0;
      if (y0 < 0) y0 = 0;
      if (x1 > m_srcW - 1) x1 = m_srcW - 1;
      if (y1 > m_srcH - 1) y1 = m_srcH - 1;
      if (x1 - x0 < 1.0f || y1 - y0 < 1.0f) continue;                    // 压没了

      out[cnt].cls  = bcls;
      out[cnt].conf = (bq - m_outZp) * m_outScale;
      out[cnt].x0 = x0; out[cnt].y0 = y0;
      out[cnt].x1 = x1; out[cnt].y1 = y1;
      ++cnt;
    }
    return cnt;
  }

  static float iou(float ax0, float ay0, float ax1, float ay1,
                   float bx0, float by0, float bx1, float by1) {
    float ix0 = fmaxf(ax0, bx0), iy0 = fmaxf(ay0, by0);
    float ix1 = fminf(ax1, bx1), iy1 = fminf(ay1, by1);
    float iw = ix1 - ix0, ih = iy1 - iy0;
    if (iw <= 0 || ih <= 0) return 0.0f;
    float inter = iw * ih;
    float ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter;
    return ua > 0 ? inter / ua : 0.0f;
  }

  tflite::MicroMutableOpResolver<18> resolver;
  const tflite::Model *m_model = nullptr;
  tflite::MicroInterpreter *m_interp = nullptr;
  TfLiteTensor *m_in = nullptr, *m_out = nullptr;
  uint8_t *m_arena = nullptr;
  bool     m_arenaInternal = false;      // true = arena 在内部 SRAM（快），false = PSRAM
  uint32_t m_arenaSize = 0, m_arenaUsed = 0, m_allocMs = 0, m_parseMs = 0, m_lastMs = 0;
  int      m_ops = 0, m_rows = 0, m_anchors = 0;
  float    m_inScale = 0, m_outScale = 0;
  int      m_inZp = 0, m_outZp = 0;
  int8_t   m_lut[256];
  int8_t   m_padQ = 0;
  float    m_lbS = 1.0f;
  int      m_lbOx = 0, m_lbOy = 0;
  int      m_srcW = 320, m_srcH = 240;
  bool     m_firstRun = true;
  // ---- SD 模型加载相关 ----
  String   m_source = "内置flash";        // "SD" / "内置flash"
  String   m_modelName = "zone2_model_data.cpp";
  uint32_t m_modelLen = 0;
  bool     m_sdOk = false;                // SD 是否挂载成功
  uint8_t *m_sdModelBuf = nullptr;        // PSRAM 里的 SD 模型（不释放）
};

// =====================================================================
// 3. 全局状态
// =====================================================================
Infer *g_infer = nullptr;
TflmInfer g_tflm;               // 板端 YOLO 实例（setup 里 begin()）
bool   g_camOk = false;
File   g_logFh, g_cmdFh;
bool   g_evidenceOpen = false;
int    g_runIndex = 0;
int    g_frameSeq = 0;
int    g_savedFrames = 0;
bool   g_running = false;
bool   g_finished = false;
bool   g_verboseDet = false;

// 决策状态
int    g_lastCmd = 0;           // 0=F 1=L 2=R 3=S（只用于日志/证据，真正发的是两段计划）
int    g_lastArg = 0;
// 进入判定：g_enterT0 是"进入判定第一次成立"的时间戳（毫秒）。
// 用时间戳而不是帧数，因为帧率会变（换输入尺寸/落盘开销都会变）。
uint32_t g_enterT0 = 0;
bool   g_stopping = false;      // 一旦成立过就再也不恢复行驶（开环漂移不可逆）
uint32_t g_lastSeenMs = 0;      // 上一次看见蓝区的时间（判断"丢了多久"）
uint32_t g_lastDecMs = 0;       // 上一次真推理的时间（算决策周期）
// 最近一次决策（跳帧期间沿用，供 [run] 打印与落盘）
Decision g_dec = {};

// ---- 台阶式状态机（v2）----
enum NavState {
  NAV_BOOT = 0,   // 倒计时阶段，持续停车
  NAV_SNAP,       // 停车取帧 + 推理 + 出本步计划
  NAV_ACT,        // 执行本步计划（转向段/直行段），期间不重新决策
  NAV_CONFIRM,    // 进区成立，停车复核 STOP_CONFIRM_MS
  NAV_BENCH,      // 台架标定：只执行 go 命令给的一段，不做任何决策
  NAV_DONE,       // 成功结束
  NAV_FAIL        // 失败结束
};
volatile uint8_t g_navState = NAV_BOOT;
int      g_photoCount = 0;    // 已推理/拍照次数
int      g_blindCount = 0;    // 已盲转次数
bool     g_approachDone = false;  // 起步直行段是否已经走过（每轮只走一次）
int      g_blindFirstDir = BLIND_FIRST_LEFT ? 1 : 2;  // 盲转首方向：1=左 2=右（赛前串口 side 可改）
float    g_lastBlueYest = -1.0e6f;   // 最后一次"看见蓝框且 yEst 有效"的位置；框消失后沿用进区计时靠它兜底
uint32_t g_planMs = 0;        // 本步计划总时长（ms）
bool     g_latch = false;     // 转向滞环状态（外置，原 decide 内 static）

// 最近一次真推理的结果（跳帧期间沿用）
Det    g_lastDets[MAX_DET];
int    g_lastN = 0;
uint32_t g_lastInferMs = 0;
uint32_t g_inferCount = 0;

uint8_t *g_rgb = nullptr;       // 采集分辨率的 RGB 缓冲（PSRAM）
size_t   g_rgbBytes = 0;
uint8_t *g_upBuf = nullptr;     // 串口喂图接收缓冲（PSRAM）

// =====================================================================
// 4. 摄像头
// =====================================================================
bool cameraBegin() {
  camera_config_t c;
  // ★ 根因修复（2026 复现确认）：camera_config_t 结尾的 jpeg_buffer_size 和
  //   sccb_i2c_port 两个字段必须显式初始化，否则是栈上的随机值。
  //   实测 cameraBegin() 里没清零时 jpeg_buffer_size = 43（垃圾值），驱动就按
  //   43 字节去申请 JPEG 帧缓冲，而 QVGA 一帧约 4000 字节 → 每帧都写不下 →
  //   "cam_hal: FB-OVF" 以帧率刷屏、esp_camera_fb_get() 永远返回 NULL，
  //   但 esp_camera_init() 仍返回 OK、PID 和 framesize 也都正常，极难定位。
  //   fps_test 里 c 是 setup() 的局部变量、栈上恰好是 0，所以一直没暴露。
  memset(&c, 0, sizeof(c));
  c.sccb_i2c_port    = -1;    // 用 pin_sccb_sda/scl 新建 I2C
  c.jpeg_buffer_size = 0;     // 0 = 用驱动默认尺寸，绝不靠栈上恰好是 0
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_pwdn     = CAM_PIN_PWDN;
  c.pin_reset    = CAM_PIN_RESET;
  c.pin_xclk     = CAM_PIN_XCLK;
  c.pin_sccb_sda = CAM_PIN_SIOD;
  c.pin_sccb_scl = CAM_PIN_SIOC;
  c.pin_d7 = CAM_PIN_D7; c.pin_d6 = CAM_PIN_D6; c.pin_d5 = CAM_PIN_D5;
  c.pin_d4 = CAM_PIN_D4; c.pin_d3 = CAM_PIN_D3; c.pin_d2 = CAM_PIN_D2;
  c.pin_d1 = CAM_PIN_D1; c.pin_d0 = CAM_PIN_D0;
  c.pin_vsync = CAM_PIN_VSYNC; c.pin_href = CAM_PIN_HREF; c.pin_pclk = CAM_PIN_PCLK;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size   = FRAME_SIZE;
  c.jpeg_quality = JPEG_QUALITY;
  c.fb_count     = 2;
  c.fb_location  = CAMERA_FB_IN_PSRAM;
  // GRAB_LATEST 在"消费得慢"时会连续 FB-OVF；WHEN_EMPTY 让驱动等我们取走
  c.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("[cam] 初始化失败 0x%x\n", (unsigned)err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  // 【2026-11-27 复核修正】OV3660 在本板上**不镜像**，不要再开 hmirror。
  //   依据：烧 Arduino 标准 CameraWebServer 示例（其中没有 set_hmirror/set_vflip，
  //   即 hmirror=0/vflip=0，输出为传感器原始画面）后，经 AP 热点看流，
  //   画面左右与实物摆位一致，无镜像。
  //   因此 2026-11-24 那条"画面左右镜像"的结论参照系有误（当时用规则图对照，
  //   恰好把"车的左右"和"画面的左右"对错了），开 hmirror(1) 反而把正像翻反，
  //   会让 e 的符号与 L/R 转向整体反向。这里改为 0。
  //   左右：不镜像（hmirror=0），2026-11-27 用 AP 流 + 棕/蓝纸片实物对照确认。
  //   上下：**需要 vflip=1**。实测取回的板端原帧显示纸片在画面上方、桌面在下方，
  //         与"摄像头下压俯视：远处在上、近处在下"相反，即画面是上下颠倒的。
  //         这也解释了此前 yEst 连续为负（estYFromTop 拿框顶边当远边，
  //         上下反了之后拿到的其实是近边）。
  s->set_hmirror(s, 0);
  s->set_vflip(s, 1);
  Serial.printf("[cam] 传感器 PID=0x%02x  framesize=%d\n", s->id.PID, (int)s->status.framesize);
  return true;
}

// =====================================================================
// 5. UART → STM32（独立任务，10 Hz）
//    为什么单独开任务：单帧推理要 ~1 秒，主循环在那 1 秒里完全停住；如果指令
//    还在主循环里发，STM32 会因为"300ms 没收到合法帧"而停车 —— 每次推理都停车，
//    车根本走不起来。把发送放到 core 0 的独立任务里，主循环卡多久都不影响 10 Hz。
// =====================================================================
const char *cmdName(int c) {
  switch (c) {
    case 0: return "F";
    case 1: return "L";
    case 2: return "R";
    default: return "S";
  }
}

volatile int      g_txCmd = 3;          // 3=S：上电先停车
volatile int      g_txArg = 0;
// 终态收尾：只走一遍。0=正常发送；1=已补一条 S 确保停住；2=已发结束帧 E，之后不再发送
// 为什么要停发：STM32 侧要做 E8 日志，10 Hz 的 S,0 会一直冲刷它的环形缓冲，把运动记录覆盖掉。
volatile int      g_txStage = 0;
// 新一轮开始标记：发一条 $CMD,<seq>,N,0，让 STM32 把记录序号 i 归零、清掉上轮缓冲。
// 不靠"重启 STM32"——那会连带把上轮没 ack 的记录一起丢掉，而且掉了电我们也不知道。
volatile bool     g_txNeedStartMark = false;
// E 帧发出时刻：从这里开始算「1 秒等回执 + 5 秒重发预算」
volatile uint32_t g_txDoneMs = 0;
volatile uint32_t g_runStartMs = 0;
volatile uint32_t g_cmdSent = 0;

// ---- 两段计划（"小步修正"的执行机构）----
// 主循环每次决策只写这两个段 + 起始时刻，10 Hz 任务按时序自己走：
//   段0（转向/直行，turnMs 或 runMs）→ 段1（直行）→ 剩下的时间一律 S
// 这样即使主循环卡在 2.1 秒的推理里，"转一小下就回直行"仍然精确执行。
struct Seg { int8_t cmd; int8_t arg; uint32_t ms; };
volatile Seg      g_seg[2];
volatile uint32_t g_segT0 = 0;
float             g_cycleMs = CYCLE_MS_INIT;   // 决策周期（实测平滑值）

void segSet(int i, int cmd, int arg, uint32_t ms) {
  g_seg[i].cmd = (int8_t)cmd;
  g_seg[i].arg = (int8_t)arg;
  g_seg[i].ms  = ms;
}

// ---- 发送公共件 ----
// 帧格式：$CMD,<seq>,<cmd>,<arg>*<xor>\n，xor = '$' 与 '*' 之间的所有字节异或。
// 以前 N / S / E / 普通指令四处各抄一遍异或循环，改校验规则要改四遍，收成一处。
static uint8_t xorSum(const char *body) {
  uint8_t x = 0;
  for (const char *p = body + 1; *p; ++p) x ^= (uint8_t)*p;
  return x;
}

static void sendFrame(const char *body) {
  Serial1.printf("%s*%02X\n", body, xorSum(body));
}

// 发送记录：任务写、主循环读后落盘（LittleFS 只由主循环碰，避免并发写坏文件）
struct CmdRec { uint16_t seq; uint8_t cmd; uint8_t arg; uint32_t tMs; };
#define CMD_RING 32
volatile CmdRec g_cmdRing[CMD_RING];
volatile uint8_t g_cmdHead = 0, g_cmdTail = 0;

void cmdTask(void *arg) {
  (void)arg;
  uint16_t seq = 0;
  for (;;) {
    // 终态收尾（DONE / FAIL）：先补一条 S,0 确保车停住，再发一条 E,0 让 STM32 锁存日志，
    // 之后彻底停发 —— 否则 10 Hz 的 S,0 会一直冲刷对方的环形缓冲。
    if (g_txStage >= 2) {
      vTaskDelay(pdMS_TO_TICKS(200));
      continue;
    }
    // 新一轮开始标记：语义"清空上轮记录、i 从 0 起"，必须早于本轮任何 F/L/R/S。
    // 放在终态判断之前，是因为按 r 提前重开时 navState 已复位、终态不会成立；
    // 真处于终态时 N 也不会被置位，所以这里不会抢走 E 的位置。
    if (g_txNeedStartMark) {
      g_txNeedStartMark = false;
      char body[32];
      snprintf(body, sizeof(body), "$CMD,%u,N,0", (unsigned)(seq++ & 0xFFFF));
      sendFrame(body);
      Serial.printf("[TX] %s（新一轮开始）\n", body);
      vTaskDelay(pdMS_TO_TICKS(CMD_PERIOD_MS));
      continue;
    }
    if (g_navState == NAV_DONE || g_navState == NAV_FAIL) {
      char body[48];
      if (g_txStage == 0) {
        snprintf(body, sizeof(body), "$CMD,%u,S,0", (unsigned)(seq++ & 0xFFFF));
        g_txStage = 1;
      } else {
        snprintf(body, sizeof(body), "$CMD,%u,E,0", (unsigned)(seq++ & 0xFFFF));
        g_txStage = 2;
        g_txDoneMs = millis();   // 从这里开始算回执/重发窗口
      }
      sendFrame(body);
      Serial.printf("[TX] %s（终态收尾 stage=%d）\n", body, g_txStage);
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }
    // 按两段计划取当前该发的指令
    const uint32_t t = millis() - g_segT0;
    const uint32_t m0 = g_seg[0].ms;
    const uint32_t m1 = g_seg[1].ms;
    int c, a;
    if (t < m0)                     { c = g_seg[0].cmd; a = g_seg[0].arg; }
    else if (t < m0 + m1)           { c = g_seg[1].cmd; a = g_seg[1].arg; }
    else                            { c = 3;             a = 0; }   // 周期剩余 → 停
    if (c == 3) a = 0;

    // 内部 arg → 上线 arg（占空比百分比）：电控侧 CCR = 上线 arg，不做二次折算。
    // 这一步是整条链路唯一的口径转换点，日志里记的也是上线值，方便和 STM32 对账。
    int aWire = (int)(a * ARG_WIRE_SCALE + 0.5f);
    if (aWire < 0) aWire = 0;
    if (aWire > ARG_WIRE_MAX) aWire = ARG_WIRE_MAX;

    char body[48];
    snprintf(body, sizeof(body), "$CMD,%u,%s,%d", (unsigned)(seq++ & 0xFFFF), cmdName(c), aWire);
    sendFrame(body);                                         // 算校验 + 真发

    uint8_t nh = (uint8_t)((g_cmdHead + 1) & (CMD_RING - 1));
    if (nh != g_cmdTail) {
      int32_t dt = (int32_t)(millis() - g_runStartMs);
      g_cmdRing[g_cmdHead].seq = (uint16_t)(seq - 1);
      g_cmdRing[g_cmdHead].cmd = (uint8_t)c;
      g_cmdRing[g_cmdHead].arg = (uint8_t)aWire;
      g_cmdRing[g_cmdHead].tMs = (uint32_t)(dt < 0 ? 0 : dt);
      g_cmdHead = nh;
    }
    g_cmdSent++;
    vTaskDelay(pdMS_TO_TICKS(CMD_PERIOD_MS));
  }
}

// 主循环把这批"已发出"的指令写进 cmd_*.jsonl
void drainCmdEvidence() {
  static uint8_t flushCnt = 0;
  static int  lastCmd = -1, lastArg = -1;   // 串口只在指令变化时打，避免 10 Hz 刷屏
  static uint32_t lastHbMs = 0;
  while (g_cmdTail != g_cmdHead) {
    uint8_t t = g_cmdTail;
    uint16_t seq = g_cmdRing[t].seq;
    uint8_t c = g_cmdRing[t].cmd, a = g_cmdRing[t].arg;
    uint32_t tMs = g_cmdRing[t].tMs;
    g_cmdTail = (uint8_t)((t + 1) & (CMD_RING - 1));
    // 串口：指令变化打一行；没变化就每秒一行心跳，证明 10 Hz 还在发。
    // 落盘仍是全量（每条都进 cmd_*.jsonl），串口只是给人看，别把 [run]/[det] 淹掉。
    if (c != lastCmd || (int)a != lastArg) {
      Serial.printf("[TX] t=%lu %s,%d\n", (unsigned long)tMs, cmdName(c), (int)a);
      lastCmd = c; lastArg = (int)a;
      lastHbMs = millis();
    } else if (millis() - lastHbMs >= 1000) {
      lastHbMs = millis();
      Serial.printf("[TX] hb t=%lu %s,%d sent=%lu\n", (unsigned long)tMs,
                    cmdName(c), (int)a, (unsigned long)g_cmdSent);
    }
    if (g_evidenceOpen && g_cmdFh) {
      g_cmdFh.printf("{\"t\":%lu,\"line\":\"$CMD,%u,%s,%d\"}\n",
                     (unsigned long)tMs, (unsigned)seq, cmdName(c), (int)a);
      // 不 flush 的话断电/复位后 cmd_*.jsonl 就是 0 字节；但每条都 flush 会拖帧率，
      // 所以每 5 条（0.5 秒）落一次盘。
      if (++flushCnt >= 5) { flushCnt = 0; g_cmdFh.flush(); }
    }
  }
}

// =====================================================================
// 6. 证据落盘
// =====================================================================
// 从 LittleFS 现有日志里找最大轮次编号：重启/重跑后接着编号，避免 run_001 每轮被覆盖
int findMaxRunIndex() {
  int mx = 0;
  File dir = LittleFS.open("/logs");
  if (!dir) return 0;
  while (true) {
    File f = dir.openNextFile();
    if (!f) break;
    const char *nm = f.name();
    const char *p  = strstr(nm, "run_");
    if (p) { int idx = atoi(p + 4); if (idx > mx) mx = idx; }
    f.close();
  }
  dir.close();
  return mx;
}

void evidenceOpen() {
  if (g_evidenceOpen) return;
  g_runIndex = findMaxRunIndex() + 1;
  char p[64];
  snprintf(p, sizeof(p), "/logs/run_%03d.jsonl", g_runIndex);
  g_logFh = LittleFS.open(p, FILE_WRITE);
  snprintf(p, sizeof(p), "/logs/cmd_%03d.jsonl", g_runIndex);
  g_cmdFh = LittleFS.open(p, FILE_WRITE);
  g_evidenceOpen = (bool)g_logFh;

  char meta[64];
  snprintf(meta, sizeof(meta), "/logs/meta_%03d.json", g_runIndex);
  File mf = LittleFS.open(meta, FILE_WRITE);
  if (mf) {
    mf.printf("{\"run\":%d,\"infer\":\"%s\",\"model\":\"%s\",\"model_sha8\":\"%s\",\"input\":%d,"
              "\"arena_at\":\"%s\",\"psram\":%u,\"fw_build\":\"%s %s\",\"start_ms\":%lu,"
              "\"infer_every\":%d,\"arena\":%u}\n",
              g_runIndex, g_infer ? g_infer->name() : "none",
              MODEL_FILE, MODEL_SHA8,
              MODEL_INPUT, g_infer ? g_infer->arenaLoc() : "-",
              (unsigned)ESP.getPsramSize(), __DATE__, __TIME__,
              (unsigned long)millis(), INFER_EVERY_FRAMES,
              (unsigned)(g_infer ? g_infer->arenaUsed() : 0));
    mf.close();
  }
  Serial.printf("[ev] 开始记录 run %d（/logs/run_%03d.jsonl）\n", g_runIndex, g_runIndex);

  // STM32 侧接收记录（E8 证据链的另一半）：同一编号，单独一个文件
  recOpen(g_runIndex);
}

// ---- §8.5 的前置声明：.ino 只为函数生成原型，变量必须自己提前声明 ----
static RecParser g_rec;
static File      g_recFh;
static bool      g_recAcked = false;
static bool      recFlush();

void evidenceClose() {
  if (g_logFh) g_logFh.close();
  if (g_cmdFh) g_cmdFh.close();
  g_evidenceOpen = false;
  // 注意：STM32 回传文件（g_recFh）**不在这里关**。
  // E 帧发出后还有 1 秒等回执 + 最多 3 次整轮重发的过程，提前关文件会把重发数据全丢，
  // 导致 flushed 永远为假、ACK 永远 bad。改由 recFinish() 在确认或超时后收尾。
}

void evidenceFrame(const camera_fb_t *fb) {
  if (g_savedFrames >= MAX_SAVED_FRAMES) return;
  char p[64];
  // 按推理次数命名（不是帧号）：台阶式下 ACT 帧不推理，帧号取模命不中推理帧
  snprintf(p, sizeof(p), "/frames/f%05d.jpg", g_inferCount);
  File f = LittleFS.open(p, FILE_WRITE);
  if (!f) { Serial.println("[ev] 写原帧失败（打不开）"); return; }
  size_t n = f.write(fb->buf, fb->len);
  f.close();
  if (n != fb->len) {                       // 写半截 = 空间不足，必须报出来
    LittleFS.remove(p);
    Serial.printf("[ev] 帧写入不全 %u/%u B（空间不足）\n",
                  (unsigned)n, (unsigned)fb->len);
    return;
  }
  Serial.printf("[ev] 存帧 %s %u B（剩 %u B）\n", p, (unsigned)n,
                (unsigned)(LittleFS.totalBytes() - LittleFS.usedBytes()));
  g_savedFrames++;
}

// =====================================================================
// 7. 决策
// =====================================================================
// 与旧版的差别（全部有数据支撑，见 docs\阈值标定记录.md）：
//   1. 进入判定不再用"像素数/单一面积阈值"，改成
//        y_est(物理位置，主判据) + 面积比例(仅做下限，挡碎片) + 横向对准，
//      全部是**比例量**，与分辨率无关；连续满足 ≥2 s 用时间戳累加。
//      底边比例 bottomY 只记日志，不参与判定（画面底沿对应相机前约 245mm，贴底 ≠ 压上垫子）。
//   2. 转向死区改成滞环（DEAD_ON / DEAD_OFF），单次转角由 turnMs 时间截断。
//   3. 直行强度由"每帧位移预算 ÷ 实测帧周期"算出，arg 托底后用占空比补。
Decision decide(const Det *dets, int n, int w, int h, float cycleMs) {
  Decision d;
  memset(&d, 0, sizeof(d));
  d.cmd = 0; d.arg = FWD_ARG_MIN; d.turnCmd = 3; d.turnArg = 0;
  d.turnMs = 0; d.runMs = 0; d.yEst = -1.0e6f;
  d.pickIdx = -1;

  const Det *blue = nullptr;
  int blueIdx = -1;
  float best = -1.0f;
  float bestY = -1.0e6f;
  bool bestValid = false;
  // 选框：位置有效的优先；都有效时取 yest 最大的 —— 即画面里最靠下的那块。
  // 车要压的是脚下这块；上方/远处那块是别的东西（其他赛区、场外），
  // 实测压上后它会和真蓝垫同时出现（conf 0.911 / yest 257 vs 真框 0.944 / yest 922）。
  // 为什么不能只看 conf：两个框分数只差 0.03，光照/饱和度一变就会反过来。
  // 为什么"有效"不够：伪框 top≈0.33 反推 yest=257 也是有效值，必须再比远近。
  for (int i = 0; i < n; ++i) {
    if (dets[i].cls != 0) continue;
    const float y = estYFromTop(dets[i].y0 / (float)h, w, h);
    const bool valid = (y > -1000.0f) && (y < 2500.0f);
    if (valid) {
      if (!bestValid || y > bestY) {
        bestValid = true; bestY = y; best = dets[i].conf; blue = &dets[i]; blueIdx = i;
      }
    } else if (!bestValid && dets[i].conf > best) {
      best = dets[i].conf; blue = &dets[i]; blueIdx = i;
    }
  }
  d.conf = best;
  d.pickIdx = blueIdx;
  if (!blue || blue->conf < CONF_MIN_ENTER) {
    // 没看见蓝区：本步不主动爬行，由主循环走盲转分支（次数受 BLIND_MAX 限制）
    d.cmd = 3; d.arg = 0;
    d.runMs = 0;
    d.turnCmd = 3; d.turnArg = 0; d.turnMs = 0;
    d.hasBlue = false;
    return d;
  }

  d.hasBlue = true;
  const float cx = (blue->x0 + blue->x1) * 0.5f;
  d.e         = (cx - w * 0.5f) / (w * 0.5f);
  d.areaRatio = ((blue->x1 - blue->x0) * (blue->y1 - blue->y0)) / (float)(w * h);
  d.bottomY   = blue->y1 / (float)h;
  d.topY      = blue->y0 / (float)h;
  d.yEst      = estYFromTop(d.topY, w, h);

  // ---- 速度：按"每帧位移预算"给 (arg, 占空比) ----
  const bool near = (d.yEst >= NEAR_Y_MM);
  int   fwdArg = FWD_ARG_MIN;
  float duty   = 1.0f;
  speedForBudget(near ? STEP_MM_NEAR : STEP_MM_FAR, cycleMs, &fwdArg, &duty);

  // ---- 转向：滞环决定转不转，转角由时间截断 ----
  // 滞环状态外置到 g_latch（开环底盘最怕"转一下再转回来"）
  // 置信度低于 CONF_MIN 时只用于进入判定，不用它的 e 去转向（e 不可信）。
  const float ae = fabsf(d.e);
  // 位置无效（框贴画面顶、yest 饱和）时 e 也没有物理意义 —— 不许按它发转向，
  // 否则会对着"上方其他区域"一路转圈
  const bool yestValid = (d.yEst > -1000.0f) && (d.yEst < 2500.0f);
  const bool steerOk = (blue->conf >= CONF_MIN) && yestValid;
  if (!steerOk) g_latch = false;
  if (steerOk && !g_latch && ae > DEAD_ON)  g_latch = true;
  if (g_latch && (!steerOk || ae < DEAD_OFF)) g_latch = false;

  uint32_t turnMs = 0;
  if (g_latch) {
    float deg = TURN_GAIN_DEG_PER_E * (ae - DEAD_OFF);
    const float dmax = near ? TURN_MAX_DEG_NEAR : TURN_MAX_DEG_FAR;
    if (deg < TURN_MIN_DEG) deg = TURN_MIN_DEG;
    if (deg > dmax)         deg = dmax;
    const float rate = YAW_DEG_S_AT_100 * (TURN_ARG / 100.0f);      // °/s（推算，待标定）
    turnMs = (uint32_t)(deg / rate * 1000.0f);
    if (turnMs < 150) turnMs = 150;
    if (turnMs > (uint32_t)(0.60f * cycleMs)) turnMs = (uint32_t)(0.60f * cycleMs);
    d.turnCmd = (d.e < 0) ? 1 : 2;         // e<0 蓝区在左 → L
    d.turnArg = TURN_ARG;
  }
  d.turnMs = turnMs;

  // ---- 直行段：周期里剩下的时间按占空比走，走完停车等下一次决策 ----
  const float span = (cycleMs > (float)turnMs) ? (cycleMs - (float)turnMs) : 0.0f;
  d.runMs = (uint32_t)(fminf(1.0f, duty) * span);
  d.cmd = 0; d.arg = fwdArg;
  return d;
}

// 把一次决策翻译成 10 Hz 指令任务要发的"两段计划"：
//   [转向 turnMs] → [直行 runMs] → 剩下的一律 S
// 为什么必须这样：主循环每次决策要 2.6 秒，光把 arg 调小限不住"一次转过头"；
// 只有把转向限制成一小段时间，单次转角的**上界**才与转速估算准不准无关。
// 停车计划：两段都发 S，10Hz 任务照发，不触发 300ms 失联
void planStop() {
  segSet(0, 3, 0, 0xFFFFFFFFu);
  segSet(1, 3, 0, 0);
  g_planMs = 0;
  g_segT0 = millis();
  g_txCmd = 3; g_txArg = 0;
}

// 盲转计划：未见蓝区时原地转向找目标；方向首次可配，第二次反向补盲
void planBlindTurn(Decision &d) {
  // 扫描策略：第 1 次先转 45°（便宜），第 2 次反向 90°（从 -45° 扫到 +45°）。
  // 不能"左 90 + 右 90"——那会转回原点，净覆盖只有一侧。
  int dir = g_blindFirstDir;
  float deg = BLIND_DEG_FIRST;
  if (g_blindCount >= 1) { dir = (dir == 1) ? 2 : 1; deg = BLIND_DEG_SECOND; }
  const float rate = YAW_DEG_S_AT_100 * (BLIND_ARG / 100.0f);  // °/s（推算，待标定）
  uint32_t ms = (uint32_t)(deg / rate * 1000.0f);
  if (ms < 150) ms = 150;
  d.turnCmd = dir; d.turnArg = BLIND_ARG; d.turnMs = ms;
  d.cmd = 3; d.arg = 0; d.runMs = 0;
  d.hasBlue = false;
}

void applyDecision(const Decision &d) {
  if (d.turnMs > 0) {
    segSet(0, d.turnCmd, d.turnArg, d.turnMs);   // 先转一小段（小步修正）
    segSet(1, 0, d.arg, d.runMs);                // 再按占空比走一段
  } else {
    segSet(0, 0, d.arg, d.runMs);                // 只走，不转
    segSet(1, 3, 0, 0);
  }
  g_planMs = d.turnMs + d.runMs;
  g_segT0 = millis();                            // ★ 新计划起点对齐当前时刻（修时间轴错位）
  g_txCmd = d.cmd; g_txArg = d.arg;
}

// =====================================================================
// 8. 串口命令（把证据拷回电脑 / 喂图验证）
// =====================================================================
void dumpFile(const String &path) {
  File f = LittleFS.open(path, "r");
  if (!f) { Serial.printf("[cmd] 打不开 %s\n", path.c_str()); return; }
  Serial.printf("=== BEGIN %s (%u bytes) ===\n", path.c_str(), (unsigned)f.size());
  uint8_t buf[96];
  while (f.available()) {
    size_t n = f.read(buf, sizeof(buf));
    if (!n) break;
    Serial.print("HEX ");
    for (size_t i = 0; i < n; ++i) Serial.printf("%02x", buf[i]);
    Serial.println();
  }
  Serial.printf("=== END %s ===\n", path.c_str());
  f.close();
}

// 在 JPEG 里找 SOF 段读宽高，防止喂进来的图不是 320×240 把 g_rgb 写爆
bool jpegDims(const uint8_t *b, int n, int *w, int *h) {
  if (n < 4 || b[0] != 0xFF || b[1] != 0xD8) return false;
  int i = 2;
  while (i + 9 < n) {
    if (b[i] != 0xFF) { ++i; continue; }
    uint8_t m = b[i + 1];
    if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) { i += 2; continue; }
    int len = (b[i + 2] << 8) | b[i + 3];
    if (len < 2) return false;
    if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
      *h = (b[i + 5] << 8) | b[i + 6];
      *w = (b[i + 7] << 8) | b[i + 8];
      return true;
    }
    i += 2 + len;
  }
  return false;
}

// u <nbytes>：紧跟着收 nbytes 个原始字节（JPEG），解一次、推理一次、打印框
void handleUpload(int n) {
  if (!g_upBuf || !g_rgb || !g_infer) { Serial.println("[u] 缓冲没准备好"); return; }
  if (n <= 0 || n > UPLOAD_MAX_BYTES) { Serial.printf("[u] 尺寸非法 %d\n", n); return; }
  Serial.printf("[u] READY %d\n", n);
  int got = 0;
  uint32_t t0 = millis();
  while (got < n && (millis() - t0) < 20000) {
    int avail = Serial.available();
    if (avail > 0) {
      int want = n - got;
      if (want > avail) want = avail;
      int r = Serial.read(g_upBuf + got, want);
      if (r > 0) { got += r; t0 = millis(); }
    } else {
      delay(2);
    }
  }
  if (got != n) { Serial.printf("[u] 只收到 %d/%d 字节，放弃\n", got, n); return; }

  int w = 0, h = 0;
  if (!jpegDims(g_upBuf, n, &w, &h)) { Serial.println("[u] 不是合法 JPEG"); return; }
  if (w != 320 || h != 240) { Serial.printf("[u] 尺寸 %dx%d，只接受 320x240\n", w, h); return; }

  uint32_t td = millis();
  if (!fmt2rgb888(g_upBuf, n, PIXFORMAT_JPEG, g_rgb)) {
    Serial.println("[u] JPEG 解码失败");
    return;
  }
  uint32_t decMs = millis() - td;

  Det dets[MAX_DET];
  int nd = g_infer->run(g_rgb, w, h, dets, MAX_DET);
  Serial.printf("[u] result n=%d dec=%lums infer=%lums\n", nd,
                (unsigned long)decMs, (unsigned long)g_infer->lastMs());
  for (int i = 0; i < nd; ++i) {
    Serial.printf("[u] det %d %.3f %.1f %.1f %.1f %.1f\n",
                  dets[i].cls, dets[i].conf,
                  dets[i].x0, dets[i].y0, dets[i].x1, dets[i].y1);
  }
  // 顺便把**决策结果**也打出来 —— 喂图验证就是靠这一行判断"不同距离/左右互换时
  // 决策是否符合阈值标定的预期"。注意它会顺带推进转向滞环的 latch 状态（测试路径，
  // 车在场地上跑时不要用 u 命令）。
  Decision du = decide(dets, nd, w, h, g_cycleMs);
  // enter 标志必须跟主流程（NAV_SNAP/CONFIRM 段的 cond）用同一条判据，
  // 否则喂图会看到"enter=0 但主流程其实判成立"的假分歧。
  // bottomY 只打日志，不参与判定：画面底沿对应相机前 245mm 的地面，贴底 ≠ 压上垫子。
  const bool yestOkU = (du.yEst > -1000.0f) && (du.yEst < 2500.0f);
  int enterProbe = (du.hasBlue && yestOkU && du.yEst >= ENTER_Y_MM &&
                    du.areaRatio >= ENTER_AREA_MIN &&
                    fabsf(du.e) <= ENTER_E_MAX);
  Serial.printf("[u] dec c=%s e=%+.2f area=%.3f top=%.3f btm=%.3f yest=%+.0f cf=%.2f "
                "trn=%d/%lums fwd=%d/%lums enter=%d near=%d\n",
                cmdName(du.turnMs ? du.turnCmd : du.cmd), du.e, du.areaRatio,
                du.topY, du.bottomY, du.yEst, (double)du.conf,
                du.turnCmd, (unsigned long)du.turnMs, du.arg,
                (unsigned long)du.runMs,
                enterProbe, (du.yEst >= NEAR_Y_MM) ? 1 : 0);
  Serial.println("[u] END");
}


// =====================================================================
// 8.1 把模型写进 SD（现场换模型用，见 docs\多视角重训报告.md）
//     协议和喂图一样："w <n>\n" → "[w] READY" → 发 n 个原始字节。
//     不整块缓存（2.9 MB 没必要再占一份 PSRAM），边收边写，4 KB 一块。
// =====================================================================
void handleSdUpload(int n) {
  if (n <= 0 || n > (int)SD_MODEL_MAX_BYTES) {
    Serial.printf("[w] 尺寸非法 %d（上限 %u）\n", n, (unsigned)SD_MODEL_MAX_BYTES);
    return;
  }
  if (!SD_MMC.begin("/sdcard", true)) {
    Serial.println("[w] SD 挂载失败，写不了");
    return;
  }
  SD_MMC.mkdir("/zone2");
  File f = SD_MMC.open(SD_MODEL_PATH, FILE_WRITE);
  if (!f) { Serial.println("[w] 打不开目标文件"); return; }

  Serial.printf("[w] READY %d\n", n);
  static uint8_t chunk[4096];
  int got = 0;
  uint32_t t0 = millis(), last = 0;
  while (got < n) {
    int avail = Serial.available();
    if (avail > 0) {
      int want = n - got;
      if (want > (int)sizeof(chunk)) want = (int)sizeof(chunk);
      if (want > avail) want = avail;
      int r = Serial.read(chunk, want);
      if (r > 0) {
        if (f.write(chunk, r) != (size_t)r) { Serial.println("[w] 写卡失败"); f.close(); return; }
        got += r;
        if (millis() - last > 2000) {
          last = millis();
          Serial.printf("[w] %d/%d\n", got, n);
        }
      }
    } else {
      delay(2);
    }
  }
  f.close();
  Serial.printf("[w] 写好 %d B -> %s（%.1f s）重启后生效\n", got, SD_MODEL_PATH,
                (double)(millis() - t0) / 1000.0);
}

// 联调用：列出 SD 卡某目录（只读），看板子上到底放着哪个模型
static void listSdDir(const char *path) {
  File dir = SD_MMC.open(path);
  if (!dir || !dir.isDirectory()) { Serial.printf("[sd] %s 打不开\n", path); return; }
  File f = dir.openNextFile();
  int n = 0;
  while (f && n < 40) {
    Serial.printf("[sd] %s%s %u\n", (f.isDirectory() ? "DIR " : "FILE"), f.name(),
                  (unsigned)f.size());
    f = dir.openNextFile();
    n++;
  }
  if (n == 0) Serial.printf("[sd] %s 空\n", path);
}

void handleSerialCommand() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.isEmpty()) return;
  if (line == "d" || line == "dump" || line == "l" || line == "ls") {
    File root = LittleFS.open("/logs");
    if (root) {
      File f = root.openNextFile();
      while (f) { Serial.printf("LOG %s %u\n", f.name(), (unsigned)f.size()); f = root.openNextFile(); }
    }
    File fr = LittleFS.open("/frames");
    if (fr) {
      File f = fr.openNextFile();
      while (f) { Serial.printf("JPG %s %u\n", f.name(), (unsigned)f.size()); f = fr.openNextFile(); }
    }
    Serial.println("ENDLIST");
  } else if (line.startsWith("p ")) {
    dumpFile(line.substring(2));
  } else if (line == "r" || line == "run") {
    evidenceClose();              // 先收尾旧文件（关 run/cmd 日志）
    recFinish();                  // 再收 STM32 证据文件（可能还在等回执），并把对账行追加进 run 日志
    evidenceOpen();               // 再按 findMaxRunIndex()+1 开新 run，避免多轮混写同一文件
    g_runStartMs = millis();
    g_running = true;
    g_finished = false;
    g_navState = NAV_SNAP;
    g_photoCount = 0;
    g_blindCount = 0;
    g_enterT0 = 0;
    g_stopping = false;
    g_latch = false;
    g_approachDone = false;   // 新一轮重新允许"起步直行段"
    g_lastSeenMs = 0;
    g_lastBlueYest = -1.0e6f;
    g_savedFrames = 0;      // 每轮重新计数，否则第二轮起 g_savedFrames 已满、不再存帧
    g_planMs = 0;
    g_lastN = 0;
    g_txStage = 0;          // 新一轮：恢复发送（上一轮结束时停在 2=已停发）
    g_txNeedStartMark = true;  // 先发 $CMD,<seq>,N,0，让 STM32 清缓冲、i 归零
    memset(&g_dec, 0, sizeof(g_dec));
    planStop();
    Serial.println("[ctl] 手动开始（状态机已复位）");
  } else if (line == "sd" || line == "sdl") {
    // 联调用：看板子上的 SD 卡里有什么（不参与比赛流程，不影响状态机）
    if (!g_sdPreMounted) g_sdPreMounted = sdMountBest("now");
    if (!g_sdPreMounted) {
      Serial.println("[sd] 挂载失败（没插卡 / 接线松 / 卡不是 FAT32）");
    } else {
      Serial.printf("[sd] ok type=%u size=%llu MB khz=%d\n", (unsigned)SD_MMC.cardType(),
                    (unsigned long long)(SD_MMC.cardSize() / (1024ULL * 1024ULL)), g_sdKhz);
      listSdDir("/");
      listSdDir("/zone2");
    }
    Serial.println("ENDLIST");
  } else if (line == "x" || line == "stop") {    g_finished = true; g_stopping = true;
    g_navState = NAV_FAIL;
    planStop();
    evidenceClose();
    Serial.println("[ctl] 手动停车（x），本轮按失败收尾");
  } else if (line == "v") {
    g_verboseDet = !g_verboseDet;
    Serial.printf("[ctl] verboseDet=%d\n", g_verboseDet ? 1 : 0);
  } else if (line.startsWith("side ")) {
    // 赛前输入本轮蓝区大概方位：side 0=左先转，side 1=右先转（不算作弊，是初始状态输入）
    int s = line.substring(5).toInt();
    g_blindFirstDir = (s == 1) ? 2 : 1;
    Serial.printf("[ctl] 盲转首方向=%s（side %d）\n",
                  g_blindFirstDir == 1 ? "左" : "右", s);
  } else if (line.startsWith("go ")) {
    // 台架标定（不推理、不做决策、不计 60 s，跑完自动停）：
    //   go F 35 2000   前进 35% 占空比 2 秒   → 量位移，算真实 mm/s
    //   go L 30 800    原地左转 30% 0.8 秒    → 量角度，算真实 °/s
    //   go F 10 400    死区扫描：10,12,14… 找轮子刚开始连续转的那个数
    //   go S           停
    char cc = 0; int duty = -1, ms = -1;
    if (sscanf(line.c_str() + 3, "%c %d %d", &cc, &duty, &ms) >= 1) {
      int cmd = 3;
      if (cc == 'F' || cc == 'f')      cmd = 0;
      else if (cc == 'L' || cc == 'l') cmd = 1;
      else if (cc == 'R' || cc == 'r') cmd = 2;
      if (cmd != 3) {
        if (duty < 0) duty = 30;
        if (ms   < 0) ms   = 1000;
        if (duty < 1) duty = 1;
        if (duty > ARG_WIRE_MAX) duty = ARG_WIRE_MAX;
        if (ms > 8000) ms = 8000;
        segSet(0, cmd, duty, (uint32_t)ms);
        segSet(1, 3, 0, 0);
        g_segT0 = millis();
        g_planMs = (uint32_t)ms;
        g_navState = NAV_BENCH;
        g_running = false;
        g_txStage = 0;
        Serial.printf("[ctl] 台架：%s,%d 跑 %d ms（到点自动停）\n", cmdName(cmd), duty, ms);
      } else {
        g_navState = NAV_BENCH;
        planStop();
        Serial.println("[ctl] 台架：停");
      }
    } else {
      Serial.println("[ctl] 用法 go F|L|R|S <duty 1-45> <ms>");
    }
  } else if (line == "b" || line == "bench") {
    Serial.printf("[bench] cpu=%uMHz\n", (unsigned)ESP.getCpuFreqMHz());
    if (g_rgb) {                              // PSRAM 拷贝带宽（读+写各一半）
      uint32_t t0 = micros();
      for (int i = 0; i < 20; ++i) memcpy(g_rgb, g_rgb + g_rgbBytes / 2, g_rgbBytes / 2);
      uint32_t us = micros() - t0;
      float mb = (float)g_rgbBytes / 2 * 20 / 1048576.0f;
      Serial.printf("[bench] psram memcpy %.2f MB in %lu us -> %.1f MB/s\n",
                    mb, (unsigned long)us, us ? (mb * 1e6f / us) : 0.0f);
    }
    g_tflm.bench();
  } else if (line == "c" || line == "clear") {
    int del = 0;
    const char *dirs[2] = {"/logs", "/frames"};
    for (int i = 0; i < 2; ++i) {
      File d = LittleFS.open(dirs[i]);
      if (!d) continue;
      for (File f = d.openNextFile(); f; f = d.openNextFile()) {
        String p = String(dirs[i]) + "/" + f.name();
        f.close();
        if (LittleFS.remove(p)) del++;
      }
    }
    Serial.printf("[ctl] 删掉 %d 个证据文件，现用 %u/%u 字节\n", del,
                  (unsigned)LittleFS.usedBytes(), (unsigned)LittleFS.totalBytes());
  } else if (line.startsWith("u ")) {
    handleUpload(line.substring(2).toInt());
  } else if (line.startsWith("w ")) {
    // 现场把一整套模型写进 SD："w <字节数>" 回车 → 板子回 "[w] READY" → 发原始字节
    // 写到 SD_MODEL_PATH。传的是 **待用模型**，所以写完重启就生效。
    handleSdUpload(line.substring(2).toInt());
  } else if (line == "reboot" || line == "reset") {
    Serial.println("[ctl] 重启（换模型后用它生效）");
    Serial.flush();
    delay(120);
    ESP.restart();
  } else if (line == "m" || line == "model") {
    Serial.printf("[model] 来源=%s 文件名=%s 大小=%u B  (SD挂载=%s)\n",
                  g_infer ? g_infer->modelSource() : "-",
                  g_infer ? g_infer->modelName() : "-",
                  g_infer ? (unsigned)g_infer->modelBytes() : 0u,
                  SD_MMC.cardType() != CARD_NONE ? "yes" : "no");
  } else if (line == "s" || line == "stat") {
    Serial.printf("[stat] run=%s frame=%d saved=%d infer=%s heap=%u psram_free=%u "
                  "inferCnt=%lu lastInfer=%lums cmdSent=%lu\n",
                  g_running ? "RUN" : (g_finished ? "DONE" : "WAIT"),
                  g_frameSeq, g_savedFrames, g_infer ? g_infer->name() : "none",
                  (unsigned)esp_get_free_heap_size(),
                  (unsigned)ESP.getFreePsram(),
                  (unsigned long)g_inferCount, (unsigned long)g_lastInferMs,
                  (unsigned long)g_cmdSent);
    if (g_infer) {
      Serial.printf("[stat] model=%u B src=%s file=%s\n",
                    (unsigned)g_infer->modelBytes(), g_infer->modelSource(),
                    g_infer->modelName());
      Serial.printf("[stat] model=%u B alloc=%lums arena=%u/%u B(%s) input=%d ops=%d inferEvery=%d\n",
                    (unsigned)g_infer->modelBytes(), (unsigned long)g_infer->allocMs(),
                    (unsigned)g_infer->arenaUsed(), (unsigned)g_infer->arenaSize(),
                    g_infer->arenaLoc(), MODEL_INPUT, g_infer->ops(), INFER_EVERY_FRAMES);
      Serial.printf("[stat] heap internal free=%u largest=%u  psram free=%u\n",
                    (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) / 1024),
                    (unsigned)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) / 1024),
                    (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    }
    // 决策/标定常数（俯角给机械确认后只需要改 CAM_PITCH_DEG 一个数）
    Serial.printf("[stat] cam h=%.0fmm pitch=%.0f° fov=%.0f° padFar=%.0f | "
                  "ENTER y=%.0f btmLog>=%.2f(ref) area>=%.2f |e|<=%.2f hold=%dms NEAR y=%.0f\n",
                  (double)CAM_HEIGHT_MM, (double)CAM_PITCH_DEG, (double)CAM_FOV_H_DEG,
                  (double)PAD_FAR_Y_MM, (double)ENTER_Y_MM, (double)ENTER_BOTTOM_MIN,
                  (double)ENTER_AREA_MIN, (double)ENTER_E_MAX, STOP_CONFIRM_MS,
                  (double)NEAR_Y_MM);
    Serial.printf("[stat] dead on/off=%.2f/%.2f turnArg=%d gain=%.0f°/e burst<=%.0f°/%.0f° | "
                  "step far/near=%.0f/%.0fmm speed=%.0fmm/s@100%% dz=%.0f%% cruise=%d cyc=%.0fms\n",
                  (double)DEAD_ON, (double)DEAD_OFF, TURN_ARG,
                  (double)TURN_GAIN_DEG_PER_E, (double)TURN_MAX_DEG_FAR,
                  (double)TURN_MAX_DEG_NEAR, (double)STEP_MM_FAR, (double)STEP_MM_NEAR,
                  (double)SPEED_MM_S_AT_100, (double)SPEED_DUTY_DEADZONE,
                  CRUISE_ARG, (double)g_cycleMs);
    Serial.printf("[stat] dec e=%+.2f area=%.2f top=%.2f btm=%.2f yest=%+.0f "
                  "enterT0=%lu stopping=%d lastSeen=%lu\n",
                  (double)g_dec.e, (double)g_dec.areaRatio, (double)g_dec.topY,
                  (double)g_dec.bottomY, (double)g_dec.yEst,
                  (unsigned long)g_enterT0, g_stopping ? 1 : 0,
                  (unsigned long)g_lastSeenMs);
  }
}

// =====================================================================
// 8.5 STM32 上行证据记录：$REC / $RECBATCH / $RECDONE → $RECACK
// =====================================================================
// 为什么需要：STM32 只有 RAM，断电即丢。所以它按 cmd 切换分批回传，本板收到
// 就落盘，丢也只丢最后一批。解析逻辑在 rec_parse.cpp（纯 C++，PC 上跑单测，
// 板上用的是同一份代码）。
//
// 铁律：写文件只在主循环的空闲段做（NAV_ACT 每 2 ms 一轮），推理函数里绝不碰
// 文件系统 —— 往推理路径里塞 IO 会把 60 秒预算吃光。

static bool      g_sdTried = false, g_sdOk = false;
static char      g_recBuf[512];
static uint16_t  g_recBufLen = 0;
static uint32_t  g_recBytes = 0;        // 累计成功写入字节
static uint32_t  g_recLines = 0;        // 本轮收到的记录条数
static uint32_t  g_recWriteErr = 0;     // 短写次数
// 开轮对齐在解析器里做（rpInit 置 strictZero）：本轮第一条必须 i==0。
// 这里只记统计量，不参与判定。
static uint32_t  g_recStale = 0;        // 被丢弃的上轮残留条数
static uint32_t  g_recDup = 0;          // 整轮重发带来的重复号（正常，不落盘）
static bool      g_recFinished = false; // rec 文件已收尾关闭

static bool sdReady() {
  if (g_sdTried) return g_sdOk;
  g_sdTried = true;
  if (SD_MMC.cardType() != CARD_NONE) { g_sdOk = true; return true; }
  g_sdOk = SD_MMC.begin("/sdcard", true) && (SD_MMC.cardType() != CARD_NONE);
  Serial.printf("[rec] SD %s\n", g_sdOk ? "可用 → 记录写 SD" : "不可用 → 退回 LittleFS");
  return g_sdOk;
}

static void recOpen(int run) {
  if (g_recFh) g_recFh.close();
  rpInit(&g_rec);
  g_recBufLen = 0; g_recBytes = 0; g_recLines = 0; g_recWriteErr = 0; g_recAcked = false;
  g_recStale = 0; g_recDup = 0; g_recFinished = false; g_txDoneMs = 0;

  char p[64];
  snprintf(p, sizeof(p), "/logs/stm32_%03d.jsonl", run);
  if (sdReady()) {
    SD_MMC.mkdir("/logs");
    g_recFh = SD_MMC.open(p, FILE_WRITE);
    if (g_recFh) { Serial.printf("[rec] STM32 记录 → SD %s\n", p); return; }
    Serial.println("[rec] SD 打开失败 → 退回 flash");
  }
  g_recFh = LittleFS.open(p, FILE_WRITE);
  Serial.printf("[rec] STM32 记录 → %s %s\n", g_recFh ? "flash" : "打不开", p);
}

// 把缓冲写进文件；返回 true = 无短写
static bool recFlush() {
  if (!g_recFh) { g_recBufLen = 0; return false; }
  if (g_recBufLen == 0) return g_recWriteErr == 0;
  const size_t n = g_recFh.write((const uint8_t *)g_recBuf, g_recBufLen);
  if (n != (size_t)g_recBufLen) g_recWriteErr++;
  else                          g_recBytes += (uint32_t)n;
  g_recBufLen = 0;
  return g_recWriteErr == 0;
}

static void recStash(const char *s, int n) {
  if (!g_recFh || n <= 0) return;
  if ((int)g_recBufLen + n > (int)sizeof(g_recBuf)) recFlush();
  if (n > (int)sizeof(g_recBuf)) return;
  memcpy(g_recBuf + g_recBufLen, s, (size_t)n);
  g_recBufLen = (uint16_t)(g_recBufLen + (uint16_t)n);
}

// 收到 $RECDONE：写盘 → 核对 → 回 $RECACK
static void recAck() {
  if (g_recFinished) return;   // 已收尾就不再回，免得把对方的 3 次重试预算耗空

  recFlush();
  if (g_recFh) g_recFh.flush();

  // flushed 的口径：没有短写，且 flush 后文件位置等于累计写入字节
  const bool flushed = (g_recWriteErr == 0) && (bool)g_recFh &&
                       ((size_t)g_recBytes == (size_t)g_recFh.position());
  const bool ok = flushed && rpComplete(&g_rec);

  char ack[64];
  const int n = rpBuildAck(&g_rec, flushed ? 1 : 0, ack, sizeof(ack));
  if (n > 0) {
    Serial1.write((const uint8_t *)ack, (size_t)n);
    Serial.printf("[rec] ← %s", ack);
  }
  g_recAcked = ok;   // 只有真 ok 才算确认；bad 要继续留着等对方重发

  uint32_t gaps[16];
  const int ng = rpGaps(&g_rec, gaps, 8);
  Serial.printf("[rec] 收 %lu/%lu 条  坏行=%lu 重复=%lu 残留=%lu 溢出=%lu 批=%lu 缺口=%d%s\n",
                (unsigned long)g_rec.got, (unsigned long)g_rec.total,
                (unsigned long)g_rec.bad, (unsigned long)g_rec.dup,
                (unsigned long)g_rec.stale, (unsigned long)g_rec.overflow,
                (unsigned long)g_rec.batchCount,
                ng, ok ? "" : "（未确认）");
  for (int k = 0; k < ng; ++k) {
    Serial.printf("[rec]   缺 i=%lu..%lu\n",
                  (unsigned long)gaps[k * 2], (unsigned long)gaps[k * 2 + 1]);
  }
}

// 真正收尾：落盘、关文件、把对账结果追加进 run 日志。
// 调用时机 = 收到 ok，或 E 之后等满 6 秒（1 秒回执 + 5 秒重发预算）。
static void recFinish() {
  if (g_recFinished) return;
  g_recFinished = true;

  if (g_recFh) { recFlush(); g_recFh.flush(); g_recFh.close(); }

  char p[64];
  snprintf(p, sizeof(p), "/logs/run_%03d.jsonl", g_runIndex);
  File lf = LittleFS.open(p, FILE_APPEND);
  if (!lf) { Serial.println("[rec] 对账行追加失败（run 日志打不开）"); return; }

  uint32_t gaps[16];
  const int ng = rpGaps(&g_rec, gaps, 8);
  lf.printf("{\"t\":%lu,\"stm32\":1,\"rec\":%lu,\"total\":%lu,\"bad\":%lu,"
            "\"dup\":%lu,\"stale\":%lu,\"overflow\":%lu,\"batches\":%lu,"
            "\"gapN\":%d,\"acked\":%d,\"fin\":1}\n",
            (unsigned long)(millis() - g_runStartMs),
            (unsigned long)g_rec.got, (unsigned long)g_rec.total,
            (unsigned long)g_rec.bad, (unsigned long)g_rec.dup,
            (unsigned long)g_rec.stale, (unsigned long)g_rec.overflow,
            (unsigned long)g_rec.batchCount, ng, g_recAcked ? 1 : 0);
  lf.close();

  Serial.printf("[rec] 收尾：%lu/%lu 条，坏行=%lu，重复=%lu，残留=%lu，缺口=%d，确认=%s\n",
                (unsigned long)g_rec.got, (unsigned long)g_rec.total,
                (unsigned long)g_rec.bad, (unsigned long)g_rec.dup,
                (unsigned long)g_rec.stale, ng, g_recAcked ? "是" : "否");
}

// 主循环每圈调用：把串口里到的字节喂给解析器，顺手落盘
static void recPump() {
  int guard = 0;
  while (Serial1.available() > 0 && guard++ < 1024) {
    RecLine ln;
    const RpEvent e = rpFeed(&g_rec, (uint8_t)Serial1.read(), &ln);
    if (e == RP_REC) {
      g_recLines++;
      char row[80];
      const int n = snprintf(row, sizeof(row),
                             "{\"i\":%lu,\"seq\":%u,\"cmd\":\"%c\",\"arg\":%d,\"ms\":%lu,\"ok\":%u}\n",
                             (unsigned long)ln.i, (unsigned)ln.seq, ln.cmd,
                             ln.arg, (unsigned long)ln.ms, (unsigned)ln.ok);
      recStash(row, n);
    } else if (e == RP_DUP) {
      g_recDup++;   // 整轮重发的重复号：不重复落盘，只计数
    } else if (e == RP_STALE) {
      g_recStale++; // 开轮前收到的上轮残留：不写位图、不计 got（由解析器保证）
    } else if (e == RP_DONE) {
      recAck();
    }
  }
  if (g_recBufLen >= 384) recFlush();   // 每圈最多写一次，别在 ACT 里耗太久
}

// =====================================================================
// 9. setup / loop
// =====================================================================
void setup() {
  delay(1200);                 // 等 CDC 主机连上，别丢启动日志
  Serial.begin(115200);
  delay(200);

  Serial.println("\n=== zone2_nav 启动（规则 V1.3 · 板端 YOLO 版）===");
  // 刚开机、什么都还没申请时的内部堆 —— 判断"arena 能不能进内部 SRAM"的天花板
  Serial.printf("[mem] 开机内部堆 free=%u KB largest=%u KB\n",
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) / 1024),
                (unsigned)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) / 1024));
  Serial.printf("[sys] chip=%s rev=%d  flash=%uMB  psram=%uMB  heap=%u psram_free=%u\n",
                ESP.getChipModel(), (int)ESP.getChipRevision(),
                (unsigned)(ESP.getFlashChipSize() / (1024 * 1024)),
                (unsigned)(ESP.getPsramSize() / (1024 * 1024)),
                (unsigned)esp_get_free_heap_size(), (unsigned)ESP.getFreePsram());

  if (!LittleFS.begin(true)) Serial.println("[fs] LittleFS 挂载失败（证据无法落盘）");
  else {
    File mf = LittleFS.open("/logs", "r");
    if (!mf || !mf.isDirectory()) LittleFS.mkdir("/logs");
    LittleFS.mkdir("/frames");
    Serial.printf("[fs] LittleFS ok  已用 %u/%u 字节\n",
                  (unsigned)LittleFS.usedBytes(), (unsigned)LittleFS.totalBytes());
  }

  // 这块板子摄像头的 PWDN/RESET 都没接，失败时只能 deinit 后重试
  // ★ 先把 SD 挂上，再动摄像头（顺序反了 SD 永远挂不上）
  g_sdPreMounted = sdMountBest("boot");
  Serial.printf("[sd] 预挂载 %s  卡=%llu MB\n", g_sdPreMounted ? "成功" : "失败",
                (unsigned long long)(g_sdPreMounted ? SD_MMC.cardSize() / (1024ULL * 1024ULL) : 0));
  for (int attempt = 1; attempt <= 3 && !g_camOk; ++attempt) {
    g_camOk = cameraBegin();
    if (!g_camOk) {
      Serial.printf("[cam] 第 %d 次初始化失败，deinit 后重试\n", attempt);
      esp_camera_deinit();
      delay(500);
    }
  }
  if (!g_camOk) Serial.println("[cam] 三次都失败：请拔插 USB 给摄像头断电后重来");

  // 上电自检：init 成功后立刻取一帧。摄像头没帧时这里会立刻报 NULL，
  // 不用等 8 秒倒计时之后才发现（FB-OVF 那种情况以前就是在这里才能看出来）。
  if (g_camOk) {
    camera_fb_t *warm = esp_camera_fb_get();
    Serial.printf("[cam] 首帧自检 -> %s len=%u\n", warm ? "OK" : "NULL",
                  warm ? (unsigned)warm->len : 0u);
    if (warm) esp_camera_fb_return(warm);
  }

  // 上行证据最多一次来一整批（约 1 KB），推理要阻塞 1~2 秒，RX 缓冲必须留够
  Serial1.setRxBufferSize(8192);
  Serial1.begin(STM32_BAUD, SERIAL_8N1, STM32_RX_PIN, STM32_TX_PIN);
  Serial.printf("[uart] → STM32  TX=%d RX=%d  %d 8N1\n",
                STM32_TX_PIN, STM32_RX_PIN, STM32_BAUD);

  // 缓冲尺寸必须和 FRAME_SIZE 一致：QVGA = 320*240*3 = 230400
  g_rgbBytes = (size_t)320 * 240 * 3;
  g_rgb = (uint8_t *)heap_caps_malloc(g_rgbBytes, MALLOC_CAP_SPIRAM);
  if (!g_rgb) {
    Serial.println("[mem] PSRAM 申请失败，改从内部 RAM 申请");
    g_rgb = (uint8_t *)malloc(g_rgbBytes);
  }
  if (!g_rgb) Serial.println("[mem] 致命：RGB 缓冲申请失败");

  g_upBuf = (uint8_t *)heap_caps_malloc(UPLOAD_MAX_BYTES, MALLOC_CAP_SPIRAM);
  if (!g_upBuf) Serial.println("[mem] 串口喂图缓冲申请失败（u 命令不可用）");

  // 推理：比赛路径**不允许静默降级**（P0-4）
  //   ALLOW_COLOR_FALLBACK=1 只用于联调；比赛固件必须 0：加载失败直接 FAIL + 大字报
  static ColorInfer colorInfer;
  g_infer = &g_tflm;
  if (!g_tflm.begin()) {
#if ALLOW_COLOR_FALLBACK
    g_infer = &colorInfer;
    Serial.println("[infer] ⚠ YOLO 不可用 → 退回颜色兜底（联调模式，禁止比赛）");
#else
    g_infer = nullptr;
    Serial.println("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
    Serial.println("!! 模型加载失败 → 直接判 FAIL，本轮不得参赛");
    Serial.println("!! 排查：zone2_model_data.cpp / build_opt.h / PSRAM arena");
    Serial.println("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
    g_navState = NAV_FAIL;
    g_finished = true;
    g_stopping = true;
    planStop();
#endif
  }
  Serial.printf("[mem] rgb buf %u 字节  推理栈=%s\n", (unsigned)g_rgbBytes,
                g_infer ? g_infer->name() : "none");

  // 10 Hz 指令任务放到 core 0，主循环（core 1）卡在推理里也不影响发指令
  xTaskCreatePinnedToCore(cmdTask, "cmd10hz", 4096, nullptr, 2, nullptr, 0);

  if (AUTO_START_ON_BOOT) {
    Serial.printf("[ctl] 倒计时 %d ms 后开始（串口敲 r 可提前）\n", START_DELAY_MS);
    g_runStartMs = millis() + START_DELAY_MS;
  } else {
    g_runStartMs = 0xFFFFFFFFu;      // 永不到期：等 r
    Serial.println("[ctl] AUTO_START_ON_BOOT=0 → 不自动起跑，等 r（网页「开始」或串口 r）");
  }
  Serial.println("[ctl] 推理节奏：SNAP/CONFIRM 每帧推理，ACT 段不推理");
}

void loop() {
  handleSerialCommand();
  drainCmdEvidence();
  recPump();                      // STM32 回传的证据：收字节 + 分批落盘
  if (!g_camOk || !g_rgb) { delay(500); return; }

  uint32_t now = millis();

  // ============ BOOT：倒计时阶段，只取帧丢弃，持续停车 ============
  if (g_navState == NAV_BOOT) {
    static uint32_t idleOk = 0, idleNull = 0, lastIdleLog = 0;
    camera_fb_t *idle = esp_camera_fb_get();
    if (idle) { idleOk++; esp_camera_fb_return(idle); } else { idleNull++; }
    if (now - lastIdleLog >= 1000) {
      lastIdleLog = now;
      Serial.printf("[idle] 取到 %u 帧 / 失败 %u 次\n", (unsigned)idleOk, (unsigned)idleNull);
    }
    if (now >= g_runStartMs) {
      g_running = true;
      evidenceOpen();
      g_navState = NAV_SNAP;
      g_txNeedStartMark = true;   // 自动开局同样先发 N，口径与手动 r 一致
      Serial.println("[ctl] 开始计时");
    }
    delay(10);
    return;
  }

  // ============ NAV_BENCH：台架标定，只跑 go 给的那一段，不决策 ============
  // 放在超时判断之前：台架模式没有"一轮"的概念，不能被 60 秒兜底或丢区兜底打断。
  if (g_navState == NAV_BENCH) {
    if (g_planMs && (now - g_segT0) >= g_planMs) {
      planStop();
      Serial.println("[ctl] 台架段结束，已停（go S 或 r 继续）");
    }
    delay(5);
    return;
  }

  uint32_t elapsed = now - g_runStartMs;

  // ============ 终态：持续停车，不再取决策 ============
  if (g_navState == NAV_DONE || g_navState == NAV_FAIL) {
    planStop();
    // STM32 证据收尾：确认到 ok 就关；否则等 E 发出后 6 秒（1 秒回执 + 5 秒重发预算）
    if (!g_recFinished && (g_recAcked ||
        (g_txStage == 2 && g_txDoneMs && (millis() - g_txDoneMs) > 6000))) {
      recFinish();
    }
    delay(20);
    return;
  }

  // 60 秒超时兜底
  if (elapsed > RUN_TIMEOUT_MS) {
    Serial.println("[ctl] 60 秒到，停车判失败");
    g_finished = true; g_stopping = true;
    g_navState = NAV_FAIL;
    planStop();
    evidenceClose();
    return;
  }

  // ---- 取帧（各状态都取，保证驱动里不积压旧帧）----
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    static uint32_t nulls = 0;
    static uint32_t lastNullLog = 0;
    nulls++;
    if (now - lastNullLog > 2000) {
      lastNullLog = now;
      Serial.printf("[diag] fb_get 失败累计 %u 次，已处理帧 %d，heap=%u\n",
                    (unsigned)nulls, g_frameSeq, (unsigned)esp_get_free_heap_size());
    }
    delay(30);
    return;
  }
  g_frameSeq++;

#if DEBUG_STREAM_FRAMES
  // 联调推流：任何状态取到的帧都往外推，限 10 fps（ACT 段每 2ms 取一次，必须限速）。
  // 这样网页画面是连续动的；推理用的那一帧也在里面，可按 t= 与日志对齐。
  {
    static uint32_t lastStreamMs = 0;
    uint32_t nowMs = millis();
    if (nowMs - lastStreamMs >= 100) {
      lastStreamMs = nowMs;
      Serial.printf("##F %u\n", (unsigned)fb->len);
      Serial.write(fb->buf, fb->len);
      Serial.write('\n');
      Serial.printf("##E %u\n", (unsigned)g_frameSeq);
    }
  }
#endif

  // ============ NAV_ACT：执行本步计划，不重新推理/决策 ============
  if (g_navState == NAV_ACT) {
    if (g_planMs > 0 && (now - g_segT0) >= g_planMs) {
      g_navState = NAV_SNAP;          // 一步走完，停车再拍下一张
    } else if (now - g_segT0 >= ACT_TIMEOUT_MS) {
      // 动作段看门狗：planMs 是开环推算，底盘卡死/超预估时强制退出，不熬到 60s 总超时
      Serial.printf("[ctl] 动作段超时 %lums → 失败\n", (unsigned long)(now - g_segT0));
      g_finished = true; g_stopping = true;
      g_navState = NAV_FAIL;
      planStop();
      esp_camera_fb_return(fb);
      evidenceClose();
      return;
    }
    esp_camera_fb_return(fb);
    delay(2);
    return;
  }

  // ============ NAV_SNAP / NAV_CONFIRM：取帧 → 解码 → 推理 ============
  uint32_t decodeMs = 0;
  uint32_t tDec0 = millis();
  bool ok = fmt2rgb888(fb->buf, fb->len, fb->format, g_rgb);
  decodeMs = millis() - tDec0;
  if (!ok) { esp_camera_fb_return(fb); delay(20); return; }

  g_lastN = g_infer ? g_infer->run(g_rgb, fb->width, fb->height,
                                   g_lastDets, MAX_DET) : 0;
  g_lastInferMs = g_infer ? g_infer->lastMs() : 0;
  g_inferCount++;
  g_photoCount++;

  if (g_verboseDet) {
    Serial.printf("[det] f=%d n=%d infer=%lums\n", g_frameSeq, g_lastN,
                  (unsigned long)g_lastInferMs);
    for (int i = 0; i < g_lastN; ++i)
      Serial.printf("[det] %d %.3f %.1f %.1f %.1f %.1f\n",
                    g_lastDets[i].cls, g_lastDets[i].conf,
                    g_lastDets[i].x0, g_lastDets[i].y0,
                    g_lastDets[i].x1, g_lastDets[i].y1);
  }
  const Det *dets = g_lastDets;
  int n = g_lastN;

  // 决策周期 EMA：只用**上一步 ACT 的执行预算**做观测，不含推理/取帧时间。
  // 原来用 dt = 两次推理间隔，它 ≈ ACT + 推理 ≈ cycleMs + 2.4 s，
  // 而 decide() 又拿 cycleMs 去算 runMs → 正反馈（实测 8 帧内 2634→5626 单边上涨），
  // 最终 ACT 段会撞 ACT_TIMEOUT_MS。改用 g_planMs 就没有这个耦合。
  if (g_planMs > 200 && g_planMs < 6000) {
    g_cycleMs = g_cycleMs * 0.7f + (float)g_planMs * 0.3f;
  }
  g_lastDecMs = now;

  g_dec = decide(dets, n, fb->width, fb->height, g_cycleMs);
  Decision &d = g_dec;
  if (g_dec.hasBlue) {
    g_lastSeenMs = now;
    // 记下"最后一次看见蓝框、且 yEst 有效"的位置。框消失后沿用进区计时要用它：
    // 只有消失前车确实处在合理进区区间，才允许算"仍然成立"。
    if (g_dec.yEst > -1000.0f && g_dec.yEst < 2500.0f) g_lastBlueYest = g_dec.yEst;
  }

  // 进入判定：物理位置为主 + 面积下限 + 横向对准（比例量，分辨率无关）
  // 分支要点：框"还在但位置无效"（远边滑出画面顶，车已压上垫子）必须走沿用分支，
  // 否则真进区会被自己的判定打断。
  bool cond;
  const bool yestValidNow = g_dec.hasBlue &&
                            (g_dec.yEst > -1000.0f) && (g_dec.yEst < 2500.0f);
  if (yestValidNow) {
    cond = (g_dec.yEst >= ENTER_Y_MM) &&
           (g_dec.areaRatio >= ENTER_AREA_MIN) &&
           (fabsf(g_dec.e) <= ENTER_E_MAX);
  } else {
    // 没有蓝框，或框在但 yest 无效（车已深入，远边出画）
    cond = (g_enterT0 != 0) &&
           (g_lastBlueYest >= ENTER_Y_MM) &&
           (g_lastBlueYest <= PAD_FAR_Y_MM);
  }

  // ---- 照片次数上限 ----
  if (g_photoCount > PHOTO_MAX) {
    Serial.printf("[ctl] 照片次数用完（%d 张）→ 失败\n", g_photoCount - 1);
    g_finished = true; g_stopping = true;
    g_navState = NAV_FAIL;
    planStop();
    esp_camera_fb_return(fb);
    evidenceClose();
    return;
  }

  if (cond) {
    if (!g_enterT0) {
      g_enterT0 = now ? now : 1;      // 时间戳累加，不用帧数
      g_stopping = true;              // 先停下再确认，避免确认期间冲进盲区
      Serial.printf("[ctl] 进入判定成立 yest=%.0f area=%.2f btm=%.2f top=%.2f → 停车确认 2 s\n",
                    g_dec.yEst, g_dec.areaRatio, g_dec.bottomY, g_dec.topY);
    }
    if (now - g_enterT0 >= STOP_CONFIRM_MS) {
      g_navState = NAV_DONE;
      g_finished = true;
      planStop();
      // 完成这一刻也要落一条日志：DONE 分支提前 return，不写的话证据链最后一条
      // 永远是 CONFIRM 的，评审看日志会以为没停稳（stop 标记一直是 0）。
      if (g_evidenceOpen && g_logFh) {
        g_logFh.printf("{\"t\":%lu,\"f\":%d,\"done\":1,\"cmd\":\"S\",\"arg\":0,"
                       "\"enter\":1,\"stop\":1}\n",
                       (unsigned long)elapsed, g_frameSeq);
        g_logFh.flush();
      }
      g_lastCmd = 3; g_lastArg = 0;
      Serial.println("[ctl] 已进入蓝区并停稳 2 秒 → 本轮完成");
      esp_camera_fb_return(fb);
      evidenceClose();
      return;
    }
    g_navState = NAV_CONFIRM;
    planStop();
    g_lastCmd = 3; g_lastArg = 0;      // 确认阶段实际只发 S，日志别记上一步的 F/转向
  } else {
    if (g_enterT0 && (now - g_enterT0) < STOP_CONFIRM_MS) {
      Serial.println("[ctl] 进入判定中断 → 2 秒重新计时（车保持停车）");
      g_enterT0 = 0;
      if (g_navState == NAV_CONFIRM) g_navState = NAV_SNAP;
    }
    // ---- 未见蓝区：盲转分支（次数受 BLIND_MAX 限制）----
    if (!g_dec.hasBlue) {
      // 丢区超时兜底：从发令/上次看见起算，太久仍找不到 → 失败，别盲开出界
      const uint32_t seenRef = g_lastSeenMs ? g_lastSeenMs : g_runStartMs;
      if (now - seenRef > LOST_STOP_MS) {
        Serial.printf("[ctl] 连续 %lums 看不见蓝区 → 停车失败\n",
                      (unsigned long)(now - seenRef));
        g_finished = true; g_stopping = true;
        g_navState = NAV_FAIL;
        planStop();
        esp_camera_fb_return(fb);
        evidenceClose();
        return;
      }
      // ---- 起步直行段（2026-12-11）：第一次看不见蓝区，先往前走一段 ----
      // 只走一次、开环、有上界。目的：把 675 mm 的距离压到 225 mm，
      // 让蓝垫在画面里足够大再交给视觉，而不是站在原地盲转（旧逻辑车一步都不动）。
      // 时长按同一套速度模型算：v = K*（占空比-死区）。
      if (!g_approachDone) {
        g_approachDone = true;
        const float K = SPEED_MM_S_AT_100 / (100.0f - SPEED_DUTY_DEADZONE);
        const float v = K * ((float)APPROACH_ARG - SPEED_DUTY_DEADZONE);
        uint32_t ms = (v > 1.0f) ? (uint32_t)(APPROACH_MM / v * 1000.0f) : 0u;
        if (ms > LAUNCH_SAFE_MS) ms = LAUNCH_SAFE_MS;
        if (ms >= 200) {
          g_dec.turnCmd = 3; g_dec.turnArg = 0; g_dec.turnMs = 0;
          g_dec.cmd = 0; g_dec.arg = APPROACH_ARG; g_dec.runMs = ms;
          applyDecision(g_dec);
          g_lastCmd = 0; g_lastArg = APPROACH_ARG;
          g_navState = NAV_ACT;
          Serial.printf("[ctl] 未见蓝区 → 起步直行 %.0f mm（%d%% 占空比，%lums）\n",
                        (double)APPROACH_MM, APPROACH_ARG, (unsigned long)ms);
        } else {
          Serial.println("[ctl] 起步段算出来时长过短（速度常量可疑）→ 跳过，直接盲转");
        }
      } else if (g_blindCount < BLIND_MAX) {
        g_lastCmd = g_dec.turnCmd; g_lastArg = g_dec.turnArg;
        Serial.printf("[ctl] 未见蓝区 → 盲转第 %d/%d 次\n", g_blindCount, BLIND_MAX);
        g_navState = NAV_ACT;
      } else {
        Serial.println("[ctl] 盲转次数用完 → 失败");
        g_finished = true; g_stopping = true;
        g_navState = NAV_FAIL;
        planStop();
        esp_camera_fb_return(fb);
        evidenceClose();
        return;
      }
    } else {
      // 见蓝区：下发转向/直行计划
      applyDecision(g_dec);
      g_lastCmd = (g_dec.turnMs > 0) ? g_dec.turnCmd : g_dec.cmd;
      g_lastArg = (g_dec.turnMs > 0) ? g_dec.turnArg : g_dec.arg;
      g_navState = NAV_ACT;
    }
  }
  bool stoppedOk = (g_navState == NAV_DONE);

  // ---- 留证（box 记选中的最高置信蓝框）----
  int pi = (d.pickIdx >= 0 && d.pickIdx < n) ? d.pickIdx : -1;
  const Det *pk = (pi >= 0) ? &dets[pi] : nullptr;
  char json[320];
  snprintf(json, sizeof(json),
           "{\"t\":%lu,\"f\":%d,\"n\":%d,\"cls\":%d,\"conf\":%.2f,"
           "\"box\":[%.0f,%.0f,%.0f,%.0f],\"e\":%.2f,\"area\":%.3f,"
           "\"top\":%.3f,\"btm\":%.3f,\"yest\":%.0f,\"lby\":%.0f,"
           "\"cmd\":\"%s\",\"arg\":%d,\"enter\":%d,\"stop\":%d,\"inf\":%d,\"ims\":%lu}",
           (unsigned long)elapsed, g_frameSeq, n,
           pk ? pk->cls : -1, pk ? (double)pk->conf : 0.0,
           pk ? pk->x0 : 0.0f, pk ? pk->y0 : 0.0f,
           pk ? pk->x1 : 0.0f, pk ? pk->y1 : 0.0f,
           d.e, d.areaRatio, d.topY, d.bottomY, d.yEst, (double)g_lastBlueYest,
           cmdName(g_lastCmd), g_lastArg,
           (g_enterT0 ? 1 : 0), stoppedOk ? 1 : 0, 1,
           (unsigned long)g_lastInferMs);
  if (g_evidenceOpen && g_logFh) { g_logFh.println(json); g_logFh.flush(); }

  evidenceFrame(fb);   // 每次 SNAP/CONFIRM 推理都存一张原帧留证

  {
    char ybuf[12];
    if (d.hasBlue) snprintf(ybuf, sizeof(ybuf), "%+.0f", d.yEst);
    else           snprintf(ybuf, sizeof(ybuf), "----");
    Serial.printf("[run] t=%5lu f=%3d n=%d st=%d c=%s a=%d e=%+.2f area=%.2f top=%.2f btm=%.2f "
                  "yest=%s lbY=%+.0f cf=%.2f trn=%d/%lums run=%lums cyc=%.0fms stop=%d "
                  "dec=%lums infer=%lums cmd=%lu box=%d,%d,%d,%d heap=%u psram=%u\n",
                  (unsigned long)elapsed, g_frameSeq, n, (int)g_navState, cmdName(g_lastCmd),
                  g_lastArg,
                  d.e, d.areaRatio, d.topY, d.bottomY, ybuf, (double)g_lastBlueYest, (double)d.conf,
                  d.turnMs > 0 ? d.turnCmd : 3, (unsigned long)d.turnMs,
                  (unsigned long)d.runMs, (double)g_cycleMs, stoppedOk ? 1 : 0,
                  (unsigned long)decodeMs,
                  (unsigned long)g_lastInferMs,
                  (unsigned long)g_cmdSent,
                  pk ? (int)pk->x0 : -1, pk ? (int)pk->y0 : -1,
                  pk ? (int)pk->x1 : -1, pk ? (int)pk->y1 : -1,
                  (unsigned)esp_get_free_heap_size(), (unsigned)ESP.getFreePsram());
  }

  esp_camera_fb_return(fb);
  delay(2);
}
