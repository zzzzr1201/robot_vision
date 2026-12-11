# 电控接入：视觉串口指令接收（uart_cmd）

> 一句话：ESP32 每 100 ms 发一帧 `$CMD,<seq>,<F|L|R|S>,<arg>*<xor>\n`，STM32 现在只初始化了 USART2、没有接收。按下面做，收到就能跑，300 ms 掉线自动停车。

---

## 1. 新增两个文件

放到工程对应目录（内容见文末附录，整段复制）：

| 文件 | 放到 |
|---|---|
| `uart_cmd.h` | `Core/Inc/uart_cmd.h` |
| `uart_cmd.c` | `Core/Src/uart_cmd.c` |

---

## 2. 改 `main.c`（三处，都在 USER CODE 区，CubeMX 重生成不会丢）

**2.1 加 include**（`USER CODE BEGIN Includes` 里）

```c
#include "uart_cmd.h"
```

**2.2 启动接收**（`USER CODE BEGIN 2` 里，`PS2_Init(HAL_GetTick());` 之后）

```c
  UartCmd_Init();          /* 视觉串口：挂单字节接收中断 */
```

**2.3 主循环加一行**（`USER CODE BEGIN 3` 里，`Control_Update(...)` 之后）

```c
    const PS2_Event event = PS2_Poll(HAL_GetTick());
    const PS2_State pad = PS2_GetState();
    Control_Update(HAL_GetTick(), event, &pad);
    /* 视觉链路正常时覆盖手柄输出；掉线 300 ms 立即停车 */
    UartCmd_Poll(HAL_GetTick());
```

顺序很重要：必须放在 `Control_Update` 后面，这样视觉接管时能覆盖手柄的 PWM。

---

## 3. 改 `usart.c`（两处，`HAL_UART_MspInit` 里）

**3.1 NVIC 必须使能**——不开这句，`HAL_UART_Receive_IT` 挂上的中断永远不来，表现为"完全收不到数据"，很容易误判成接线问题。

在 `USER CODE BEGIN USART2_MspInit 1` 和 `USER CODE END USART2_MspInit 1` 之间加：

```c
    /* 不开 NVIC，HAL_UART_Receive_IT 挂上的中断永远不来 */
    HAL_NVIC_SetPriority(USART2_IRQn, 1, 0);
    HAL_NVIC_EnableIRQ(USART2_IRQn);
```

**3.2 RX 引脚上拉**

原来 PA3 配的是 `GPIO_NOPULL`，浮空会收噪声，解析全乱。改成：

```c
    GPIO_InitStruct.Pin = GPIO_PIN_3;
    GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
    GPIO_InitStruct.Pull = GPIO_PULLUP;   /* RX 浮空会收噪声，必须上拉 */
    HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);
```

---

## 4. 改 `stm32f1xx_it.c`（一处）

这个工程里原本没有 USART2 的中断入口，加到 `USER CODE BEGIN 1` 里：

```c
/* 视觉串口接收：USART2 中断入口（NVIC 在 HAL_UART_MspInit 里使能） */
void USART2_IRQHandler(void)
{
  extern UART_HandleTypeDef huart2;
  HAL_UART_IRQHandler(&huart2);
}
```

---

## 5. Keil 工程加文件

`Application/User/Modules` 组右键 → **Add Existing Files to Group** → 选 `Core/Src/uart_cmd.c`。

不加这一步，编译器根本不会编这个文件，前面全白做。

---

## 6. 指令语义（2026-12-07 已与电控对齐）

| 帧 | 含义 | 实现 |
|---|---|---|
| `F,arg` | 前进 | `forward = +arg` |
| `B,arg` | 后退 | `forward = -arg`（现网不发，可先不做） |
| `L,arg` | 原地转，逆时针 | `forward = 0`，`right_turn = -arg` |
| `R,arg` | 原地转，顺时针 | `forward = 0`，`right_turn = +arg` |
| `S,0` | 停 | 四轮归零 |
| `E,0` | 本轮结束 | 等同停；置"本轮已收尾"标志，供回传模块补传 |
| `N,0` | **新一轮开始** | 等同停；置"开新一轮"标志，回传模块据此把 `i` 归零、清缓冲 |

- `arg` 范围 0~100，**直接等于占空比百分比**（`CCR = arg`，ARR=99 线性映射）
- 所以 `CMD_DUTY_LIMIT` 必须是 **100**。传 40 会把 `F,30` 压成 13.5%，`arg` 就失去线性意义了
- 安全上限放在发送端（ESP32 侧 `ARG_HARD_MAX = 45`），接收端按电控口径不限幅

**已拍板的三点：**
1. `L/R` 确定是**原地差速转**，`forward` 严格为 0，不走弧线
2. 手柄接管：**运行中手柄不抢占**；串口掉线、四轮归零之后，允许手柄接管把车开回来（逃生用）。不是"掉线后继续按旧指令跑"，两者不要混
3. 补一条：`x` 急停也走串口，串口挂了同样发不出去，**物理断电必须独立存在**

### 6.1 轮次边界：`N` 帧（新增，必须处理）

每轮的**第一条**帧是 `$CMD,<seq>,N,0`，先于该轮任何 `F/L/R/S`。收到它要做的只有三件：

1. 回传记录序号 `i` 置 0
2. 清空上一轮的记录缓冲和计数（`total` / `got` / `bad` / `dup`）
3. 车保持停，**不产生任何动作**

**为什么不用"重启 STM32"：** 重启会连带丢掉上一轮还没收到 `$RECACK ok` 的记录；而且算法侧不知道你重启过，`i` 突然归零会被当成重复号，整轮对账作废。

**兜底（收不到 `N` 时）：** `E` 之后收到的第一条合法 `F/L/R`，同样视为新一轮开始，`i` 归零、清缓冲。别把这条当主路径，但必须写——开局瞬间链路出错时，靠它保住这一轮的数据。

**清空时机：** 收到 `$RECACK,...,ok` **不要立刻清**，只标记"已确认"；真正的清空等到下一轮 `N` 到来。否则一个 ack 丢了就永久丢数据。

**`$STS` 保留到 `E` 为止：** 收到合法 `E` 后停发 `$STS`（2 Hz 心跳），把通道让给 `$RECDONE` 补传和 `$RECACK`。`E` 之前照发。

---

## 7. 验收四条

1. 我发 `F,30` → 车往前走（占空比 30%）；发 `S,0` → 停
2. 拔掉信号线 → 300 ms 内四轮停，**且此后推手柄车不动**（证明没回落手柄）
3. 重新插上线、我发 `F,30` → 车能恢复走（证明无需复位）
4. 我发一帧故意把校验位改错 → 车不动（说明校验生效，不是"有数据就执行"）

---

## 附录 A：`uart_cmd.h` 全文

```c
#ifndef UART_CMD_H
#define UART_CMD_H

#include <stdint.h>

/* 视觉串口指令接收（区域二协议 v1.2）
 *
 * 帧格式（ASCII，10 Hz）：
 *     $CMD,<seq>,<F|B|L|R|S|E|N>,<arg>*<xor>\n
 *     xor = '$' 与 '*' 之间所有字节异或，两位大写十六进制
 *
 * 语义：
 *     F/B  前进/后退，arg 0~100（= 占空比上限的百分比）
 *     L/R  原地差速转，arg 0~100；L 逆时针、R 顺时针
 *     S    停
 *     E    本轮结束（等价于停，并锁存日志）
 *     N    新一轮开始（等价于停，并让回传模块把 i 归零、清缓冲）
 *
 * 安全：
 *     - 校验不过的帧直接丢弃
 *     - 300 ms 收不到合法帧 → 四轮 PWM 归零，并保持停车（不回落手柄）
 *     - 收到任意一条合法帧 → 立即恢复接管
 *     - $REC / $STS 等上行帧不参与 300 ms 判定，只有 $CMD 喂狗
 */

void UartCmd_Init(void);

/* 主循环每圈调用，必须放在 Control_Update() 之后：
 * 视觉有链路时覆盖手柄输出；掉线时压停并保持，不交还给手柄。 */
void UartCmd_Poll(uint32_t now);

/* 接收中断里逐字节调用 */
void UartCmd_OnByte(uint8_t b);

/* 1 = 视觉链路正常接管中 */
uint8_t UartCmd_IsArmed(void);

/* 取出并清掉"新一轮开始"标志（收到 N，或 E 之后的第一条 F/L/R）。
 * 回传模块每圈调一次；返回 1 就执行 i=0、清缓冲。 */
uint8_t UartCmd_TakeNewRound(void);

/* 取出并清掉"本轮已收尾"标志（收到 E）。回传模块据此补传 + 发 $RECDONE。 */
uint8_t UartCmd_TakeRoundEnd(void);

#endif
```

## 附录 B：`uart_cmd.c` 全文

```c
#include "uart_cmd.h"
#include "chassis.h"
#include "usart.h"

#include <stdlib.h>
#include <string.h>

#include "stm32f1xx_hal.h"

#define CMD_TIMEOUT_MS    300U   /* 规则硬要求：300 ms 无合法帧必须停 */
#define CMD_DUTY_LIMIT    100U   /* arg 直接等于占空比百分比（CCR=arg），不能传 40 */
#define CMD_LINE_MAX      48U
#define CMD_APPLY_PERIOD  10U    /* 10 ms 重发一次，配合驱动层反向刹车等待 */

extern UART_HandleTypeDef huart2;

static uint8_t  s_rx_byte;
static char     s_line[CMD_LINE_MAX];
static uint8_t  s_len;
static uint8_t  s_in_frame;

static volatile uint8_t  s_armed;
static volatile uint8_t  s_had_link;      /* 曾经接管过：掉线后要继续压停，不交还手柄 */
static volatile uint32_t s_last_ok_ms;
static volatile int16_t  s_tgt_fwd;
static volatile int16_t  s_tgt_turn;
static volatile uint8_t  s_new_round;     /* N 帧，或 E 之后的第一条 F/L/R */
static volatile uint8_t  s_round_end;     /* E 帧 */
static volatile uint8_t  s_round_closed;  /* 已见过 E，等下一轮 */

static uint32_t s_last_apply_ms;

static int Hex2(const char *p)
{
  int v = 0;
  for (int i = 0; i < 2; ++i)
  {
    const char c = p[i];
    v <<= 4;
    if (c >= '0' && c <= '9')       v |= c - '0';
    else if (c >= 'A' && c <= 'F')  v |= c - 'A' + 10;
    else if (c >= 'a' && c <= 'f')  v |= c - 'a' + 10;
    else return -1;
  }
  return v;
}

/* $CMD,<seq>,<cmd>,<arg>*<xor> */
static void ParseLine(const char *s, uint32_t now)
{
  if (s[0] != '$') return;

  const char *star = strrchr(s, '*');
  if (star == NULL || star[1] == '\0' || star[2] == '\0') return;

  uint8_t calc = 0;
  for (const char *p = s + 1; p < star; ++p) calc ^= (uint8_t)*p;

  const int given = Hex2(star + 1);
  if (given < 0 || (uint8_t)given != calc) return;   /* 校验失败：丢弃，不执行 */

  const char *c1 = strchr(s, ',');            /* ,<seq> */
  if (c1 == NULL) return;
  const char *c2 = strchr(c1 + 1, ',');       /* ,<cmd> */
  if (c2 == NULL) return;
  const char *c3 = strchr(c2 + 1, ',');       /* ,<arg> */
  if (c3 == NULL) return;

  const char cmd = c2[1];
  int arg = atoi(c3 + 1);
  if (arg < 0)   arg = 0;
  if (arg > 100) arg = 100;

  int16_t fwd = 0;
  int16_t turn = 0;
  switch (cmd)
  {
    case 'F': fwd = (int16_t)arg;   turn = 0;              break;
    case 'B': fwd = (int16_t)-arg;  turn = 0;              break;
    case 'L': fwd = 0;              turn = (int16_t)-arg;  break;  /* 逆时针 */
    case 'R': fwd = 0;              turn = (int16_t)arg;   break;  /* 顺时针 */
    case 'S': fwd = 0;              turn = 0;              break;
    case 'E': fwd = 0;              turn = 0;              break;
    case 'N': fwd = 0;              turn = 0;              break;
    default:  return;
  }

  /* 轮次边界：N 是显式开轮；E 之后的第一条 F/L/R 是兜底开轮 */
  if (cmd == 'N')
  {
    s_new_round  = 1;
    s_round_closed = 0;
  }
  else if (cmd == 'E')
  {
    s_round_end    = 1;
    s_round_closed = 1;
  }
  else if ((cmd == 'F' || cmd == 'L' || cmd == 'R') && s_round_closed)
  {
    s_new_round    = 1;
    s_round_closed = 0;
  }

  s_tgt_fwd  = fwd;
  s_tgt_turn = turn;
  s_last_ok_ms = now;
  s_armed = 1;              /* 收到合法帧立即接管，无冷却 */
  s_had_link = 1;
}

void UartCmd_OnByte(uint8_t b)
{
  if (b == '$')
  {
    s_in_frame = 1;
    s_len = 0;
    s_line[s_len++] = (char)b;
    return;
  }

  if (!s_in_frame)
  {
    return;
  }

  if (b == '\n' || b == '\r')
  {
    if (s_len > 0)
    {
      s_line[s_len] = '\0';
      ParseLine(s_line, HAL_GetTick());
    }
    s_in_frame = 0;
    s_len = 0;
    return;
  }

  if (s_len < (CMD_LINE_MAX - 1U))
  {
    s_line[s_len++] = (char)b;
  }
  else
  {
    s_in_frame = 0;   /* 超长帧直接丢弃 */
    s_len = 0;
  }
}

void UartCmd_Init(void)
{
  s_len = 0;
  s_in_frame = 0;
  s_armed = 0;
  s_had_link = 0;
  s_tgt_fwd = 0;
  s_tgt_turn = 0;
  s_last_ok_ms = 0;
  s_last_apply_ms = 0;
  s_new_round = 0;
  s_round_end = 0;
  s_round_closed = 0;
  (void)HAL_UART_Receive_IT(&huart2, &s_rx_byte, 1U);
}

uint8_t UartCmd_TakeNewRound(void)
{
  if (s_new_round)
  {
    s_new_round = 0;
    return 1;
  }
  return 0;
}

uint8_t UartCmd_TakeRoundEnd(void)
{
  if (s_round_end)
  {
    s_round_end = 0;
    return 1;
  }
  return 0;
}

void UartCmd_Poll(uint32_t now)
{
  if (!s_armed)
  {
    /* 从未接管过：底盘交给手柄，不干预 */
    /* 接管过又掉线：持续压停，不回落手柄 —— 否则视觉挂了车会被手柄状态带走 */
    if (s_had_link)
    {
      Chassis_Stop(now);
    }
    return;
  }

  if ((uint32_t)(now - s_last_ok_ms) > CMD_TIMEOUT_MS)
  {
    s_armed = 0;
    Chassis_Stop(now);                 /* 掉线必须停 */
    return;
  }

  if ((uint32_t)(now - s_last_apply_ms) >= CMD_APPLY_PERIOD)
  {
    s_last_apply_ms = now;
    Chassis_Drive(s_tgt_fwd, 0, s_tgt_turn, CMD_DUTY_LIMIT, now);
  }
}

uint8_t UartCmd_IsArmed(void)
{
  return s_armed;
}

/* HAL 接收完成回调：重新挂一字节接收 */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
  if (huart->Instance == USART2)
  {
    UartCmd_OnByte(s_rx_byte);
    (void)HAL_UART_Receive_IT(&huart2, &s_rx_byte, 1U);
  }
}
```
