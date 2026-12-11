/**
 * stm32_ref_receive.c —— ESP32 指令帧接收参考实现（给固件侧改）
 *
 * 这份是**参考代码**，不是可直接编译的工程文件，需要挂到你的 STM32 工程里。
 * 目标：USART2、115200 8N1、收到 $CMD,<seq>,<cmd>,<arg>*<XX>\n 后
 *       更新目标速度，并且**300 ms 收不到合法帧就停车**（规则硬要求）。
 *
 * 用法（HAL 为例）：
 *   1) main 里初始化完串口后调用 RV_Init(&huart2);
 *   2) 在 HAL_UART_RxCpltCallback 里调用 RV_OnByte(byte) 并重新挂上接收：
 *          void HAL_UART_RxCpltCallback(UART_HandleTypeDef *h) {
 *              if (h == &huart2) { RV_OnByte(g_rx_byte); HAL_UART_Receive_IT(&huart2, &g_rx_byte, 1); }
 *          }
 *   3) 主循环每 1~5 ms 调一次 RV_Tick()，它内部判断失联并写 g_rv_speed/g_rv_steer；
 *   4) 你在电机控制里用 g_rv_speed / g_rv_steer 当作目标值即可。
 *
 * 校验方式必须和 ESP32 侧完全一致：'$' 与 '*' 之间所有字符的异或。
 * PC 侧同协议工具：D:\robot_vision\pc\rv_cmd.py（sim / decode / selftest）
 */

#include <stdint.h>
#include <string.h>

/* ---------------- 供电机控制读取的输出 ---------------- */
volatile int16_t g_rv_speed = 0;   /* 0~100，0 = 停 */
volatile int16_t g_rv_steer = 0;   /* -100 左 ~ +100 右，0 = 直行 */
volatile uint8_t g_rv_online = 0;  /* 1 = 最近 300ms 内收到过合法帧 */
volatile uint32_t g_rv_ok_cnt = 0; /* 合法帧计数（写进证据日志用） */
volatile uint32_t g_rv_bad_cnt = 0;/* 坏帧计数 */
volatile uint32_t g_rv_drop_cnt = 0;/* 序号跳变次数 */

#define RV_LINE_MAX   64
#define RV_TIMEOUT_MS 300   /* 规则要求：收不到指令必须停 */

static char     s_line[RV_LINE_MAX];
static uint8_t  s_len = 0;
static uint32_t s_last_ok_ms = 0;
static uint16_t s_last_seq = 0;
static uint8_t  s_have_seq = 0;

/* 由你的工程提供：返回毫秒时基 */
extern uint32_t HAL_GetTick(void);

/* ---------------- 内部工具 ---------------- */

/* '$' 与 '*' 之间的异或，必须和 ESP32 侧一致 */
static uint8_t rv_xor(const char *body, uint16_t n)
{
    uint8_t x = 0;
    for (uint16_t i = 0; i < n; ++i) x ^= (uint8_t)body[i];
    return x;
}

static uint8_t rv_hex2(const char *p)   /* 两位十六进制 -> 值；失败返回 0xFF */
{
    uint8_t v = 0;
    for (int i = 0; i < 2; ++i) {
        char c = p[i];
        uint8_t d;
        if (c >= '0' && c <= '9')      d = c - '0';
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else return 0xFF;
        v = (uint8_t)((v << 4) | d);
    }
    return v;
}

/* 解析一行；成功返回 1 */
static uint8_t rv_parse(char *line, uint16_t *seq, char *cmd, uint8_t *arg)
{
    char *star = strchr(line, '*');
    if (!star) return 0;
    /* 校验：$ 与 * 之间（line 已去掉开头的 '$'） */
    uint8_t want = rv_hex2(star + 1);
    if (want == 0xFF) return 0;
    if (rv_xor(line, (uint16_t)(star - line)) != want) return 0;
    *star = '\0';

    /* 字段：CMD,<seq>,<cmd>,<arg> */
    char *p = line;
    if (strncmp(p, "CMD,", 4) != 0) return 0;
    p += 4;
    char *c1 = strchr(p, ','); if (!c1) return 0;
    char *c2 = strchr(c1 + 1, ','); if (!c2) return 0;
    *c1 = '\0'; *c2 = '\0';

    uint32_t s = 0;
    for (char *q = p; *q; ++q) { if (*q < '0' || *q > '9') return 0; s = s * 10 + (uint32_t)(*q - '0'); }
    if (s > 65535) return 0;
    *seq = (uint16_t)s;

    if (c1[1] == '\0' || c2[1] == '\0') return 0;
    if (c2[1] != 'F' && c2[1] != 'L' && c2[1] != 'R' && c2[1] != 'S') return 0;
    *cmd = c2[1];

    uint32_t a = 0;
    for (char *q = c2 + 2; *q; ++q) { if (*q < '0' || *q > '9') return 0; a = a * 10 + (uint32_t)(*q - '0'); }
    if (a > 100) return 0;
    *arg = (uint8_t)a;
    return 1;
}

/* ---------------- 对外接口 ---------------- */

void RV_Init(void)
{
    memset(s_line, 0, sizeof(s_line));
    s_len = 0;
    s_have_seq = 0;
    s_last_ok_ms = HAL_GetTick();
    g_rv_speed = 0; g_rv_steer = 0; g_rv_online = 0;
}

/* 串口中断里逐字节喂进来 */
void RV_OnByte(uint8_t b)
{
    if (b == '\n' || b == '\r') {
        if (s_len > 2 && s_line[0] == '$') {
            uint16_t seq; char cmd; uint8_t arg;
            char buf[RV_LINE_MAX];
            memcpy(buf, s_line + 1, s_len);          /* 跳过 '$' */
            buf[s_len - 1] = '\0';
            if (rv_parse(buf, &seq, &cmd, &arg)) {
                /* 序号跳变统计（可选，用于诊断丢帧） */
                if (s_have_seq) {
                    uint16_t d = (uint16_t)(seq - s_last_seq);
                    if (d != 1) g_rv_drop_cnt++;
                }
                s_last_seq = seq; s_have_seq = 1;
                s_last_ok_ms = HAL_GetTick();
                g_rv_ok_cnt++;
                g_rv_online = 1;

                /* 指令 -> 目标值。注意 S 是立即停车。 */
                switch (cmd) {
                    case 'F': g_rv_speed = arg;        g_rv_steer = 0;            break;
                    case 'L': g_rv_speed = arg;        g_rv_steer = -arg;         break;
                    case 'R': g_rv_speed = arg;        g_rv_steer = +arg;         break;
                    case 'S': default: g_rv_speed = 0; g_rv_steer = 0;            break;
                }
            } else {
                g_rv_bad_cnt++;
            }
        }
        s_len = 0;
        s_line[0] = '\0';
        return;
    }
    if (s_len < RV_LINE_MAX - 1) s_line[s_len++] = (char)b;
    else s_len = 0;                       /* 溢出就丢弃这一行，等下一个换行 */
}

/* 主循环每 1~5 ms 调一次 */
void RV_Tick(void)
{
    uint32_t now = HAL_GetTick();
    if (now - s_last_ok_ms >= RV_TIMEOUT_MS) {
        /* 失联：必须停车。这是规则里的安全条款，也是电控考核项。 */
        if (g_rv_online) { g_rv_online = 0; }
        g_rv_speed = 0;
        g_rv_steer = 0;
    }
}

/*
 * 接入清单（STM32 侧逐条确认）：
 *   [ ] USART2 配置 115200 8N1，无硬件流控，NVIC 使能
 *   [ ] HAL_UART_Receive_IT 每收一个字节都重新挂上（别忘了 RTOS 里的互斥）
 *   [ ] 主循环调 RV_Tick()
 *   [ ] 电机控制里用 g_rv_speed / g_rv_steer 作为目标值
 *   [ ] 死区确认：低于多少占空比电机不转？把结果告诉算法侧，用于调 arg 映射
 *   [ ] 300 ms 失联停车**实测**：发着指令突然拔掉 ESP32，车必须停
 *   [ ] "STM32 接收指令记录"要能拿出来（规则板端证据四件套之一）
 */
