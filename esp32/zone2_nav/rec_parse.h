#ifndef REC_PARSE_H
#define REC_PARSE_H

/* STM32 上行证据记录解析（纯 C++，不依赖 Arduino / STL）
 *
 *   $REC,<i>,<seq>,<cmd>,<arg>,<ms>,<ok|bad>*<xor>\n
 *   $RECBATCH,<start_i>,<end_i>,<n>*<xor>\n
 *   $RECDONE,<total>*<xor>\n
 *
 * xor = '$' 与 '*' 之间所有字节异或，两位大写十六进制。
 *
 * 设计约束：
 *   - 不带任何堆分配、不依赖 String/qsort，板端和 PC 单测跑同一份代码
 *   - 去重用位图，容量 RP_MAX_REC（60s @10Hz 约 600 条，1024 够）
 *   - 只做"收到了什么"，不做落盘；落盘由调用方决定（SD / LittleFS）
 */

#include <stdint.h>
#include <stddef.h>

#define RP_LINE_MAX   64
#define RP_MAX_REC    1024

enum RpEvent {
  RP_NONE  = 0,
  RP_REC   = 1,   /* 收到一条新记录，out 已填 */
  RP_BATCH = 2,   /* 收到批尾 */
  RP_DONE  = 3,   /* 收到收尾帧 */
  RP_ERR   = 4,   /* 校验/格式错误，已计入 bad */
  RP_DUP   = 5,   /* 重复号（整轮重发时的正常现象），out 未填，调用方不要重复落盘 */
  RP_STALE = 6    /* 开轮未对齐时收到的上轮残留号，未计入 got，且不写位图 */
};

struct RecLine {
  uint32_t i;
  uint16_t seq;
  char     cmd;
  int      arg;
  uint32_t ms;
  uint8_t  ok;      /* 1=ok  0=bad */
};

struct RecParser {
  uint8_t  seen[RP_MAX_REC / 8];
  uint32_t got;        /* 去重后计入的条数 */
  uint32_t dup;        /* 重复条数 */
  uint32_t stale;      /* 开轮未对齐时被丢弃的上轮残留条数 */
  uint32_t bad;        /* 校验失败或格式错误的行数 */
  uint32_t overflow;   /* i 超出容量的条数 */
  uint32_t maxI;
  uint8_t  hasMax;
  uint8_t  strictZero; /* 1 = 本轮还没见到 i==0，非 0 号一律当上轮残留 */
  uint32_t batchCount;
  uint8_t  done;
  uint32_t total;

  char     line[RP_LINE_MAX];
  uint16_t len;
  uint8_t  inFrame;
};

void    rpInit(RecParser *p);
RpEvent rpFeed(RecParser *p, uint8_t b, RecLine *out);

/* 1 = 收齐且连续无缺（不含"是否落盘"，落盘状态由调用方传入 rpBuildAck）
 * 注意：重复号不算失败——整轮重发必然产生重复，dup 只作统计。 */
uint8_t rpComplete(const RecParser *p);

/* 缺口按 [start,end] 成对写入 out；返回缺口个数（cap 以"对数"计） */
int     rpGaps(const RecParser *p, uint32_t *out, int cap);

/* 生成 $RECACK 行（含 XOR 与换行），返回写入长度 */
int     rpBuildAck(const RecParser *p, int flushed, char *buf, size_t cap);

#endif
