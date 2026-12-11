#include "rec_parse.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hex2(const char *s)
{
  int v = 0;
  for (int k = 0; k < 2; ++k) {
    const char c = s[k];
    v <<= 4;
    if (c >= '0' && c <= '9')      v |= c - '0';
    else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
    else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
    else return -1;
  }
  return v;
}

/* 按逗号切分，最多 maxf 段；返回实际段数（原地把逗号改成 '\0'） */
static int split(char *s, char *f[], int maxf)
{
  int n = 0;
  f[n++] = s;
  for (char *p = s; *p; ++p) {
    if (*p == ',') {
      *p = '\0';
      if (n >= maxf) return n;
      f[n++] = p + 1;
    }
  }
  return n;
}

void rpInit(RecParser *p)
{
  memset(p, 0, sizeof(*p));
  p->strictZero = 1;   /* 新一轮：必须先见到 i==0 */
}

/* 返回 1 = 首次见到（计入 got），0 = 重复号（只计 dup，调用方不得重复落盘） */
static int markSeen(RecParser *p, uint32_t i)
{
  const uint32_t bi = i >> 3;
  const uint8_t  bm = (uint8_t)(1u << (i & 7u));
  if (p->seen[bi] & bm) { p->dup++; return 0; }
  p->seen[bi] |= bm;
  p->got++;
  return 1;
}

static RpEvent parseLine(RecParser *p, RecLine *out)
{
  if (p->line[0] != '$') { p->bad++; return RP_ERR; }

  char *star = strrchr(p->line, '*');
  if (star == NULL || star[1] == '\0' || star[2] == '\0') { p->bad++; return RP_ERR; }

  uint8_t calc = 0;
  for (char *q = p->line + 1; q < star; ++q) calc ^= (uint8_t)*q;

  const int given = hex2(star + 1);
  if (given < 0 || (uint8_t)given != calc) { p->bad++; return RP_ERR; }

  *star = '\0';   /* 截断，后面按逗号切 */

  if (strncmp(p->line, "$REC,", 5) == 0) {
    char *f[6];
    if (split(p->line + 5, f, 6) < 6) { p->bad++; return RP_ERR; }

    const uint32_t i   = (uint32_t)strtoul(f[0], NULL, 10);
    const uint16_t seq = (uint16_t)strtoul(f[1], NULL, 10);
    const char     cmd = f[2][0];
    const int      arg = atoi(f[3]);
    const uint32_t ms  = (uint32_t)strtoul(f[4], NULL, 10);
    const uint8_t  ok  = (strcmp(f[5], "ok") == 0) ? 1 : 0;

    if (p->strictZero) {
      /* 开轮对齐：本轮第一条必须是 i==0（STM32 收到 N 才会归零）。
         在这之前到的一律当上一轮残留：不写位图、不计 got，只计数。 */
      if (i != 0) { p->stale++; return RP_STALE; }
      p->strictZero = 0;
    }

    if (i >= RP_MAX_REC) { p->overflow++; }
    else if (!markSeen(p, i)) {
      /* 整轮重发导致的重复号：正常，不落盘、不计数，但 maxI 仍要跟着走 */
      if (!p->hasMax || i > p->maxI) { p->maxI = i; p->hasMax = 1; }
      return RP_DUP;
    }

    if (!p->hasMax || i > p->maxI) { p->maxI = i; p->hasMax = 1; }

    if (out) {
      out->i = i; out->seq = seq; out->cmd = cmd;
      out->arg = arg; out->ms = ms; out->ok = ok;
    }
    return RP_REC;
  }

  if (strncmp(p->line, "$RECBATCH,", 10) == 0) {
    char *f[3];
    if (split(p->line + 10, f, 3) < 3) { p->bad++; return RP_ERR; }
    p->batchCount++;
    return RP_BATCH;
  }

  if (strncmp(p->line, "$RECDONE,", 9) == 0) {
    char *f[1];
    if (split(p->line + 9, f, 1) < 1) { p->bad++; return RP_ERR; }
    p->done  = 1;
    p->total = (uint32_t)strtoul(f[0], NULL, 10);
    return RP_DONE;
  }

  return RP_NONE;   /* 校验通过但不是我们认的帧（$STS 等）：忽略，不计 bad */
}

RpEvent rpFeed(RecParser *p, uint8_t b, RecLine *out)
{
  if (b == '$') {
    p->inFrame = 1;
    p->len = 0;
    p->line[p->len++] = '$';
    return RP_NONE;
  }

  if (!p->inFrame) return RP_NONE;

  if (b == '\n' || b == '\r') {
    p->inFrame = 0;
    if (p->len == 0) return RP_NONE;
    p->line[p->len] = '\0';
    const RpEvent e = parseLine(p, out);
    p->len = 0;
    return e;
  }

  if (p->len >= (uint16_t)(RP_LINE_MAX - 1)) {
    p->inFrame = 0;
    p->len = 0;
    p->bad++;
    return RP_ERR;
  }

  p->line[p->len++] = (char)b;
  return RP_NONE;
}

uint8_t rpComplete(const RecParser *p)
{
  if (!p->done || p->total == 0) return 0;
  if (p->total > RP_MAX_REC)     return 0;
  if (p->overflow)               return 0;   /* 重复号不算失败：整轮重发必然重复 */
  if (p->got != p->total)        return 0;

  for (uint32_t i = 0; i < p->total; ++i) {
    if (!(p->seen[i >> 3] & (uint8_t)(1u << (i & 7u)))) return 0;
  }
  return 1;
}

int rpGaps(const RecParser *p, uint32_t *out, int cap)
{
  uint32_t hi = p->done ? p->total : (p->hasMax ? p->maxI + 1 : 0);
  if (hi > RP_MAX_REC) hi = RP_MAX_REC;   /* 防越界：i 越界时 maxI 可能超出位图 */
  int n = 0;
  uint32_t i = 0;

  while (i < hi) {
    if (p->seen[i >> 3] & (uint8_t)(1u << (i & 7u))) { i++; continue; }
    const uint32_t s = i;
    while (i < hi && !(p->seen[i >> 3] & (uint8_t)(1u << (i & 7u)))) i++;
    if (n < cap) {
      out[n * 2 + 0] = s;
      out[n * 2 + 1] = i - 1;
      n++;
    } else {
      break;
    }
  }
  return n;
}

int rpBuildAck(const RecParser *p, int flushed, char *buf, size_t cap)
{
  const char *verdict = (flushed && rpComplete(p)) ? "ok" : "bad";

  char body[56];
  const int n = snprintf(body, sizeof(body), "$RECACK,%lu,%lu,%s",
                         (unsigned long)p->got, (unsigned long)p->total, verdict);
  if (n <= 0) return 0;

  uint8_t x = 0;
  for (int k = 1; k < n; ++k) x ^= (uint8_t)body[k];

  return snprintf(buf, cap, "%s*%02X\n", body, (unsigned)x);
}
