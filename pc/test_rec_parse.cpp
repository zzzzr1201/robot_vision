/* rec_parse 的离线单测：不需要板子，PC 上编译跑
 *
 *   g++ -std=c++11 -O1 rec_parse.cpp test_rec_parse.cpp -o test_rec && ./test_rec
 *
 * 覆盖：全齐 / 缺号 / 重复 / 校验错 / 缺收尾 / total 不符 / i 越界 /
 *       未知帧 / flush 失败 / 帧外噪声 / CR 断行 / 超长行 / bad 记录
 */

#include "rec_parse.h"

#include <stdio.h>
#include <string.h>
#include <string>

static int g_pass = 0, g_fail = 0;

static void check(bool cond, const char *name)
{
  if (cond) { g_pass++; printf("  PASS  %s\n", name); }
  else      { g_fail++; printf("  FAIL  %s\n", name); }
}

/* 拼一帧：body 从 '$' 开始，自动补 *XX\n */
static std::string mk(const std::string &body)
{
  unsigned char x = 0;
  for (size_t i = 1; i < body.size(); ++i) x ^= (unsigned char)body[i];
  char tail[8];
  snprintf(tail, sizeof(tail), "*%02X\n", (unsigned)x);
  return body + tail;
}

static std::string rec(uint32_t i, uint16_t seq, char cmd, int arg, uint32_t ms, const char *flag)
{
  char b[96];
  snprintf(b, sizeof(b), "$REC,%lu,%u,%c,%d,%lu,%s",
           (unsigned long)i, (unsigned)seq, cmd, arg, (unsigned long)ms, flag);
  return mk(b);
}

static void feedStr(RecParser *p, const std::string &s, int *nrec, int *nerr)
{
  RecLine ln;
  for (size_t i = 0; i < s.size(); ++i) {
    const RpEvent e = rpFeed(p, (uint8_t)s[i], &ln);
    if (e == RP_REC && nrec) (*nrec)++;
    if (e == RP_ERR && nerr) (*nerr)++;
  }
}

static std::string ackOf(const RecParser *p, int flushed)
{
  char buf[80];
  rpBuildAck(p, flushed, buf, sizeof(buf));
  return std::string(buf);
}

static std::string runN(uint32_t n, uint32_t skipFrom = 0xFFFFFFFF, uint32_t skipTo = 0)
{
  std::string s;
  for (uint32_t i = 0; i < n; ++i) {
    if (i >= skipFrom && i <= skipTo) continue;
    s += rec(i, (uint16_t)i, (i % 20 == 0) ? 'S' : 'F', 30, 1000 + i, "ok");
  }
  return s;
}

int main(void)
{
  {
    printf("[1] 600 条完整\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(600), &nrec, &nerr);
    feedStr(&p, mk("$RECBATCH,0,199,200"), &nrec, &nerr);
    feedStr(&p, mk("$RECBATCH,200,399,200"), &nrec, &nerr);
    feedStr(&p, mk("$RECBATCH,400,599,200"), &nrec, &nerr);
    feedStr(&p, mk("$RECDONE,600"), &nrec, &nerr);

    check(nrec == 600, "收到 600 条 RP_REC");
    check(p.got == 600, "got == 600");
    check(p.dup == 0 && p.bad == 0 && p.overflow == 0, "无重复/无坏帧/无溢出");
    check(p.batchCount == 3, "批次计数 3");
    check(p.done == 1 && p.total == 600, "RECDONE 生效");
    check(rpComplete(&p) == 1, "完整");
    check(ackOf(&p, 1) == "$RECACK,600,600,ok*35\n", "ACK = $RECACK,600,600,ok*35");
  }

  {
    printf("[2] 缺 100~109\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(600, 100, 109), &nrec, &nerr);
    feedStr(&p, mk("$RECDONE,600"), &nrec, &nerr);

    uint32_t gaps[32];
    const int ng = rpGaps(&p, gaps, 16);
    check(p.got == 590, "got == 590");
    check(ng == 1, "1 个缺口");
    check(gaps[0] == 100 && gaps[1] == 109, "缺口 = [100,109]");
    check(rpComplete(&p) == 0, "判不完整");
    check(ackOf(&p, 1).find(",bad*") != std::string::npos, "ACK bad");
  }

  {
    printf("[3] i=5 重复\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(600), &nrec, &nerr);
    feedStr(&p, rec(5, 5, 'F', 30, 1, "ok"), &nrec, &nerr);
    feedStr(&p, mk("$RECDONE,600"), &nrec, &nerr);
    check(p.dup == 1, "dup == 1");
    check(p.got == 600, "got 仍是 600（去重）");
    check(nrec == 600, "重复号不再回 RP_REC（不重复落盘）");
    check(rpComplete(&p) == 1, "整轮重发的重复不算失败");
  }

  {
    printf("[3b] 整轮重发一遍（600 条全重复）\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(600), &nrec, &nerr);
    feedStr(&p, runN(600), &nrec, &nerr);   // 重发
    feedStr(&p, mk("$RECDONE,600"), &nrec, &nerr);
    check(p.dup == 600, "dup == 600");
    check(p.got == 600, "got 仍 600");
    check(rpComplete(&p) == 1, "重发后仍判完整");
    check(ackOf(&p, 1).find(",ok*") != std::string::npos, "ACK 回 ok");
  }

  {
    printf("[4] 校验错\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(10), &nrec, &nerr);
    const uint32_t gotBefore = p.got;
    const uint32_t badBefore = p.bad;
    feedStr(&p, "$REC,10,10,F,30,1010,ok*00\n", &nrec, &nerr);
    check(p.bad == badBefore + 1, "bad +1");
    check(p.got == gotBefore, "got 不变（不执行、不计入）");
    check(nerr == 1, "返回 RP_ERR");
  }

  {
    printf("[5] 缺 RECDONE\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(600), &nrec, &nerr);
    check(rpComplete(&p) == 0, "不收尾 → 不完整");
    check(ackOf(&p, 1).find(",bad*") != std::string::npos, "ACK bad");
  }

  {
    printf("[6] total 报 601 实收 600\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(600), &nrec, &nerr);
    feedStr(&p, mk("$RECDONE,601"), &nrec, &nerr);
    check(rpComplete(&p) == 0, "不够数 → 不完整");
  }

  {
    printf("[7] i=2000 越界\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(1), &nrec, &nerr);          // 先对齐 i=0
    feedStr(&p, rec(2000, 1, 'F', 30, 1, "ok"), &nrec, &nerr);
    check(p.overflow == 1, "overflow == 1");
    feedStr(&p, mk("$RECDONE,1"), &nrec, &nerr);
    check(rpComplete(&p) == 0, "溢出 → 不完整");
  }

  {
    printf("[8] $STS 帧应被忽略\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, mk("$STS,7,1,0,120,3,0"), &nrec, &nerr);
    check(p.bad == 0, "不计坏帧");
    check(nrec == 0, "不产生记录");
  }

  {
    printf("[9] flush 失败\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(600), &nrec, &nerr);
    feedStr(&p, mk("$RECDONE,600"), &nrec, &nerr);
    check(rpComplete(&p) == 1, "数据本身完整");
    check(ackOf(&p, 0).find(",bad*") != std::string::npos, "flush=0 → ACK bad");
  }

  {
    printf("[10] 帧外乱码\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, "xx\r\nyy\n", &nrec, &nerr);
    feedStr(&p, runN(5), &nrec, &nerr);
    check(p.bad == 0, "帧外字节不计坏帧");
    check(p.got == 5, "记录正常计入");
  }

  {
    printf("[11] CR 断行\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    std::string s = rec(0, 0, 'F', 30, 10, "ok");
    if (!s.empty() && s[s.size() - 1] == '\n') s[s.size() - 1] = '\r';
    feedStr(&p, s, &nrec, &nerr);
    check(nrec == 1, "CR 也能断行");
  }

  {
    printf("[12] 超长行\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    std::string s = "$REC," + std::string(80, '9') + "\n";
    feedStr(&p, s, &nrec, &nerr);
    check(p.bad == 1, "超长行计坏帧一次");
  }

  {
    printf("[13] 记录本身标 bad 的仍要计入\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, runN(1), &nrec, &nerr);                       // 先对齐 i=0
    feedStr(&p, rec(1, 1, 'S', 0, 1001, "bad"), &nrec, &nerr);
    check(nrec == 2 && p.got == 2, "bad 记录照常计入");
  }

  {
    printf("[14] 开轮残留（先来 i=600，再来 i=0）\n");
    RecParser p; rpInit(&p);
    int nrec = 0, nerr = 0;
    feedStr(&p, rec(600, 600, 'F', 30, 600, "ok"), &nrec, &nerr);
    check(p.stale == 1 && p.got == 0, "残留不写位图、不计 got");
    check(nrec == 0, "残留不回 RP_REC（不落盘）");
    feedStr(&p, runN(5), &nrec, &nerr);
    feedStr(&p, mk("$RECDONE,5"), &nrec, &nerr);
    check(p.got == 5 && nrec == 5, "对齐后正常计入");
    check(rpComplete(&p) == 1, "整轮仍判完整");
    check(ackOf(&p, 1).find(",ok*") != std::string::npos, "ACK 回 ok");
  }

  printf("\n==== %d passed, %d failed ====\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
