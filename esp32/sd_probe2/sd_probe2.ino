/*
 * sd_probe2.ino —— SD 卡探针 v2：带"挂载失败就格式化"（卡是新卡，允许格式化）
 *
 * 逻辑：对每组候选引脚
 *   1) 先 setPins 看返回值
 *   2) begin(1-bit, 不格式化)  -> 成功就报告
 *   3) 失败则 begin(1-bit, 格式化) -> 成功说明只是格式问题（exFAT/FAT 未格式化）
 *   4) 还失败再看 4 线模式是否至少能"检测到卡"（用来判断引脚对不对）
 */

#include "SD_MMC.h"
#include "FS.h"

struct Cand { const char *name; int clk, cmd, d0, d1, d2, d3; };

static const Cand CANDS[] = {
  {"A 39/38/40", 39, 38, 40, 41, 42, 43},
  {"B 38/39/40", 38, 39, 40, 41, 42, 43},
  {"C 39/38/41", 39, 38, 41, 42, 43, 44},
  {"D 36/35/37", 36, 35, 37, 38, 39, 40},
  {"E 14/15/2 ", 14, 15, 2, 3, 4, 5},
};
static const int NCAND = sizeof(CANDS) / sizeof(CANDS[0]);

bool report(const char *tag) {
  uint8_t t = SD_MMC.cardType();
  const char *tn = (t == CARD_NONE) ? "NONE" : (t == CARD_MMC) ? "MMC"
                 : (t == CARD_SD) ? "SDSC" : (t == CARD_SDHC) ? "SDHC" : "UNK";
  Serial.printf("  [%s] cardType=%s size=%llu MB\n", tag, tn,
                SD_MMC.cardSize() / (1024ULL * 1024ULL));
  return t != CARD_NONE;
}

void doWriteTest() {
  SD_MMC.mkdir("/zone2test");
  File f = SD_MMC.open("/zone2test/hello.txt", FILE_WRITE);
  if (!f) { Serial.println("  ✗ 写文件失败"); return; }
  const char *msg = "sd ok 0123456789";
  size_t w = f.write((const uint8_t *)msg, strlen(msg));
  f.close();
  File r = SD_MMC.open("/zone2test/hello.txt", FILE_READ);
  char buf[64] = {0};
  size_t n = r ? r.read((uint8_t *)buf, sizeof(buf) - 1) : 0;
  if (r) r.close();
  Serial.printf("  写入 %u 字节 / 读回 %u 字节: \"%s\"  %s\n",
                (unsigned)w, (unsigned)n, buf,
                (n == w && strcmp(buf, msg) == 0) ? "✓ 读写一致" : "✗ 不一致");
  File s = SD_MMC.open("/zone2test/speed.bin", FILE_WRITE);
  if (s) {
    static uint8_t blk[4096];
    memset(blk, 0xA5, sizeof(blk));
    uint32_t t0 = millis();
    for (int k = 0; k < 8; k++) s.write(blk, sizeof(blk));
    s.close();
    uint32_t dt = millis() - t0;
    Serial.printf("  写 32KB 用时 %u ms（%.0f KB/s）\n", (unsigned)dt, dt ? 32768.0f / dt : 0.0f);
  }
}

void setup() {
  delay(1500);
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== sd_probe2（允许格式化，新卡）===");
  for (int i = 0; i < NCAND; i++) {
    const Cand &c = CANDS[i];
    Serial.printf("\n--- %s ---\n", c.name);

    SD_MMC.end();
    delay(150);
    bool pinsOk = SD_MMC.setPins(c.clk, c.cmd, c.d0);
    Serial.printf("  setPins(1bit c=%d cmd=%d d0=%d) -> %s\n",
                  c.clk, c.cmd, c.d0, pinsOk ? "true" : "false");
    if (!pinsOk) continue;

    /* 1) 不格式化 */
    if (SD_MMC.begin("/sdcard", true, false)) {
      Serial.println("  ✓ 挂载成功（未格式化）");
      if (report("ok")) { doWriteTest(); SD_MMC.end(); return; }
    } else {
      Serial.println("  不格式化失败 -> 试格式化 ...");
      SD_MMC.end(); delay(150);
      SD_MMC.setPins(c.clk, c.cmd, c.d0);
      if (SD_MMC.begin("/sdcard", true, true)) {
        Serial.println("  ✓✓ 格式化后挂载成功（原来卡不是 FAT32）");
        if (report("fmt")) { doWriteTest(); SD_MMC.end(); return; }
      } else {
        Serial.println("  格式化也失败");
      }
    }

    /* 2) 用 4 线试一下，只为判断"引脚对不对"（能检测到卡就说明引脚对） */
    SD_MMC.end(); delay(150);
    SD_MMC.setPins(c.clk, c.cmd, c.d0, c.d1, c.d2, c.d3);
    SD_MMC.begin("/sdcard", false, false);
    if (report("4bit") ) Serial.println("  ↑ 4 线能检测到卡：引脚正确，仅 1 线/格式问题");
    SD_MMC.end();
  }
  Serial.println("\n=== 所有候选失败：SD 未接在这些引脚上 ===");
}

void loop() { delay(1000); }
