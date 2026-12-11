/*
 * sd_probe.ino —— SD 卡引脚与可用性探针（只用来找接线，不是比赛固件）
 *
 * 目的：这块 ESP32-S3-CAM 的 microSD 到底接在哪几个 GPIO 上，不知道。
 *       依次试几组候选，打印卡型/容量/写入读取结果。
 *
 * 重要：只用 1 线模式。4 线模式的 D3 = GPIO43，会抢走给 STM32 的串口 TX。
 */

#include "SD_MMC.h"
#include "FS.h"

struct Cand { const char *name; int clk, cmd, d0; };

/* 候选顺序：先按同源板（摄像头引脚与 Freenove 一致）最可能的接法 */
static const Cand CANDS[] = {
  {"A: CLK=39 CMD=38 D0=40", 39, 38, 40},
  {"B: CLK=38 CMD=39 D0=40", 38, 39, 40},
  {"C: CLK=39 CMD=38 D0=41", 39, 38, 41},
  {"D: CLK=36 CMD=35 D0=37", 36, 35, 37},
};
static const int NCAND = sizeof(CANDS) / sizeof(CANDS[0]);

void tryCard(int i) {
  const Cand &c = CANDS[i];
  Serial.printf("\n--- 试 %s ---\n", c.name);

  SD_MMC.end();
  delay(200);
  bool ok = SD_MMC.setPins(c.clk, c.cmd, c.d0);
  if (!ok) { Serial.println("  setPins 返回 false（这组引脚不可用）"); return; }
  ok = SD_MMC.begin("/sdcard", true);      /* true = 1-bit 模式 */
  if (!ok) { Serial.println("  begin 失败（无卡 / 卡未 FAT32 / 引脚不对）"); return; }

  uint8_t t = SD_MMC.cardType();
  const char *tn = (t == CARD_NONE) ? "NONE" : (t == CARD_MMC) ? "MMC"
                 : (t == CARD_SD) ? "SDSC" : (t == CARD_SDHC) ? "SDHC" : "UNKNOWN";
  Serial.printf("  ✓ 挂载成功  cardType=%s  size=%llu MB  used=%llu KB\n",
                tn, SD_MMC.cardSize() / (1024ULL * 1024ULL),
                SD_MMC.usedBytes() / 1024ULL);

  /* 写入测试 */
  SD_MMC.mkdir("/zone2test");
  File f = SD_MMC.open("/zone2test/hello.txt", FILE_WRITE);
  if (!f) { Serial.println("  ✗ 打不开写入文件"); return; }
  const char *msg = "sd ok 0123456789";
  size_t w = f.write((const uint8_t *)msg, strlen(msg));
  f.close();
  Serial.printf("  写入 %u 字节\n", (unsigned)w);

  File r = SD_MMC.open("/zone2test/hello.txt", FILE_READ);
  if (!r) { Serial.println("  ✗ 打不开读取文件"); return; }
  char buf[64] = {0};
  size_t n = r.read((uint8_t *)buf, sizeof(buf) - 1);
  r.close();
  Serial.printf("  读回 %u 字节: \"%s\"\n", (unsigned)n, buf);
  Serial.println(strcmp(buf, msg) == 0 ? "  ✓ 读写一致，SD 可用" : "  ✗ 内容不一致");

  /* 顺便测一下写速度（16KB） */
  File s = SD_MMC.open("/zone2test/speed.bin", FILE_WRITE);
  if (s) {
    static uint8_t blk[4096];
    memset(blk, 0xA5, sizeof(blk));
    uint32_t t0 = millis();
    for (int k = 0; k < 4; k++) s.write(blk, sizeof(blk));
    s.close();
    uint32_t dt = millis() - t0;
    Serial.printf("  写 16KB 用时 %u ms（%.0f KB/s）\n", (unsigned)dt, dt ? 16.0f * 1000 / dt : 0.0f);
  }
  SD_MMC.end();
}

void setup() {
  delay(1500);
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== sd_probe 启动（1 线模式，避免占 GPIO43）===");
  Serial.printf("[sys] psram=%d  heap=%u\n", (int)psramFound(), (unsigned)esp_get_free_heap_size());
  for (int i = 0; i < NCAND; i++) tryCard(i);
  Serial.println("\n=== 探针结束，全部候选试完 ===");
}

void loop() { delay(1000); }
