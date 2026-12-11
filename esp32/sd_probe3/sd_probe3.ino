/*
 * sd_probe3.ino —— SD 引脚探针（只读，绝不格式化）
 *
 * 和 sd_probe2 的区别：**不格式化、不写文件**。卡里放着 zone2/model.tflite（新模型），
 * 任何 format 都可能把它清掉，所以这里只做：
 *   setPins -> begin(1bit, no-format, 20MHz) -> 打 cardType/cardSize -> end()
 *
 * 线索：别人的固件在这块板子上 47 ms 就挂上了（SDHC 15 GB），我们的默认引脚挂不上，
 * 所以先把"哪组引脚能看见卡"扫出来。
 */

#include "SD_MMC.h"
#include "FS.h"

struct Cand { const char *name; int clk, cmd, d0; };

static const Cand CANDS[] = {
  {"A 39/38/40 (SoC 默认)", 39, 38, 40},
  {"B 38/39/40",            38, 39, 40},
  {"C 39/38/41",            39, 38, 41},
  {"D 36/35/37",            36, 35, 37},
  {"E 14/15/2 ",            14, 15,  2},
  {"F 43/44/42",            43, 44, 42},
  {"G 40/39/38",            40, 39, 38},
};
static const int NCAND = sizeof(CANDS) / sizeof(CANDS[0]);

static const char *typeName(uint8_t t) {
  switch (t) {
    case CARD_NONE: return "NONE";
    case CARD_MMC:  return "MMC";
    case CARD_SD:   return "SDSC";
    case CARD_SDHC: return "SDHC";
    default:        return "UNK";
  }
}

void setup() {
  delay(800);
  Serial.begin(115200);
  delay(400);
  Serial.println("\n=== sd_probe3：只读扫引脚（不格式化）===");

  for (int i = 0; i < NCAND; ++i) {
    SD_MMC.end();
    delay(80);
    bool pinOk = SD_MMC.setPins(CANDS[i].clk, CANDS[i].cmd, CANDS[i].d0);
    bool ok = pinOk && SD_MMC.begin("/sdcard", true, false, 20000);
    uint8_t t = SD_MMC.cardType();
    Serial.printf("[%s] setPins=%d begin=%d cardType=%s size=%llu MB\n",
                  CANDS[i].name, (int)pinOk, (int)ok, typeName(t),
                  (unsigned long long)(SD_MMC.cardSize() / (1024ULL * 1024ULL)));
    if (ok && t != CARD_NONE) {
      File f = SD_MMC.open("/zone2/model.tflite", FILE_READ);
      Serial.printf("  -> /zone2/model.tflite %s  %u B\n",
                    f ? "FOUND" : "missing", f ? (unsigned)f.size() : 0u);
      if (f) f.close();
    }
    SD_MMC.end();
  }
  Serial.println("=== 扫描结束 ===");
}

void loop() { delay(1000); }
