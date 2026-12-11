// psram_bench.ino —— 只测内存带宽，不初始化摄像头、不碰电机
// 目的：判断 19.4 MB/s 是 PSRAM 配置问题，还是摄像头 DMA 抢占导致的
// loop 里每 2 秒重复打印，避免串口晚连丢掉 setup 阶段的结果
#include "Arduino.h"
#include "esp_heap_caps.h"

static uint8_t *g_pa = nullptr;
static uint8_t *g_pb = nullptr;

static void bench_memcpy(const char *tag, uint8_t *dst, const uint8_t *src,
                         size_t len, int reps) {
  memcpy(dst, src, len);                 // 预热
  uint32_t t0 = micros();
  for (int i = 0; i < reps; ++i) memcpy(dst, src, len);
  uint32_t us = micros() - t0;
  float mb = (float)len * reps / 1048576.0f;
  Serial.printf("##%s %.2f MB in %u us -> %.1f MB/s\n", tag, mb, (unsigned)us,
                us ? (mb * 1e6f / us) : 0.0f);
}

static void bench_small(const char *tag, const uint8_t *src, size_t len,
                        int steps) {
  volatile uint32_t s = 0;
  uint32_t t0 = micros();
  for (int i = 0; i < steps; ++i) {
    const uint8_t *p = src + (size_t)((i * 128) % (len - 128));
    s += p[0] + p[32] + p[64] + p[96];
  }
  uint32_t us = micros() - t0;
  float mb = (float)steps * 128 / 1048576.0f;
  Serial.printf("##%s %d 次 128B 跨步读 %.2f MB -> %.1f MB/s (sum=%u)\n",
                tag, steps, mb, us ? (mb * 1e6f / us) : 0.0f, (unsigned)s);
}

void setup() {
  Serial.begin(115200);
  delay(1200);
  Serial.println();
  Serial.printf("##CPU %u MHz  flash %u MB  psram %u bytes\n",
                (unsigned)ESP.getCpuFreqMHz(), (unsigned)(ESP.getFlashChipSize() >> 20),
                (unsigned)ESP.getPsramSize());

  g_pa = (uint8_t *)heap_caps_malloc(1 << 20, MALLOC_CAP_SPIRAM);
  g_pb = (uint8_t *)heap_caps_malloc(1 << 20, MALLOC_CAP_SPIRAM);
  Serial.printf("##alloc psram=%d/%d  free_heap=%u\n", g_pa != nullptr,
                g_pb != nullptr, (unsigned)ESP.getFreeHeap());

  if (g_pa && g_pb) memset(g_pa, 0x3C, 1 << 20);
  Serial.println("##READY");
}

void loop() {
  delay(2000);
  if (g_pa && g_pb) {
    bench_memcpy("PSRAM memcpy 1MB x5", g_pb, g_pa, 1 << 20, 5);
    bench_small("PSRAM small", g_pa, 1 << 20, 40000);
  }
}
