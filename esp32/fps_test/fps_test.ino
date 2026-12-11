/*
 * fps_test.ino —— 最小连续取帧压测（只用来定位问题，不是比赛固件）
 *
 * 目的：把 zone2_nav 里连续取帧失败的原因隔离开。
 *       本次只保留摄像头 + 循环取帧，其余全部关掉。
 *
 * 六个开关：
 *   USE_UART1        往 GPIO43/44 开 UART1
 *   USE_LITTLEFS     挂载 LittleFS（会格式化分区）
 *   USE_RGBBUF       从 PSRAM 申请 640*480*3 缓冲并做一次解码
 *   USE_START_DELAY  上电先等 8 秒不调用 esp_camera_fb_get()，然后连续取帧
 *                    （对应 zone2_nav 的 START_DELAY_MS 倒计时）
 *   USE_UART_TX      每 100ms 真往 Serial1(GPIO43/44) 写一条 $CMD 帧
 *                    （对应 zone2_nav 的 sendCmd()）
 *   USE_QVGA         采集用 QVGA 而不是 VGA（zone2_nav 是 QVGA）
 *
 * 第 7 节定位法：USE_START_DELAY / USE_UART_TX 每次只开一个。
 *
 * 编译：fqbn 用 huge_app + CDCOnBoot=cdc（和 zone2_nav 一致）
 */

#include "esp_camera.h"
#include "esp_heap_caps.h"

#define USE_UART1        1
#define USE_LITTLEFS     1
#define USE_RGBBUF       1
#define USE_START_DELAY  0
#define USE_UART_TX      0
#define USE_QVGA         0
#define USE_WHEN_EMPTY   0

#define START_DELAY_MS   8000
#define TX_PERIOD_MS     100

#if USE_LITTLEFS
#include <LittleFS.h>
#endif
#if USE_RGBBUF
#include "img_converters.h"
#endif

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

#if USE_QVGA
#define FRAME_SIZE   FRAMESIZE_QVGA
#else
#define FRAME_SIZE   FRAMESIZE_VGA
#endif
#define JPEG_QUALITY 12
#if USE_WHEN_EMPTY
#define GRAB_MODE    CAMERA_GRAB_WHEN_EMPTY   // zone2_nav 现在的值
#else
#define GRAB_MODE    CAMERA_GRAB_LATEST       // fps_test 一直用的值
#endif

uint8_t *g_rgb = nullptr;

// 和 zone2_nav 的 sendCmd() 同一套帧格式：$CMD,<seq>,<cmd>,<arg>*XX\n
void sendCmd(int cmd, int arg) {
  char body[64];
  snprintf(body, sizeof(body), "$CMD,%u,%c,%d", (unsigned)(millis() & 0xFFFF),
           cmd == 3 ? 'S' : 'F', arg);
  uint8_t x = 0;
  for (char *p = body + 1; *p; ++p) x ^= (uint8_t)*p;      // $ 与 * 之间异或
  char line[80];
  snprintf(line, sizeof(line), "%s*%02X\n", body, x);
  Serial1.print(line);
}

void setup() {
  delay(1500);
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== fps_test 启动 ===");
  Serial.printf("[cfg] uart1=%d littlefs=%d rgbbuf=%d start_delay=%d uart_tx=%d qvga=%d when_empty=%d grab=%s\n",
                USE_UART1, USE_LITTLEFS, USE_RGBBUF, USE_START_DELAY, USE_UART_TX, USE_QVGA,
                USE_WHEN_EMPTY,
                GRAB_MODE == CAMERA_GRAB_LATEST ? "LATEST" : "WHEN_EMPTY");

#if USE_LITTLEFS
  Serial.printf("[fs] LittleFS begin -> %d\n", (int)LittleFS.begin(true));
#endif

  camera_config_t c;
  // 必须清零：jpeg_buffer_size / sccb_i2c_port 不初始化就是栈垃圾，
  // jpeg_buffer_size 非 0 会让驱动按垃圾尺寸申请帧缓冲 → FB-OVF 刷屏。
  // zone2_nav 的 FB-OVF bug 就是这个（实测垃圾值 43 字节）。
  memset(&c, 0, sizeof(c));
  c.sccb_i2c_port    = -1;
  c.jpeg_buffer_size = 0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_pwdn = CAM_PIN_PWDN; c.pin_reset = CAM_PIN_RESET; c.pin_xclk = CAM_PIN_XCLK;
  c.pin_sccb_sda = CAM_PIN_SIOD; c.pin_sccb_scl = CAM_PIN_SIOC;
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
  c.grab_mode    = GRAB_MODE;

  esp_err_t err = esp_camera_init(&c);
  Serial.printf("[cam] init -> 0x%x\n", (unsigned)err);
  if (err != ESP_OK) { Serial.println("[cam] init 失败，后续不再取帧"); return; }

  sensor_t *s = esp_camera_sensor_get();
  Serial.printf("[cam] PID=0x%02x framesize=%d\n", s->id.PID, (int)s->status.framesize);

#if USE_UART1
  Serial1.begin(115200, SERIAL_8N1, 44, 43);
  Serial.println("[uart] Serial1 @43/44 已开");
#endif

#if USE_RGBBUF
  g_rgb = (uint8_t *)heap_caps_malloc(
#if USE_QVGA
      320 * 240 * 3,
#else
      640 * 480 * 3,
#endif
      MALLOC_CAP_SPIRAM);
  Serial.printf("[mem] rgbbuf=%p heap=%u\n", g_rgb, (unsigned)esp_get_free_heap_size());
#endif

#if USE_UART_TX
  Serial.println("[tx] 已开：每 100ms 往 Serial1 写一条 $CMD 帧");
#endif

#if USE_START_DELAY
  // === 唯一变量：这 8 秒内一次都不调用 esp_camera_fb_get() ===
  Serial.printf("[delay] 开始 %d ms 空等，期间不调用 esp_camera_fb_get()\n", START_DELAY_MS);
  uint32_t d0 = millis();
  uint32_t tick = 0;
  while (millis() - d0 < START_DELAY_MS) {
    uint32_t el = millis() - d0;
    if (el / 1000 != tick) {
      tick = el / 1000;
      Serial.printf("[delay] %lu ms 仍在空等（未取帧）\n", (unsigned long)el);
    }
#if USE_UART_TX
    static uint32_t lastTx = 0;
    if (millis() - lastTx >= TX_PERIOD_MS) { lastTx = millis(); sendCmd(3, 0); }
#endif
    delay(10);
  }
  Serial.println("[delay] 空等结束，开始连续取帧");
#else
  // 第一帧（cam_probe 里这一步是成功的）
  camera_fb_t *fb = esp_camera_fb_get();
  Serial.printf("[cam] 首帧 -> %s  len=%u  %dx%d\n", fb ? "OK" : "NULL",
                fb ? (unsigned)fb->len : 0u, fb ? (int)fb->width : 0,
                fb ? (int)fb->height : 0);
  if (fb) esp_camera_fb_return(fb);
#endif
}

void loop() {
  static uint32_t frames = 0, nulls = 0, last = 0;
  static uint32_t totalFrames = 0, totalNulls = 0;
  uint32_t t0 = millis();

#if USE_UART_TX
  static uint32_t lastTx = 0;
  if (millis() - lastTx >= TX_PERIOD_MS) { lastTx = millis(); sendCmd(3, 0); }
#endif

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    nulls++; totalNulls++;
  } else {
    frames++; totalFrames++;
#if USE_RGBBUF
    if (g_rgb) fmt2rgb888(fb->buf, fb->len, fb->format, g_rgb);
#endif
    esp_camera_fb_return(fb);
  }

  uint32_t now = millis();
  if (now - last >= 2000) {
    float secs = (now - last) / 1000.0f;
    Serial.printf("[fps] 成功 %u  失败 %u  速率 %.1f fps  单次 %lu ms  heap=%u  (累计成功 %u 失败 %u)\n",
                  (unsigned)frames, (unsigned)nulls, frames / secs,
                  (unsigned long)(now - t0), (unsigned)esp_get_free_heap_size(),
                  (unsigned)totalFrames, (unsigned)totalNulls);
    last = now;
    frames = 0;
    nulls = 0;
  }
  delay(2);
}
