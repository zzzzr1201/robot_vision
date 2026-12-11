/*
 * snap.ino —— 拍一张照片通过串口送回电脑（只为看画面，不是比赛固件）
 *
 * 用法：刷进去后，电脑端读串口，按 SNAP/HEX/ENDSNAP 三段解析并还原成 jpg。
 *       每 6 秒拍一张，方便电脑晚连上也能抓到。
 *
 * 编译：
 *   arduino-cli compile --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=huge_app,CDCOnBoot=cdc" esp32\snap
 */

#include "esp_camera.h"
#include "esp_heap_caps.h"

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

#define FRAME_SIZE_USE FRAMESIZE_QVGA   /* 320x240 */
#define JPEG_Q         10

bool camBegin() {
  camera_config_t c;
  memset(&c, 0, sizeof(c));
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
  c.frame_size   = FRAME_SIZE_USE;
  c.jpeg_quality = JPEG_Q;
  c.fb_count     = 2;
  c.fb_location  = CAMERA_FB_IN_PSRAM;
  c.grab_mode    = CAMERA_GRAB_LATEST;
  /* 这两行是之前踩过的坑：栈垃圾会让 JPEG 帧缓冲只有几十字节 */
  c.sccb_i2c_port    = -1;
  c.jpeg_buffer_size = 0;

  esp_err_t err = esp_camera_init(&c);
  Serial.printf("[snap] camera_init -> 0x%x\n", (unsigned)err);
  if (err != ESP_OK) return false;
  sensor_t *s = esp_camera_sensor_get();
  Serial.printf("[snap] PID=0x%02x framesize=%d psram=%d\n",
                s->id.PID, (int)s->status.framesize, (int)psramFound());
  return true;
}

void setup() {
  delay(1500);
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== snap 启动 ===");
  if (!camBegin()) { Serial.println("[snap] 摄像头初始化失败"); }
}

void loop() {
  static uint32_t n = 0;
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[snap] 取帧失败");
    Serial.println("ENDSNAP");
    delay(2000);
    return;
  }
  n++;
  Serial.printf("SNAP %u %u %u\n", (unsigned)fb->len, (unsigned)fb->width, (unsigned)fb->height);
  /* 96 字节一行，行间稍等，避免 USB-CDC 丢字节 */
  for (size_t off = 0; off < fb->len; off += 96) {
    size_t m = (fb->len - off < 96) ? (fb->len - off) : 96;
    Serial.print("HEX ");
    for (size_t i = 0; i < m; i++) Serial.printf("%02x", fb->buf[off + i]);
    Serial.print("\n");
    delay(2);
  }
  Serial.println("ENDSNAP");
  esp_camera_fb_return(fb);
  Serial.printf("[snap] 第 %u 张已发完\n", (unsigned)n);
  delay(4000);
}
