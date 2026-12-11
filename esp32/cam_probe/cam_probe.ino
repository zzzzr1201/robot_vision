/*
 * cam_probe.ino —— 摄像头/PSRAM 探针（只用来定位硬件问题，不参与比赛）
 *
 * 目的：把开机过程、PSRAM、摄像头的真实返回值打到串口，
 *       而不是像 robot_cam.ino 那样失败就重启（重启后什么都看不见）。
 *
 * 用法：
 *   arduino-cli compile --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=huge_app,CDCOnBoot=cdc" esp32\cam_probe
 *   arduino-cli upload  --fqbn "...同上" -p COMx esp32\cam_probe
 *
 * 依赖：esp32-camera 由 arduino-esp32 核心自带，不用单独装库
 */

#include "esp_camera.h"
#include "esp_heap_caps.h"

// 引脚：和 robot_cam.ino 完全一致（Freenove ESP32-S3-WROOM CAM 接法）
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

unsigned long lastBeat = 0;
bool camOk = false;
esp_err_t camErr = ESP_OK;
int camPid = -1;

void beat() {
  Serial.printf("[beat] t=%lu ms  heap=%u  psram_found=%d  psram_size=%u  cam=%s pid=%d err=0x%x\n",
                (unsigned long)millis(),
                (unsigned)esp_get_free_heap_size(),
                (int)psramFound(),
                (unsigned)ESP.getPsramSize(),
                camOk ? "OK" : "FAIL", camPid, (unsigned)camErr);
}

void setup() {
  // 先等一会儿，让电脑把串口打开（HWCDC 没连着主机时输出会丢）
  delay(2500);
  Serial.begin(115200);
  delay(300);

  Serial.println();
  Serial.println("=== cam_probe 启动 ===");
  Serial.printf("[sys] chip=%s  rev=%d  cores=%d  flash=%u MB\n",
                ESP.getChipModel(), (int)ESP.getChipRevision(),
                (int)ESP.getChipCores(), (unsigned)(ESP.getFlashChipSize() / (1024 * 1024)));
  Serial.printf("[sys] cpu=%u MHz  heap=%u  psram_found=%d  psram_size=%u\n",
                (unsigned)getCpuFrequencyMhz(),
                (unsigned)esp_get_free_heap_size(),
                (int)psramFound(), (unsigned)ESP.getPsramSize());
  Serial.printf("[sys] psram_total=%u free=%u\n",
                (unsigned)ESP.getPsramSize(), (unsigned)ESP.getFreePsram());

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_pwdn     = CAM_PIN_PWDN;
  config.pin_reset    = CAM_PIN_RESET;
  config.pin_xclk     = CAM_PIN_XCLK;
  config.pin_sccb_sda = CAM_PIN_SIOD;
  config.pin_sccb_scl = CAM_PIN_SIOC;
  config.pin_d7       = CAM_PIN_D7;
  config.pin_d6       = CAM_PIN_D6;
  config.pin_d5       = CAM_PIN_D5;
  config.pin_d4       = CAM_PIN_D4;
  config.pin_d3       = CAM_PIN_D3;
  config.pin_d2       = CAM_PIN_D2;
  config.pin_d1       = CAM_PIN_D1;
  config.pin_d0       = CAM_PIN_D0;
  config.pin_vsync    = CAM_PIN_VSYNC;
  config.pin_href     = CAM_PIN_HREF;
  config.pin_pclk     = CAM_PIN_PCLK;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_VGA;
  config.jpeg_quality = 12;
  config.fb_count     = 2;
  config.fb_location  = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode    = CAMERA_GRAB_LATEST;

  Serial.println("[cam] 调 esp_camera_init ...");
  camErr = esp_camera_init(&config);
  Serial.printf("[cam] esp_camera_init 返回 0x%x (%s)\n", (unsigned)camErr,
                camErr == ESP_OK ? "OK" : "失败");
  if (camErr == ESP_OK) {
    camOk = true;
    sensor_t *s = esp_camera_sensor_get();
    camPid = s->id.PID;
    Serial.printf("[cam] 传感器 PID=0x%02x  framesize=%d\n", camPid, (int)s->status.framesize);
    // 实测一帧，确认真的能出图
    unsigned long t0 = millis();
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) {
      Serial.printf("[cam] 取帧成功：%u 字节，%dx%d，耗时 %lu ms\n",
                    (unsigned)fb->len, (int)fb->width, (int)fb->height,
                    (unsigned long)(millis() - t0));
      esp_camera_fb_return(fb);
    } else {
      Serial.println("[cam] 取帧返回 NULL");
    }
  } else {
    Serial.println("[cam] 失败码对照：0x105=引脚/无应答  0x103=不支持  "
                   "0x100=参数错");
  }
  Serial.println("=== 初始化结束，下面每 2 秒心跳 ===");
}

void loop() {
  if (millis() - lastBeat >= 2000) {
    lastBeat = millis();
    beat();
  }
  delay(50);
}
