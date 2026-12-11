// live_cam.ino —— 只为看实时画面：摄像头 + USB CDC 推流
// 不初始化 UART1、不发任何电机指令、不跑决策。
// 帧协议（PC 端 tools/live_grab.py 解析）：
//   ##F <len>\n  + <JPEG 原始字节>  + \n##E <seq>\n
#include "esp_camera.h"
#include "Arduino.h"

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

#define FRAME_SIZE    FRAMESIZE_QVGA
#define JPEG_QUALITY  12

bool camInit() {
  camera_config_t c;
  // 必须清零：jpeg_buffer_size / sccb_i2c_port 不清零会拿栈垃圾当帧缓冲尺寸 → FB-OVF
  memset(&c, 0, sizeof(c));
  c.sccb_i2c_port    = -1;
  c.jpeg_buffer_size = 0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_pwdn     = CAM_PIN_PWDN;
  c.pin_reset    = CAM_PIN_RESET;
  c.pin_xclk     = CAM_PIN_XCLK;
  c.pin_sccb_sda = CAM_PIN_SIOD;
  c.pin_sccb_scl = CAM_PIN_SIOC;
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
  c.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("[cam] init fail 0x%x\n", (unsigned)err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  s->set_hmirror(s, 0);   // 实测本板不镜像
  s->set_vflip(s, 1);     // 实测画面上下颠倒，需要翻转
  Serial.printf("[cam] PID=0x%02x framesize=%d\n", s->id.PID, (int)s->status.framesize);
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(1200);
  if (camInit()) Serial.println("##READY");
  else           Serial.println("##CAMFAIL");
}

void loop() {
  static uint32_t seq = 0;
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { delay(30); return; }
  Serial.printf("##F %u\n", (unsigned)fb->len);
  Serial.write(fb->buf, fb->len);
  Serial.write('\n');
  Serial.printf("##E %u\n", ++seq);
  esp_camera_fb_return(fb);
}
