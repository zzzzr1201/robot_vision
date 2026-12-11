/*
 * robot_cam.ino —— ESP32-S3-CAM + OV3660 视觉采集端
 *
 * 流程：开热点 → 采集 JPEG → 发给电脑 → 收回识别结果 → 转给决策层（串口）
 *
 * 传输模式（改下面 VISION_MODE）：
 *     MODE_TCP —— ESP 当 TCP 服务端 :8888，电脑主动连（推荐，不用配防火墙）
 *     MODE_UDP —— ESP 向电脑 :9998 发分片，从本机 :9999 收回包（延迟更低）
 *
 * 依赖库：esp32-camera（Arduino 库管理器里搜 "esp32-camera" 装 Espressif 官方版）
 * 开发板：ESP32S3 Dev Module，PSRAM: OPI PSRAM，Flash 16MB，分区默认
 */

#include <WiFi.h>
#include <WiFiUdp.h>
#include "esp_camera.h"
#include "esp_timer.h"

// =====================================================================
// 1. 要改的地方
// =====================================================================

#define VISION_MODE_MODE_TCP 0
#define VISION_MODE_MODE_UDP 1
#define VISION_MODE VISION_MODE_MODE_TCP     // ← 切换传输方式

#define AP_SSID "ROBOT-VISION"
#define AP_PASS "robot1234"

#define PC_IP   "192.168.4.2"                // UDP 模式下电脑的地址（DHCP 一般固定给它）
#define TCP_PORT 8888
#define UDP_PC_PORT 9998
#define UDP_LOCAL_PORT 9999

#define FRAME_SIZE FRAMESIZE_VGA             // 640x480；想更清楚改 FRAMESIZE_SVGA（800x600，帧率减半）
#define JPEG_QUALITY 12                      // 0~63，越小越清晰越大
#define TARGET_FPS 12

// ---- 摄像头引脚：默认 Freenove ESP32-S3-WROOM CAM ----
// 如果你的板子是别的型号（Waveshare / 自制底板），只改这一段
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

// =====================================================================
// 2. 协议常量（必须和 pc/transport.py 保持一致）
// =====================================================================
#define UDP_MAGIC 0x5256
#define UDP_CHUNK 1400
#define UDP_HDR 16
#define UDP_PAYLOAD (UDP_CHUNK - UDP_HDR)

typedef struct __attribute__((packed)) {
  uint16_t magic;
  uint16_t frame_id;
  uint8_t  chunk_i;
  uint8_t  chunk_n;
  uint16_t payload_len;
  uint32_t ts_ms;
  uint32_t total_len;
} udp_header_t;

// =====================================================================
// 3. 全局状态
// =====================================================================
WiFiServer tcpServer(TCP_PORT);
WiFiClient tcpClient;
WiFiUDP udp;
IPAddress pcIP;

uint16_t g_frameId = 0;
uint32_t g_frames = 0, g_chunks = 0, g_replied = 0;
int64_t  g_lastStatsMs = 0;

// 最新识别结果（决策层可直接读这些变量）
struct Block { int16_t x, y; uint8_t conf; };
Block  g_blocks[8];
uint8_t g_blockCount = 0;
uint16_t g_lastFrame = 0;
int32_t  g_lastMs = 0;
uint32_t g_lastResultMs = 0;

// =====================================================================
// 4. 摄像头
// =====================================================================
bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_pwdn     = CAM_PIN_PWDN;
  config.pin_reset    = CAM_PIN_RESET;
  config.pin_xclk     = CAM_PIN_XCLK;
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  config.pin_sccb_sda = CAM_PIN_SIOD;      // 3.x 改了字段名
  config.pin_sccb_scl = CAM_PIN_SIOC;
#else
  config.pin_sscb_sda = CAM_PIN_SIOD;
  config.pin_sscb_scl = CAM_PIN_SIOC;
#endif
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
  config.frame_size   = FRAME_SIZE;
  config.jpeg_quality = JPEG_QUALITY;
  config.fb_count     = 2;

  if (psramFound()) {
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode   = CAMERA_GRAB_LATEST;   // 总是拿最新一帧，不排队
  } else {
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
    config.frame_size  = FRAMESIZE_QVGA;       // 没 PSRAM 只能降分辨率
    config.fb_count    = 1;
    Serial.println("[cam] 警告：没检测到 PSRAM，降到 QVGA");
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[cam] 初始化失败 0x%x，检查引脚/供电/排线\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  Serial.printf("[cam] 传感器 PID=0x%02x，framesize=%d（8=VGA 640x480）\n",
                s->id.PID, int(s->status.framesize));
  // OV3660 默认偏暗/偏色时可以在这里调：
  // s->set_brightness(s, 1); s->set_contrast(s, 1); s->set_saturation(s, 0);
  // s->set_whitebal(s, 1); s->set_awb_gain(s, 1); s->set_exposure_ctrl(s, 1);
  return true;
}

// =====================================================================
// 5. 结果解析：$RV,<frame>,<n>,<x>,<y>,<c>,...*<xor>
// =====================================================================
void parseReply(const char *line) {
  if (line[0] != '$') return;

  const char *star = strchr(line, '*');
  int bodyLen = star ? int(star - line) : int(strlen(line));

  // 校验：$ 与 * 之间所有字符异或
  if (star) {
    uint8_t cs = 0;
    for (int i = 1; i < bodyLen; i++) cs ^= uint8_t(line[i]);
    uint8_t want = (uint8_t)strtoul(star + 1, nullptr, 16);
    if (cs != want) {
      Serial.printf("[warn] 校验失败: %s\n", line);
    }
  }

  unsigned fid = 0, n = 0;
  int consumed = 0;
  if (sscanf(line, "$RV,%u,%u%n", &fid, &n, &consumed) < 2) return;
  if (n > 8) n = 8;

  const char *p = line + consumed;
  for (unsigned i = 0; i < n; i++) {
    unsigned x = 0, y = 0, c = 0;
    int used = 0;
    if (sscanf(p, ",%u,%u,%u%n", &x, &y, &c, &used) != 3) break;
    g_blocks[i].x = int16_t(x);
    g_blocks[i].y = int16_t(y);
    g_blocks[i].conf = uint8_t(c);
    p += used;
  }
  g_blockCount = uint8_t(n);
  g_lastFrame = uint16_t(fid);
  g_lastResultMs = millis();
}

// 一行接入串口缓冲，攒够一行再解析
void feedReplyBytes(const char *data, size_t len) {
  static char buf[256];
  static size_t used = 0;
  for (size_t i = 0; i < len; i++) {
    char ch = data[i];
    if (ch == '\n' || ch == '\r') {
      if (used > 0) {
        buf[used] = 0;
        parseReply(buf);
        used = 0;
      }
    } else if (used < sizeof(buf) - 1) {
      buf[used++] = ch;
    } else {
      used = 0;      // 超长行，丢弃
    }
  }
}

// =====================================================================
// 6. TCP 模式
// =====================================================================
void setupTcp() {
  tcpServer.begin();
  Serial.printf("[net] TCP 服务端端口 %d，等待电脑连接 ...\n", TCP_PORT);
}

void loopTcp() {
  if (!tcpClient || !tcpClient.connected()) {
    tcpClient = tcpServer.available();
    if (tcpClient) {
      tcpClient.setNoDelay(true);
      Serial.printf("[net] 电脑已连接 %s\n", tcpClient.remoteIP().toString().c_str());
    }
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[cam] 取帧失败");
    return;
  }

  if (tcpClient && tcpClient.connected()) {
    uint8_t hdr[8];
    uint32_t len = fb->len;
    uint32_t ts = millis();
    memcpy(hdr, &len, 4);
    memcpy(hdr + 4, &ts, 4);
    tcpClient.write(hdr, 8);
    tcpClient.write(fb->buf, fb->len);
    g_frames++;

    // 收结果（非阻塞，read 只取当前可读的字节）
    uint8_t tmp[128];
    while (tcpClient.available()) {
      size_t n = tcpClient.read(tmp, sizeof(tmp));
      if (n == 0) break;
      feedReplyBytes((const char *)tmp, n);
      g_replied++;
    }
  } else {
    g_frames++;
  }

  esp_camera_fb_return(fb);
}

// =====================================================================
// 7. UDP 模式
// =====================================================================
void setupUdp() {
  udp.begin(UDP_LOCAL_PORT);
  pcIP.fromString(PC_IP);
  Serial.printf("[net] UDP 本地 %d → 电脑 %s:%d\n", UDP_LOCAL_PORT, PC_IP, UDP_PC_PORT);
}

void sendUdpChunk(uint8_t idx, uint8_t chunkN, const uint8_t *ptr, uint16_t plen,
                  uint32_t ts, uint32_t totalLen) {
  udp_header_t h;
  h.magic = UDP_MAGIC;
  h.frame_id = g_frameId;
  h.chunk_i = idx;
  h.chunk_n = chunkN;
  h.payload_len = plen;
  h.ts_ms = ts;
  h.total_len = totalLen;

  // 每片必须单独成一个 UDP 包：beginPacket → 写头 → 写数据 → endPacket
  udp.beginPacket(pcIP, UDP_PC_PORT);
  udp.write((const uint8_t *)&h, UDP_HDR);
  udp.write(ptr, plen);
  udp.endPacket();
  g_chunks++;
}

void loopUdp() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return;

  uint8_t *data = fb->buf;
  size_t total = fb->len;
  uint32_t ts = millis();
  uint8_t dataN = uint8_t((total + UDP_PAYLOAD - 1) / UDP_PAYLOAD);
  uint8_t chunkN = dataN + 1;               // 最后一片是异或校验片

  // 数据片
  for (uint8_t i = 0; i < dataN; i++) {
    size_t off = i * UDP_PAYLOAD;
    size_t plen = min((size_t)UDP_PAYLOAD, total - off);
    sendUdpChunk(i, chunkN, data + off, uint16_t(plen), ts, uint32_t(total));
  }

  // 校验片：所有数据片按 1384 字节补零后逐字节异或，丢任意 1 片都能补回来
  uint8_t parity[UDP_PAYLOAD];
  memset(parity, 0, UDP_PAYLOAD);
  for (uint8_t i = 0; i < dataN; i++) {
    size_t off = i * UDP_PAYLOAD;
    size_t plen = min((size_t)UDP_PAYLOAD, total - off);
    const uint8_t *p = data + off;
    for (size_t j = 0; j < plen; j++) parity[j] ^= p[j];
  }
  sendUdpChunk(dataN, chunkN, parity, UDP_PAYLOAD, ts, uint32_t(total));

  // 收结果
  int sz = udp.parsePacket();
  if (sz > 0) {
    char buf[256];
    int n = udp.read(buf, sizeof(buf) - 1);
    if (n > 0) {
      buf[n] = 0;
      feedReplyBytes(buf, size_t(n));
      g_replied++;
    }
  }
  g_frameId++;
  g_frames++;

  esp_camera_fb_return(fb);
}

// =====================================================================
// 8. 主流程
// =====================================================================
void printStats() {
  int64_t now = millis();
  if (now - g_lastStatsMs < 2000) return;
  g_lastStatsMs = now;

  float fps = g_frames / 2.0f;
  g_frames = 0;
  g_chunks = 0;
  Serial.printf("[stat] %.1f fps  结果帧 %u  木块 %u  ", fps, g_lastFrame, g_blockCount);
  for (uint8_t i = 0; i < g_blockCount; i++) {
    Serial.printf("(%d,%d,%u) ", g_blocks[i].x, g_blocks[i].y, g_blocks[i].conf);
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== robot_cam 启动 ===");

  if (!initCamera()) {
    Serial.println("[fatal] 摄像头初始化失败，重启");
    delay(2000);
    ESP.restart();
  }

  WiFi.mode(WIFI_AP);
  bool ok = WiFi.softAP(AP_SSID, AP_PASS);
  Serial.printf("[net] 热点 %s %s  IP=%s\n",
                AP_SSID, ok ? "已开启" : "开启失败",
                WiFi.softAPIP().toString().c_str());
  Serial.printf("[net] 电脑请连这个 Wi-Fi，地址应为 %s\n", PC_IP);

#if VISION_MODE == VISION_MODE_MODE_TCP
  setupTcp();
#else
  setupUdp();
#endif
  g_lastStatsMs = millis();
}

void loop() {
#if VISION_MODE == VISION_MODE_MODE_TCP
  loopTcp();
#else
  loopUdp();
#endif
  printStats();

  // 简单限速：TARGET_FPS
  static uint32_t last = 0;
  uint32_t minMs = 1000 / TARGET_FPS;
  uint32_t dt = millis() - last;
  if (dt < minMs) delay(minMs - dt);
  last = millis();
}
