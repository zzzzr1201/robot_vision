/*
 * zone2_color.ino —— 颜色判蓝 + SD 存储（图片/日志都写 SD，旧文件先迁移）
 *
 * SD 实测引脚：CLK=39 CMD=38 D0=40（1 线模式；4 线的 D3=GPIO43 会抢串口 TX）
 * 串口命令： d = 列 SD 上 /color 的文件；p <path> = 把文件按 HEX 行吐出来
 */

#include "esp_camera.h"
#include "img_converters.h"
#include "esp_heap_caps.h"
#include <LittleFS.h>
#include "SD_MMC.h"

#define CAM_PIN_PWDN -1
#define CAM_PIN_RESET -1
#define CAM_PIN_XCLK 15
#define CAM_PIN_SIOD 4
#define CAM_PIN_SIOC 5
#define CAM_PIN_D7 16
#define CAM_PIN_D6 17
#define CAM_PIN_D5 18
#define CAM_PIN_D4 12
#define CAM_PIN_D3 10
#define CAM_PIN_D2 8
#define CAM_PIN_D1 9
#define CAM_PIN_D0 11
#define CAM_PIN_VSYNC 6
#define CAM_PIN_HREF 7
#define CAM_PIN_PCLK 13

#define W 320
#define H 240
#define RGB_BYTES (W * H * 3)
#define BLUE_MARGIN 25
#define BLUE_MIN 45
#define RATIO_MIN 0.04f

uint8_t *g_rgb = nullptr;
uint8_t *g_mask = nullptr;   /* 0=非蓝 1=蓝未访问 2=已访问 */
uint32_t *g_q = nullptr;    /* BFS 队列 */
bool g_sdOk = false;
int  g_frame = 0;
struct Blob;   /* 前置声明：Arduino 自动插的原型要用到它 */

bool camBegin() {
  camera_config_t c;
  memset(&c, 0, sizeof(c));
  c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
  c.pin_pwdn = CAM_PIN_PWDN; c.pin_reset = CAM_PIN_RESET; c.pin_xclk = CAM_PIN_XCLK;
  c.pin_sccb_sda = CAM_PIN_SIOD; c.pin_sccb_scl = CAM_PIN_SIOC;
  c.pin_d7 = CAM_PIN_D7; c.pin_d6 = CAM_PIN_D6; c.pin_d5 = CAM_PIN_D5;
  c.pin_d4 = CAM_PIN_D4; c.pin_d3 = CAM_PIN_D3; c.pin_d2 = CAM_PIN_D2;
  c.pin_d1 = CAM_PIN_D1; c.pin_d0 = CAM_PIN_D0;
  c.pin_vsync = CAM_PIN_VSYNC; c.pin_href = CAM_PIN_HREF; c.pin_pclk = CAM_PIN_PCLK;
  c.xclk_freq_hz = 20000000; c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_QVGA; c.jpeg_quality = 12;
  c.fb_count = 2; c.fb_location = CAMERA_FB_IN_PSRAM; c.grab_mode = CAMERA_GRAB_LATEST;
  c.sccb_i2c_port = -1; c.jpeg_buffer_size = 0;
  esp_err_t e = esp_camera_init(&c);
  Serial.printf("[cam] init 0x%x\n", (unsigned)e);
  if (e != ESP_OK) return false;
  sensor_t *s = esp_camera_sensor_get();
  /* 已用规则图对照确认：本板画面左右镜像，必须翻转，否则 L/R 全反 */
  s->set_hmirror(s, 1);
  s->set_vflip(s, 0);
  Serial.printf("[cam] PID=0x%02x hmirror=1\n", s->id.PID);
  return true;
}

/* 统一存储抽象：优先 SD，退回 LittleFS */
FS *stor() { return g_sdOk ? (FS *)&SD_MMC : (FS *)&LittleFS; }

/* 把内部 flash 里已有的证据搬到 SD，搬完删除释放空间 */
void migrateToSD() {
  if (!g_sdOk) return;
  const char *dirs[] = {"/frames", "/logs", "/color"};
  int moved = 0, failed = 0;
  for (int d = 0; d < 3; d++) {
    File dir = LittleFS.open(dirs[d]);
    if (!dir || !dir.isDirectory()) continue;
    SD_MMC.mkdir(dirs[d]);
    for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
      String name = f.name();
      if (!name.startsWith("/")) name = String(dirs[d]) + "/" + name;
      size_t sz = f.size(), total = 0;
      File out = SD_MMC.open(name.c_str(), FILE_WRITE);
      if (out) {
        uint8_t buf[512];
        while (f.available()) {
          size_t n = f.read(buf, sizeof(buf));
          if (!n) break;
          out.write(buf, n); total += n;
        }
        out.close();
        if (total == sz) { moved++; LittleFS.remove(name.c_str()); } else failed++;
      } else failed++;
      f.close();
    }
  }
  Serial.printf("[mig] 移到 SD %d 个，失败 %d 个；LittleFS 已用 %u/%u\n",
                moved, failed, (unsigned)LittleFS.usedBytes(), (unsigned)LittleFS.totalBytes());
}

/* 最大连通块：BFS 洪水填充，返回面积最大的那块 */
struct Blob { int area, x0, y0, x1, y1; };
Blob largestBlob() {
  Blob best = {0, 0, 0, 0, 0};
  if (!g_mask || !g_q) return best;
  for (int i = 0; i < W * H; i++) if (g_mask[i]) g_mask[i] = 1;
  for (int i = 0; i < W * H; i++) {
    if (g_mask[i] != 1) continue;
    int head = 0, tail = 0;
    g_q[tail++] = (uint32_t)i;
    g_mask[i] = 2;
    int area = 0, x0 = W, y0 = H, x1 = -1, y1 = -1;
    while (head < tail) {
      uint32_t idx = g_q[head++];
      int x = idx % W, y = idx / W;
      area++;
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
      for (int k = 0; k < 4; k++) {
        int nx = x + dx[k], ny = y + dy[k];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        uint32_t ni = (uint32_t)ny * W + nx;
        if (g_mask[ni] == 1) { g_mask[ni] = 2; g_q[tail++] = ni; }
      }
    }
    if (area > best.area) { best.area = area; best.x0 = x0; best.y0 = y0; best.x1 = x1; best.y1 = y1; }
  }
  return best;
}

void drawRect(uint8_t *rgb, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b) {
  for (int t = 0; t < 3; t++) {
    for (int x = x0; x <= x1; x++) {
      int ys[2] = {y0 + t, y1 - t};
      for (int i = 0; i < 2; i++) { int y = ys[i];
        if (y < 0 || y >= H || x < 0 || x >= W) continue;
        uint8_t *p = rgb + ((size_t)y * W + x) * 3; p[0] = r; p[1] = g; p[2] = b; }
    }
    for (int y = y0; y <= y1; y++) {
      int xs[2] = {x0 + t, x1 - t};
      for (int i = 0; i < 2; i++) { int x = xs[i];
        if (x < 0 || x >= W || y < 0 || y >= H) continue;
        uint8_t *p = rgb + ((size_t)y * W + x) * 3; p[0] = r; p[1] = g; p[2] = b; }
    }
  }
}

void saveBoxed() {
  uint8_t *out = nullptr; size_t outLen = 0;
  if (!fmt2jpg(g_rgb, RGB_BYTES, W, H, PIXFORMAT_RGB888, 85, &out, &outLen)) return;
  char p[40]; snprintf(p, sizeof(p), "/color/c%05d.jpg", g_frame);
  File f = stor()->open(p, FILE_WRITE);
  if (f) { f.write(out, outLen); f.close();
    Serial.printf("[save] %s %u B -> %s\n", p, (unsigned)outLen, g_sdOk ? "SD" : "FLASH"); }
  else Serial.printf("[save] 写失败 %s\n", p);
  free(out);
}

void listFiles() {
  File dir = stor()->open("/color");
  if (dir && dir.isDirectory()) {
    for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
      Serial.printf("JPG %s %u\n", f.name(), (unsigned)f.size());
      f.close();
    }
  }
  Serial.println("ENDLIST");
}

void dumpFile(const char *p) {
  File f = stor()->open(p, FILE_READ);
  if (!f) { Serial.printf("[p] 打不开 %s\n", p); return; }
  Serial.printf("=== BEGIN %s (%u bytes) ===\n", p, (unsigned)f.size());
  uint8_t buf[96];
  while (f.available()) {
    size_t n = f.read(buf, sizeof(buf));
    if (!n) break;
    Serial.print("HEX ");
    for (size_t i = 0; i < n; i++) Serial.printf("%02x", buf[i]);
    Serial.print("\n");
  }
  Serial.printf("=== END %s ===\n", p);
  f.close();
}

void handleCmd() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.isEmpty()) return;
  if (line == "d" || line == "ls") listFiles();
  else if (line.startsWith("p ")) dumpFile(line.substring(2).c_str());
  else if (line == "s") Serial.printf("[stat] frame=%d sd=%d\n", g_frame, (int)g_sdOk);
}

void setup() {
  delay(1500);
  Serial.begin(115200); delay(300);
  Serial.println("\n=== zone2_color: 颜色判蓝 + SD 存储 ===");
  if (!camBegin()) { Serial.println("[cam] 初始化失败"); return; }
  g_rgb = (uint8_t *)heap_caps_malloc(RGB_BYTES, MALLOC_CAP_SPIRAM);
  g_mask = (uint8_t *)heap_caps_malloc((size_t)W * H, MALLOC_CAP_SPIRAM);
  g_q = (uint32_t *)heap_caps_malloc((size_t)W * H * 4, MALLOC_CAP_SPIRAM);
  Serial.printf("[mem] mask=%p q=%p\n", g_mask, g_q);
  Serial.printf("[mem] rgb=%p\n", g_rgb);

  if (LittleFS.begin(true)) Serial.printf("[fs] LittleFS %u/%u\n",
      (unsigned)LittleFS.usedBytes(), (unsigned)LittleFS.totalBytes());

  SD_MMC.end(); delay(100);
  SD_MMC.setPins(39, 38, 40);
  g_sdOk = SD_MMC.begin("/sdcard", true);
  Serial.printf("[sd] mount=%d size=%llu MB\n", (int)g_sdOk,
                g_sdOk ? SD_MMC.cardSize() / (1024ULL * 1024ULL) : 0ULL);
  if (g_sdOk) {
    SD_MMC.mkdir("/color"); SD_MMC.mkdir("/frames"); SD_MMC.mkdir("/logs");
    migrateToSD();
  } else Serial.println("[sd] 未挂载，退回内部 flash");
  Serial.println("[ctl] 命令: d=列文件  p <path>=取文件");
}

void loop() {
  handleCmd();
  if (!g_rgb) { delay(300); return; }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { delay(80); return; }
  if (!fmt2rgb888(fb->buf, fb->len, fb->format, g_rgb)) { esp_camera_fb_return(fb); delay(40); return; }
  g_frame++;

  /* 建掩码 */
  long total = 0;
  for (int y = 0; y < H; y++) {
    const uint8_t *row = g_rgb + (size_t)y * W * 3;
    uint8_t *m = g_mask + (size_t)y * W;
    for (int x = 0; x < W; x++) {
      int r = row[x * 3], g = row[x * 3 + 1], b = row[x * 3 + 2];
      if (b > r + BLUE_MARGIN && b > BLUE_MIN) { m[x] = 1; total++; } else m[x] = 0;
    }
  }
  /* 取最大连通块（不是全局包围盒，避免零散噪点把框撑大） */
  Blob bl = largestBlob();
  float ratio = (float)bl.area / (float)(W * H);
  const char *side = "none"; float e = 0.0f;
  if (bl.area > 0) {
    float cx = (bl.x0 + bl.x1) * 0.5f;
    e = (cx - W * 0.5f) / (W * 0.5f);
    side = (e < -0.20f) ? "L" : (e > 0.20f) ? "R" : "CENTER";
  }
  bool big = (ratio >= RATIO_MIN);
  Serial.printf("[det] f=%d raw=%ld blob=%d ratio=%.3f e=%+.2f side=%s bbox=(%d,%d)-(%d,%d) big=%s\n",
                g_frame, total, bl.area, ratio, e, side, bl.x0, bl.y0, bl.x1, bl.y1, big ? "YES" : "no");

  if (big && g_frame % 10 == 0) {
    drawRect(g_rgb, bl.x0, bl.y0, bl.x1, bl.y1, 0, 255, 0);
    saveBoxed();
  }
  esp_camera_fb_return(fb);
  delay(20);
}
