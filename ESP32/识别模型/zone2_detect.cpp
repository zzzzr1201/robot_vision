// zone2 识别模块：被 Evidence_Save.cpp 调用，自己不含 setup()/loop()
// 模型实测：输入 int8 [1,128,128,3]，输出 int8 [1,6,336]，6 行 = cx,cy,w,h,c0,c1
// 预处理/阈值对齐旧版实测参数：RGB565 大端、letterbox 灰边 114、蓝 0.35 / 红 0.45
#include <Arduino.h>
#include <string.h>
#include <math.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "img_converters.h"                    // fmt2jpg
#include <SD_MMC.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

extern const unsigned char zone2_model_tflite[];   // zone2_model_data.cpp

#define W 320
#define H 240
#define IN 128                                 // 模型输入边长
#define ANCHORS 336                            // 16×16 + 8×8 + 4×4
#define CH_BLUE 4                              // 输出第 4 行 = 类别 0（蓝）
#define CH_RED  5                              // 输出第 5 行 = 类别 1（红）
#define CONF_BLUE 0.35f                        // 旧版实测：蓝类 0.35
#define CONF_RED  0.45f                        // 旧版实测：红类 0.45
#define GRAY 114                               // ultralytics letterbox 灰边
#define ARENA (1024 * 1024)                    // 实测 330 KB
#define PAD ((IN - IN * H / W) / 2)            // letterbox 上下灰边 = 16
#define IMG "/z%05u.jpg"                       // 不能带 /sdcard 前缀

// 摄像头左右镜像修正
#define MIRROR_H 1
static tflite::MicroInterpreter* interp;
static uint32_t shotNo;

static camera_config_t cfg = {
  .pin_pwdn = -1, .pin_reset = -1, .pin_xclk = 15,
  .pin_sccb_sda = 4, .pin_sccb_scl = 5,
  .pin_d7 = 16, .pin_d6 = 17, .pin_d5 = 18, .pin_d4 = 12,
  .pin_d3 = 10, .pin_d2 = 8, .pin_d1 = 9, .pin_d0 = 11,
  .pin_vsync = 6, .pin_href = 7, .pin_pclk = 13,
  .xclk_freq_hz = 20000000,
  .ledc_timer = LEDC_TIMER_0, .ledc_channel = LEDC_CHANNEL_0,
  .pixel_format = PIXFORMAT_RGB565, .frame_size = FRAMESIZE_QVGA,
  .jpeg_quality = 12, .fb_count = 2, .fb_location = CAMERA_FB_IN_PSRAM,
  .grab_mode = CAMERA_GRAB_LATEST,
};

struct Box { int x0, y0, x1, y1; float conf; bool ok; };
static Box g_blue, g_red;                      // 最近一次推理的两类结果

// 把一帧 RGB565（大端存放）按 letterbox 写进模型输入张量
static void fillInput(const camera_fb_t* fb) {
  TfLiteTensor* in = interp->input(0);
  const int zp = in->params.zero_point;
  const float k = (1.f / 255.f) / in->params.scale;
  auto Q = [&](int v) { return (int8_t)constrain((int)lrintf(v * k) + zp, -128, 127); };
  int8_t* d = in->data.int8;
  const int sh = IN * H / W;
  const int8_t G = Q(GRAY);
  for (int i = 0; i < IN * IN; i++) d[3 * i] = d[3 * i + 1] = d[3 * i + 2] = G;
  const uint8_t* px = (const uint8_t*)fb->buf;
  for (int y = 0; y < sh; y++) {
    const int sy0 = y * H / sh, sy1 = (y + 1) * H / sh;
    int8_t* o = d + ((y + PAD) * IN) * 3;
    for (int x = 0; x < IN; x++) {
      const int sx0 = x * W / IN, sx1 = (x + 1) * W / IN;
      int R = 0, G = 0, B = 0, n = 0;
      for (int yy = sy0; yy < sy1; yy++) {
        const uint8_t* srow = px + (size_t)yy * W * 2;
        for (int xx = sx0; xx < sx1; xx++) {
          const uint8_t* p = srow + (size_t)xx * 2;
          uint16_t v = (uint16_t)((p[0] << 8) | p[1]);     // 大端
          R += (v >> 11) & 31; G += (v >> 5) & 63; B += v & 31; n++;
        }
      }
      const int r = (R * 255 / n / 31), g = (G * 255 / n / 63), b = (B * 255 / n / 31);
      o[3 * x]     = Q(r);
      o[3 * x + 1] = Q(g);
      o[3 * x + 2] = Q(b);
    }
  }
}

// 一个类别的最高分 anchor → 映射回 320×240（横向 ×2.5；纵向先减灰边再 ×2.5）
static void find(const int8_t* o, int row, const TfLiteTensor* t, float thr, Box& b) {
  int best = 0;
  int8_t bestq = -128;
  for (int i = 0; i < ANCHORS; i++)
    if (o[row * ANCHORS + i] > bestq) { bestq = o[row * ANCHORS + i]; best = i; }
  const float s = t->params.scale;
  const int zp = t->params.zero_point;
  b.conf = (bestq - zp) * s;
  b.ok = b.conf >= thr;
  float cx = (o[best] - zp) * s,              cy = (o[ANCHORS + best] - zp) * s;
  float bw = (o[2 * ANCHORS + best] - zp) * s, bh = (o[3 * ANCHORS + best] - zp) * s;
  b.x0 = (int)((cx - bw / 2) * W);
  b.x1 = (int)((cx + bw / 2) * W);
  b.y0 = (int)(((cy - bh / 2) * IN - PAD) * (float)H / (IN - 2 * PAD));
  b.y1 = (int)(((cy + bh / 2) * IN - PAD) * (float)H / (IN - 2 * PAD));
}

// 帧缓冲 RGB565 是大端存放：写像素时必须按字节写高字节在前，
// 直接写 uint16_t* 会被 fmt2jpg 的大端解析读成错颜色（蓝框变绿）。
static void putpx(uint8_t* p, int x, int y, uint16_t c) {
  if ((unsigned)x >= W || (unsigned)y >= H) return;
  uint8_t* q = p + ((size_t)y * W + x) * 2;
  q[0] = (uint8_t)(c >> 8);
  q[1] = (uint8_t)(c & 0xFF);
}

static void rect(uint8_t* p, const Box& b, uint16_t c) {
  int x0 = b.x0 < 0 ? 0 : b.x0, y0 = b.y0 < 0 ? 0 : b.y0;
  int x1 = b.x1 > W - 1 ? W - 1 : b.x1, y1 = b.y1 > H - 1 ? H - 1 : b.y1;
  for (int x = x0; x <= x1; x++) { putpx(p, x, y0, c); putpx(p, x, y1, c); }
  for (int y = y0; y <= y1; y++) { putpx(p, x0, y, c); putpx(p, x1, y, c); }
}

// 5×7 点阵字模，行内 bit4~bit0 从左到右
static const uint8_t* glyph(char c) {
  static const uint8_t sp[7] = {0,0,0,0,0,0,0};
  static const uint8_t dot[7] = {0,0,0,0,0,0x0C,0x0C};
  static const uint8_t d0[7] = {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
  static const uint8_t d1[7] = {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
  static const uint8_t d2[7] = {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F};
  static const uint8_t d3[7] = {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E};
  static const uint8_t d4[7] = {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
  static const uint8_t d5[7] = {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
  static const uint8_t d6[7] = {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
  static const uint8_t d7[7] = {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
  static const uint8_t d8[7] = {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
  static const uint8_t d9[7] = {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
  static const uint8_t cB[7] = {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
  static const uint8_t cL[7] = {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
  static const uint8_t cU[7] = {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
  static const uint8_t cE[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
  static const uint8_t cR[7] = {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
  static const uint8_t cD[7] = {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E};
  switch (c) {
    case '0': return d0; case '1': return d1; case '2': return d2;
    case '3': return d3; case '4': return d4; case '5': return d5;
    case '6': return d6; case '7': return d7; case '8': return d8;
    case '9': return d9; case '.': return dot; case 'B': return cB;
    case 'L': return cL; case 'U': return cU; case 'E': return cE;
    case 'R': return cR; case 'D': return cD;
    default: return sp;
  }
}

static void text(uint8_t* p, int x, int y, const char* s, uint16_t fg, uint16_t bg) {
  const int sc = 2, cw = 6 * sc, gh = 7 * sc, n = (int)strlen(s);
  for (int yy = y - 1; yy <= y + gh; yy++)
    for (int xx = x - 1; xx <= x + n * cw; xx++) putpx(p, xx, yy, bg);
  for (int i = 0; i < n; i++) {
    const uint8_t* g = glyph(s[i]);
    for (int r = 0; r < 7; r++)
      for (int col = 0; col < 5; col++)
        if (g[r] & (0x10 >> col))
          for (int dy = 0; dy < sc; dy++)
            for (int dx = 0; dx < sc; dx++)
              putpx(p, x + i * cw + col * sc + dx, y + r * sc + dy, fg);
  }
}

static void label(uint8_t* p, const Box& b, const char* name, uint16_t c) {
  char s[16];
  snprintf(s, sizeof s, "%s %.2f", name, b.conf);
  int tw = (int)strlen(s) * 12;
  int x = b.x0;
  if (x + tw > W - 1) x = W - 1 - tw;
  if (x < 0) x = 0;
  int y = b.y0 - 16;
  if (y < 0) y = b.y0 + 2;
  if (y + 14 > H - 1) y = H - 15;
  text(p, x, y, s, c, 0x0000);
}

void zone2_init() {
  esp_camera_init(&cfg);

  sensor_t* s = esp_camera_sensor_get();
  s->set_hmirror(s, MIRROR_H);             // 左右镜像修正（见文件头 MIRROR_H 说明）

  static tflite::MicroMutableOpResolver<17> resolver;
  resolver.AddConv2D();                 resolver.AddDepthwiseConv2D();
  resolver.AddAdd();                    resolver.AddMul();
  resolver.AddSub();                    resolver.AddLogistic();
  resolver.AddSoftmax();                resolver.AddMaxPool2D();
  resolver.AddReshape();                resolver.AddConcatenation();
  resolver.AddStridedSlice();           resolver.AddPad();
  resolver.AddTranspose();              resolver.AddBatchMatMul();
  resolver.AddResizeNearestNeighbor();  resolver.AddQuantize();
  resolver.AddSplit();
  uint8_t* arena = (uint8_t*)heap_caps_malloc(ARENA, MALLOC_CAP_SPIRAM);
  interp = new tflite::MicroInterpreter(tflite::GetModel(zone2_model_tflite), resolver, arena, ARENA);
  interp->AllocateTensors();
}

// 拍一张、推理、画框、存盘，返回蓝框中心 x（-1 = 没看到蓝区）
int zone2_run() {
  camera_fb_t* fb = esp_camera_fb_get();

  fillInput(fb);
  interp->Invoke();

  const TfLiteTensor* out = interp->output(0);
  find(out->data.int8, CH_BLUE, out, CONF_BLUE, g_blue);
  find(out->data.int8, CH_RED, out, CONF_RED, g_red);

  uint8_t* img = (uint8_t*)fb->buf;
  if (g_blue.ok) { rect(img, g_blue, 0x001F); label(img, g_blue, "BLUE", 0x001F); }  // 蓝框 + 标签
  if (g_red.ok)  { rect(img, g_red, 0xF800);  label(img, g_red, "RED", 0xF800); }   // 红框 + 标签

  uint8_t* jpg = nullptr;
  size_t jlen = 0;
  fmt2jpg(fb->buf, fb->len, W, H, PIXFORMAT_RGB565, 80, &jpg, &jlen);
  esp_camera_fb_return(fb);

  char path[32];
  snprintf(path, sizeof path, IMG, shotNo++);
  File f = SD_MMC.open(path, FILE_WRITE);
  f.write(jpg, jlen);
  f.close();
  free(jpg);

  return g_blue.ok ? (g_blue.x0 + g_blue.x1) / 2 : -1;
}

// 把一类结果格式化成一整行：类别由调用方标注，这里给位置和置信度
static void fmt(const Box& b, char* buf, int n) {
  if (!b.ok) { snprintf(buf, n, "ok=0 cx=-1 cy=-1 w=-1 h=-1 conf=%.3f", b.conf); return; }
  snprintf(buf, n, "ok=1 cx=%d cy=%d w=%d h=%d conf=%.3f",
           (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, b.x1 - b.x0, b.y1 - b.y0, b.conf);
}

void zone2_line_blue(char* buf, int n) { fmt(g_blue, buf, n); }
void zone2_line_red(char* buf, int n)  { fmt(g_red,  buf, n); }
