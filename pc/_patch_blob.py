"""一次性补丁脚本（2026-11 已执行完，仅留档）：给 zone2_color.ino 换成"最大连通块"检测。

三步：加 PSRAM 掩码/队列缓冲 → 插 largestBlob()（BFS 洪水填充）→ 把原来的全局包围盒换成最大连通块。
幂等说明：目标片段已经改过时 assert 会报错，不会重复插入。
"""
import pathlib

p = pathlib.Path(__file__).resolve().parents[1] / "esp32" / "zone2_color" / "zone2_color.ino"
s = p.read_text(encoding="utf-8")

# 1) 加掩码与队列缓冲（PSRAM）
if "g_mask" not in s:
    s = s.replace(
        "uint8_t *g_rgb = nullptr;",
        "uint8_t *g_rgb = nullptr;\nuint8_t *g_mask = nullptr;   /* 0=非蓝 1=蓝未访问 2=已访问 */\nuint32_t *g_q = nullptr;    /* BFS 队列 */", 1)

# 2) 加连通域函数
anchor = "void drawRect("
func = '''/* 最大连通块：BFS 洪水填充，返回面积最大的那块 */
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

'''
assert anchor in s
s = s.replace(anchor, func + anchor, 1)

# 3) 替换检测段：先建掩码，再取最大连通块
old = """  long n = 0, sx = 0, sy = 0;
  int x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (int y = 0; y < H; y++) {
    const uint8_t *row = g_rgb + (size_t)y * W * 3;
    for (int x = 0; x < W; x++) {
      int r = row[x * 3], g = row[x * 3 + 1], b = row[x * 3 + 2];
      if (b > r + BLUE_MARGIN && b > BLUE_MIN) {
        n++; sx += x; sy += y;
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
  }
  float ratio = (float)n / (float)(W * H);
  const char *side = "none"; float e = 0.0f;
  if (n > 0) {
    float cx = (float)(sx / n);
    e = (cx - W * 0.5f) / (W * 0.5f);
    side = (e < -0.20f) ? "L" : (e > 0.20f) ? "R" : "CENTER";
  }
  bool big = (ratio >= RATIO_MIN);
  Serial.printf("[det] f=%d px=%ld ratio=%.3f e=%+.2f side=%s big=%s\\n",
                g_frame, n, ratio, e, side, big ? "YES" : "no");

  if (big && g_frame % 10 == 0 && n > 0) {
    drawRect(g_rgb, x0, y0, x1, y1, 0, 255, 0);
    saveBoxed();
  }"""
new = """  /* 建掩码 */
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
  Serial.printf("[det] f=%d raw=%ld blob=%d ratio=%.3f e=%+.2f side=%s bbox=(%d,%d)-(%d,%d) big=%s\\n",
                g_frame, total, bl.area, ratio, e, side, bl.x0, bl.y0, bl.x1, bl.y1, big ? "YES" : "no");

  if (big && g_frame % 10 == 0) {
    drawRect(g_rgb, bl.x0, bl.y0, bl.x1, bl.y1, 0, 255, 0);
    saveBoxed();
  }"""
assert old in s, "detect block not found"
s = s.replace(old, new, 1)

# 4) 分配掩码与队列
s = s.replace(
    'g_rgb = (uint8_t *)heap_caps_malloc(RGB_BYTES, MALLOC_CAP_SPIRAM);',
    'g_rgb = (uint8_t *)heap_caps_malloc(RGB_BYTES, MALLOC_CAP_SPIRAM);\n  g_mask = (uint8_t *)heap_caps_malloc((size_t)W * H, MALLOC_CAP_SPIRAM);\n  g_q = (uint32_t *)heap_caps_malloc((size_t)W * H * 4, MALLOC_CAP_SPIRAM);\n  Serial.printf("[mem] mask=%p q=%p\\n", g_mask, g_q);', 1)

p.write_text(s, encoding="utf-8")
print("patch ok: 最大连通块")
