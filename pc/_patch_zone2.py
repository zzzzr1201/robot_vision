"""一次性补丁脚本（2026-11 已执行完，仅留档）。

给 zone2_nav.ino 打四处补丁：QVGA 采集 / RGB 缓冲按 QVGA 申请 / 摄像头 init 重试 / 单帧解码耗时。
幂等说明：目标片段已经改过时，下面的 assert 会直接报错，不会把文件写坏。
"""
import pathlib

p = pathlib.Path(__file__).resolve().parents[1] / "esp32" / "zone2_nav" / "zone2_nav.ino"
s = p.read_text(encoding="utf-8")

# 1) 采集改回 QVGA（VGA JPEG 解码 300ms 会把取帧拖爆）
s = s.replace("#define FRAME_SIZE    FRAMESIZE_VGA", "#define FRAME_SIZE    FRAMESIZE_QVGA")

# 2) RGB 缓冲按 QVGA 申请（原来申请 921600 是按 640x480 算的）
old_buf = """  g_rgbBytes = (size_t)640 * 480 * 3;
  g_rgb = (uint8_t *)heap_caps_malloc(g_rgbBytes, MALLOC_CAP_SPIRAM);
  if (!g_rgb) {
    g_rgbBytes = (size_t)320 * 240 * 3;
    g_rgb = (uint8_t *)heap_caps_malloc(g_rgbBytes, MALLOC_CAP_SPIRAM);
  }"""
new_buf = """  // 缓冲尺寸必须和 FRAME_SIZE 一致：QVGA = 320*240*3 = 230400
  g_rgbBytes = (size_t)320 * 240 * 3;
  g_rgb = (uint8_t *)heap_caps_malloc(g_rgbBytes, MALLOC_CAP_SPIRAM);
  if (!g_rgb) {
    Serial.println("[mem] PSRAM 申请失败，改从内部 RAM 申请");
    g_rgb = (uint8_t *)malloc(g_rgbBytes);
  }
  if (!g_rgb) Serial.println("[mem] 致命：RGB 缓冲申请失败");"""
assert old_buf in s, "rgb buf block not found"
s = s.replace(old_buf, new_buf)

# 3) 摄像头初始化加重试（这块板子 PWDN/RESET 没接，卡住时只能重试）
old_init = "  g_camOk = cameraBegin();"
new_init = """  // 这块板子摄像头的 PWDN/RESET 都没接，失败时只能 deinit 后重试
  for (int attempt = 1; attempt <= 3 && !g_camOk; ++attempt) {
    g_camOk = cameraBegin();
    if (!g_camOk) {
      Serial.printf("[cam] 第 %d 次初始化失败，deinit 后重试\\n", attempt);
      esp_camera_deinit();
      delay(500);
    }
  }
  if (!g_camOk) Serial.println("[cam] 三次都失败：请拔插 USB 给摄像头断电后重来");"""
assert old_init in s, "cam init not found"
s = s.replace(old_init, new_init)

# 4) 记录单帧解码耗时，便于以后回归
s = s.replace("""  bool ok = fmt2rgb888(fb->buf, fb->len, fb->format, g_rgb);
  if (!ok) { esp_camera_fb_return(fb); delay(20); return; }""",
"""  uint32_t tDec0 = millis();
  bool ok = fmt2rgb888(fb->buf, fb->len, fb->format, g_rgb);
  uint32_t decodeMs = millis() - tDec0;
  if (!ok) { esp_camera_fb_return(fb); delay(20); return; }""")

s = s.replace("""    Serial.printf("[run] t=%5lu f=%3d n=%d c=%s e=%+.2f area=%.2f stop=%d heap=%u\\n",
                  (unsigned long)elapsed, g_frameSeq, n, cmdName(g_lastCmd),
                  d.e, d.areaRatio, stoppedOk ? 1 : 0,
                  (unsigned)esp_get_free_heap_size());""",
"""    Serial.printf("[run] t=%5lu f=%3d n=%d c=%s e=%+.2f area=%.2f stop=%d dec=%lums heap=%u\\n",
                  (unsigned long)elapsed, g_frameSeq, n, cmdName(g_lastCmd),
                  d.e, d.areaRatio, stoppedOk ? 1 : 0,
                  (unsigned long)decodeMs, (unsigned)esp_get_free_heap_size());""")

p.write_text(s, encoding="utf-8")
print("patched zone2_nav: QVGA + 230KB buf + init retry + decode timing")
