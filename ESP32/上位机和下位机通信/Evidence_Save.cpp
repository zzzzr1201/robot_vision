// 上下位机通信 + 拍照联动（脱机运行）：tp → 识别 → 就地发指令给下位机
#include <Arduino.h>
#include <SD_MMC.h>

// 由 zone2_detect.cpp / Move.cpp 提供；.ino 里按顺序 include，这里声明一次让本文件能独立分析
void zone2_init();
int zone2_run();
void zone2_line_blue(char* buf, int n);      // "ok=1 cx=.. cy=.. w=.. h=.. conf=.."
void zone2_line_red(char* buf, int n);
const char* move_side(int x);

File g_f;
File g_o;                                    // 出站日志（识别结果 + 发出的指令）
File g_h;                                    // 心跳日志

#define L_TIMES  45            // ← 你填：Blue_L 时 L 发几次
#define LF_TIMES 270            // ← 你填：之后 F 发几次
#define R_TIMES  45            // ← 你填：Blue_R 时 R 发几次
#define RF_TIMES 270            // ← 你填：之后 F 发几次
#define STEP_MS  7          // 每条间隔  ms

static uint32_t hb_count;
static uint32_t hb_last_ms;

// 发 n 条指令，每 STEP_MS 一条
static void send(char c, int n) {
  for (int i = 0; i < n; i++) {
    Serial1.write(c);
    Serial1.write('\n');
    g_o.printf("%lu %c\n", millis(), c);
    delay(STEP_MS);
  }
}

// 心跳合并成一条：时间戳取最后一条，次数累计
static void hb_flush() {
  if (!hb_count) return;
  g_h.printf("%lu hi*%lu\n", hb_last_ms, hb_count);
  g_h.flush();
  hb_count = 0;
}

static void handle_other(String s) {
  if (s == "hi") {
    hb_last_ms = millis();
    if (++hb_count >= 100) hb_flush();
  } else {
    hb_flush();
    g_f.println(s);                           // ② 存
    g_f.flush();                              //    flush 才是"存好"
  }
  Serial1.print("OK\r\n");                    // ③ 回
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(115200, SERIAL_8N1, 44, 43);   // RX=44, TX=43 → 下位机
  SD_MMC.setPins(39, 38, 40);
  SD_MMC.begin("/sdcard", true);
  zone2_init();
  g_f = SD_MMC.open("/rec.log", FILE_APPEND);   // 路径不带 /sdcard 前缀
  g_o = SD_MMC.open("/out.log", FILE_APPEND);
  g_h = SD_MMC.open("/hb.log", FILE_APPEND);
  hb_count = 0;
}

void loop() {
  if (Serial1.available()) {
    String s = Serial1.readStringUntil('\n');   // ① 收
    s.trim();
    if (s == "tp") {
      hb_flush();
      g_f.println(s);                           // 有效 tp 也存卡
      g_f.flush();
      const char* r = move_side(zone2_run());  // 拍图 → 推理 → 存图 → 判左右
      char lb[80], lr[80];
      zone2_line_blue(lb, sizeof lb);           // 两类的类别/位置/置信度
      zone2_line_red(lr, sizeof lr);
      Serial.printf("blue cls=0 %s\nred  cls=1 %s\n", lb, lr);
      g_o.printf("%lu blue cls=0 %s\n%lu red  cls=1 %s\n", millis(), lb, millis(), lr);
      Serial.println(r);                        // 决策结果
      g_o.printf("%lu %s\n", millis(), r);
      if (!strcmp(r, "Blue_L")) { send('L', L_TIMES); send('F', LF_TIMES); }
      if (!strcmp(r, "Blue_R")) { send('R', R_TIMES); send('F', RF_TIMES); }
      g_o.flush();                              // 整轮一次落盘
      Serial1.print("OK\r\n");                  // 整轮做完再回，STM32 收到后恢复心跳
      while (Serial1.available()) {
        String q = Serial1.readStringUntil('\n');
        q.trim();
        if (q != "tp") handle_other(q);
      }
    } else {
      handle_other(s);
    }
  }
  if (Serial.available()) {                     // PC 手动插指令（保留）
    String c = Serial.readStringUntil('\n');
    c.trim();
    Serial1.print(c);
    Serial1.print('\n');
  }
}
