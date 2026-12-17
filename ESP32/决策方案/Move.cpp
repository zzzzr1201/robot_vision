// 决策：蓝区在左还是右->往左走还是往右走
// 输入是 zone2_run() 返回的蓝框中心 x（320 宽的坐标系；-1 表示没看到蓝区）
#define MID 160

const char* move_side(int x) {
  if (x < 0) return "None";
  return x < MID ? "Blue_L" : "Blue_R";
}
