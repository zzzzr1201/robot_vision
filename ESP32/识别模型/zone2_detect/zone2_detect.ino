// 英文 sketch 名（arduino-cli 的 elf2image 步骤处理不了中文文件名）。
// Arduino 只编译 sketch 目录内的文件，所以把上游两个 .cpp 一起 include 进来。
// 顺序重要：zone2_detect.cpp 定义 zone2_init / zone2_run，Evidence_Save.cpp 用它们。
#include "../zone2_detect.cpp"
#include "../zone2_model_data.cpp"
#include "../../决策方案/Move.cpp"
#include "../../上位机和下位机通信/Evidence_Save.cpp"
