#include "chassis.h"
#include "motor.h"

void Chassis_Drive(int16_t forward, int16_t left, int16_t right_turn,
                   uint8_t max_duty_percent, uint32_t now)
{
  /* X roller layout, with forward, left and clockwise turn positive. */
  /* 先算每只轮的前滚或后滚。电机接线造成的方向差异由驱动层处理。 */
  const int32_t wheel[MOTOR_COUNT] =
  {
    [MOTOR_WHEEL_LEFT_FRONT - 1U] = (int32_t)forward - left + right_turn,
    [MOTOR_WHEEL_LEFT_REAR - 1U] = (int32_t)forward + left + right_turn,
    [MOTOR_WHEEL_RIGHT_FRONT - 1U] = (int32_t)forward + left - right_turn,
    [MOTOR_WHEEL_RIGHT_REAR - 1U] = (int32_t)forward - left - right_turn
  };

  /* Keep the stick's amplitude until a wheel would exceed the mode limit. */
  int32_t peak = CHASSIS_AXIS_MAX;
  for (uint32_t i = 0U; i < MOTOR_COUNT; ++i)
  {
    const int32_t magnitude = wheel[i] < 0 ? -wheel[i] : wheel[i];
    if (magnitude > peak)
    {
      peak = magnitude;
    }
  }

  /* 四轮用同一个分母缩放，保持混控比例；当前手动模式限幅为 40%。 */
  const int32_t duty_limit = max_duty_percent > 100U ? 100 : max_duty_percent;
  for (uint32_t i = 0U; i < MOTOR_COUNT; ++i)
  {
    Motor_SetWheelPercent(i + 1U, wheel[i] * duty_limit / peak, now);
  }
}

void Chassis_Stop(uint32_t now)
{
  Motor_Stop(now);
}
