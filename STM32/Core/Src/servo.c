#include "servo.h"
#include "tim.h"

void Servo_Init(void)
{
  Servo_Stop();
  HAL_TIM_PWM_Start(&htim1, TIM_CHANNEL_1);
}

void Servo_Stop(void)
{
  __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_1, SERVO_STOP_PULSE_US);
}

void Servo_SetPulseUs(uint16_t pulse_us)
{
  if (pulse_us < SERVO_FULL_CCW_PULSE_US)
  {
    pulse_us = SERVO_FULL_CCW_PULSE_US;
  }
  else if (pulse_us > SERVO_FULL_CW_PULSE_US)
  {
    pulse_us = SERVO_FULL_CW_PULSE_US;
  }

  __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_1, pulse_us);
}

void Servo_SetClockwisePercent(uint8_t percent)
{
  uint32_t pulse_us;

  if (percent > 100U)
  {
    percent = 100U;
  }

  pulse_us = SERVO_STOP_PULSE_US
           + ((SERVO_FULL_CW_PULSE_US - SERVO_STOP_PULSE_US) * percent) / 100U;
  Servo_SetPulseUs((uint16_t)pulse_us);
}

void Servo_SetCounterClockwisePercent(uint8_t percent)
{
  uint32_t pulse_us;

  if (percent > 100U)
  {
    percent = 100U;
  }

  pulse_us = SERVO_STOP_PULSE_US
           - ((SERVO_STOP_PULSE_US - SERVO_FULL_CCW_PULSE_US) * percent) / 100U;
  Servo_SetPulseUs((uint16_t)pulse_us);
}
