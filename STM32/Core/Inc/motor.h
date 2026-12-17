#ifndef MOTOR_H
#define MOTOR_H

#include <stdint.h>

#define MOTOR_COUNT 4U

/* IDs follow driver channels: right-front, right-rear, left-front, left-rear. */
enum
{
  MOTOR_WHEEL_RIGHT_FRONT = 1,
  MOTOR_WHEEL_RIGHT_REAR,
  MOTOR_WHEEL_LEFT_FRONT,
  MOTOR_WHEEL_LEFT_REAR
};

void Motor_EarlyStop(void);
void Motor_Init(void);
void Motor_Stop(uint32_t now);
void Motor_StopOne(uint32_t id, uint32_t now);

/* Positive duty rolls the wheel toward vehicle-forward travel after calibration.
 * Repeat with fresh commands to complete a reversal.
 */
void Motor_SetWheelPercent(uint32_t id, int32_t percent, uint32_t now);

#endif
