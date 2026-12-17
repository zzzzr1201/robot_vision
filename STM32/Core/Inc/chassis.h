#ifndef CHASSIS_H
#define CHASSIS_H

#include <stdint.h>

#define CHASSIS_AXIS_MAX 100

/* Body-relative axes in +/-CHASSIS_AXIS_MAX, with a mode-specific duty limit. */
void Chassis_Drive(int16_t forward, int16_t left, int16_t right_turn,
                   uint8_t max_duty_percent, uint32_t now);
void Chassis_Stop(uint32_t now);

#endif
