#ifndef SBUS_H
#define SBUS_H

#include <stdbool.h>
#include <stdint.h>

#define SBUS_CHANNEL_COUNT 16U
#define SBUS_FLAG_FRAME_LOST 0x04U
#define SBUS_FLAG_FAILSAFE   0x08U
#define SBUS_FLAG_HAS_FRAME  0x100U

typedef struct
{
  uint16_t channels[SBUS_CHANNEL_COUNT];
  uint32_t last_frame_ms;
  uint32_t frame_sequence;
  uint32_t flags;
} SBUS_State;

void SBUS_Init(void);
SBUS_State SBUS_GetState(void);

#endif
