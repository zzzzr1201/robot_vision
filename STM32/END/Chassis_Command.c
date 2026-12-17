#include "Chassis_Command.h"

#include "chassis.h"
#include "control.h"

#include <stdbool.h>
#include <stdint.h>

#define END_UART_POLL_TIMEOUT_MS 1U
#define END_COMMAND_TIMEOUT_MS 300U
#define END_MOTION_DUTY_PERCENT 40U
#define END_HEARTBEAT_MS 250U
#define END_LINE_MAX 8U

typedef enum
{
  END_MOTION_STOP = 0,
  END_MOTION_LEFT,
  END_MOTION_RIGHT,
  END_MOTION_FORWARD
} END_Motion;

static UART_HandleTypeDef *s_uart;
static END_Motion s_motion;
static bool s_esp32_mode;
static uint32_t s_last_command_ms;
static uint32_t s_heartbeat_ms;
static bool s_heartbeat_paused;
static char s_line[END_LINE_MAX];
static uint8_t s_line_len;

static void END_Send(const uint8_t *data, uint16_t len)
{
  HAL_UART_Transmit(s_uart, data, len, 100U);
}

/* 动作状态变化时把运行日志发给 ESP32。 */
static void END_SetMotion(END_Motion motion)
{
  if (motion == s_motion)
  {
    return;
  }
  s_motion = motion;
  if (!s_esp32_mode)
  {
    return;
  }

  char name = 'S';
  if (motion == END_MOTION_LEFT)
  {
    name = 'L';
  }
  else if (motion == END_MOTION_RIGHT)
  {
    name = 'R';
  }
  else if (motion == END_MOTION_FORWARD)
  {
    name = 'F';
  }
  const uint8_t message[2] = {(uint8_t)name, (uint8_t)'\n'};
  END_Send(message, 2U);
}

static void END_HandleLine(uint32_t now)
{
  if ((s_line_len == 2U) && (s_line[0] == 'O') && (s_line[1] == 'K'))
  {
    if (s_heartbeat_paused)
    {
      s_heartbeat_paused = false;
      s_heartbeat_ms = now;
    }
    return;
  }

  if (!s_esp32_mode || (s_line_len != 1U))
  {
    return;
  }

  switch (s_line[0])
  {
    case 'L':
      s_last_command_ms = now;
      END_SetMotion(END_MOTION_LEFT);
      break;
    case 'R':
      s_last_command_ms = now;
      END_SetMotion(END_MOTION_RIGHT);
      break;
    case 'F':
      s_last_command_ms = now;
      END_SetMotion(END_MOTION_FORWARD);
      break;
    default:
      break;
  }
}

static void END_ProcessByte(uint8_t byte, uint32_t now)
{
  if (byte == (uint8_t)'\r')
  {
    return;
  }

  if (byte == (uint8_t)'\n')
  {
    if (s_line_len < END_LINE_MAX)
    {
      s_line[s_line_len] = '\0';
    }
    END_HandleLine(now);
    s_line_len = 0U;
    return;
  }

  if (s_line_len < (END_LINE_MAX - 1U))
  {
    s_line[s_line_len++] = (char)byte;
  }
  else
  {
    s_line_len = END_LINE_MAX;
  }
}

static void END_UpdateChassis(uint32_t now)
{
  if ((s_motion != END_MOTION_STOP) &&
      ((uint32_t)(now - s_last_command_ms) >= END_COMMAND_TIMEOUT_MS))
  {
    END_SetMotion(END_MOTION_STOP);
  }

  switch (s_motion)
  {
    case END_MOTION_LEFT:
      /* Chassis_Drive uses positive right_turn for clockwise rotation. */
      Chassis_Drive(0, 0, -CHASSIS_AXIS_MAX, END_MOTION_DUTY_PERCENT, now);
      break;
    case END_MOTION_RIGHT:
      Chassis_Drive(0, 0, CHASSIS_AXIS_MAX, END_MOTION_DUTY_PERCENT, now);
      break;
    case END_MOTION_FORWARD:
      Chassis_Drive(CHASSIS_AXIS_MAX, 0, 0, END_MOTION_DUTY_PERCENT, now);
      break;
    case END_MOTION_STOP:
    default:
      Chassis_Stop(now);
      break;
  }
}

static void END_SendHeartbeat(uint32_t now)
{
  static const uint8_t message[3] = {'h', 'i', '\n'};
  if (!s_heartbeat_paused &&
      ((uint32_t)(now - s_heartbeat_ms) >= END_HEARTBEAT_MS))
  {
    s_heartbeat_ms = now;
    END_Send(message, (uint16_t)sizeof(message));
  }
}

HAL_StatusTypeDef END_ChassisCommand_Init(UART_HandleTypeDef *uart)
{
  s_uart = uart;
  s_motion = END_MOTION_STOP;
  s_esp32_mode = Control_IsEsp32Mode();
  s_last_command_ms = HAL_GetTick();
  s_heartbeat_ms = s_last_command_ms;
  s_heartbeat_paused = false;
  s_line_len = 0U;
  Chassis_Stop(s_last_command_ms);

  return HAL_OK;
}

HAL_StatusTypeDef END_ChassisCommand_Poll(void)
{
  uint8_t byte;
  uint32_t now;
  HAL_StatusTypeDef status;

  status = HAL_UART_Receive(s_uart, &byte, 1U, END_UART_POLL_TIMEOUT_MS);
  now = HAL_GetTick();

  if (status == HAL_OK)
  {
    END_ProcessByte(byte, now);
  }
  else if (status != HAL_TIMEOUT)
  {
    return status;
  }

  const bool esp32_mode = Control_IsEsp32Mode();
  if (esp32_mode != s_esp32_mode)
  {
    s_esp32_mode = esp32_mode;
    s_motion = END_MOTION_STOP;
    s_line_len = 0U;
    Chassis_Stop(now);
  }

  if (s_esp32_mode)
  {
    END_UpdateChassis(now);
  }

  END_SendHeartbeat(now);
  return status;
}

/* KEY2（仅 ESP32 模式）：发 tp 并暂停心跳，收到 OK 后恢复。 */
void END_ChassisCommand_SendTp(void)
{
  static const uint8_t message[3] = {'t', 'p', '\n'};
  END_Send(message, (uint16_t)sizeof(message));
  s_heartbeat_paused = true;
}
