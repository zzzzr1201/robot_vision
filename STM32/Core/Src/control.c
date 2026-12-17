#include "control.h"
#include "chassis.h"
#include "servo.h"

#include <math.h>
#include <stdbool.h>

#define CONTROL_SBUS_MIN        172U
#define CONTROL_SBUS_CENTER     992U
#define CONTROL_SBUS_MAX        1811U
#define CONTROL_SERVO_SBUS_CHANNEL       7U
#define CONTROL_SERVO_SWC_FORWARD_MAX    ((CONTROL_SBUS_MIN + CONTROL_SBUS_CENTER) / 2U)
#define CONTROL_SERVO_SWC_BACKWARD_MIN  ((CONTROL_SBUS_CENTER + CONTROL_SBUS_MAX) / 2U)
#define CONTROL_MODE_SBUS_CHANNEL        10U  /* SWF：低 = 遥控，高 = ESP32 */
#define CONTROL_KEY2_SBUS_CHANNEL        12U
#define CONTROL_KEY2_PRESSED             1024U
#define CONTROL_DEADZONE_RADIUS 0.10f /* Fraction of one-sided stick travel. */
#define CONTROL_CENTER_FRAMES   3U
#define CONTROL_TIMEOUT_MS      50U
#define CONTROL_SBUS_MAX_DUTY_PERCENT 40U

typedef struct
{
  uint8_t centered_frames;
  bool armed;
} Control_State;

typedef struct
{
  int16_t x;
  int16_t y;
} Control_Stick;

typedef struct
{
  bool esp32;
  bool candidate;
  uint8_t frames;
  bool key2_down;
  bool key2_event;
} Control_ModeState;

/* Keil Watch snapshot. The centered count is visible during receiver qualification. */
static volatile Control_State control_watch;
static Control_ModeState control_mode;
static uint32_t last_frame_sequence;

static float Control_NormalizeAxis(uint16_t channel)
{
  if (channel < CONTROL_SBUS_MIN)
  {
    channel = CONTROL_SBUS_MIN;
  }
  else if (channel > CONTROL_SBUS_MAX)
  {
    channel = CONTROL_SBUS_MAX;
  }

  const int32_t offset = (int32_t)channel - (int32_t)CONTROL_SBUS_CENTER;
  const int32_t travel = offset < 0 ?
                         (int32_t)CONTROL_SBUS_CENTER - (int32_t)CONTROL_SBUS_MIN :
                         (int32_t)CONTROL_SBUS_MAX - (int32_t)CONTROL_SBUS_CENTER;
  return (float)offset / (float)travel;
}

static Control_Stick Control_ReadStick(uint16_t axis_x, uint16_t axis_y)
{
  const float x = Control_NormalizeAxis(axis_x);
  const float y = Control_NormalizeAxis(axis_y);
  /* 摇杆中心周围留一圈死区，小幅抖动按回中处理。 */
  const float distance_squared = x * x + y * y;
  if (distance_squared <= CONTROL_DEADZONE_RADIUS * CONTROL_DEADZONE_RADIUS)
  {
    return (Control_Stick){.x = 0, .y = 0};
  }

  const float distance = sqrtf(distance_squared);
  const float abs_x = fabsf(x);
  const float abs_y = fabsf(y);
  const float peak = abs_x > abs_y ? abs_x : abs_y;
  /* Rescale along the stick direction up to the edge of its square range. */
  const float scale = (distance - CONTROL_DEADZONE_RADIUS) /
                      (distance - CONTROL_DEADZONE_RADIUS * peak);
  return (Control_Stick){.x = (int16_t)lroundf(x * scale * CHASSIS_AXIS_MAX),
                         .y = (int16_t)lroundf(y * scale * CHASSIS_AXIS_MAX)};
}

void Control_Init(void)
{
  control_watch = (Control_State){.centered_frames = 0U, .armed = false};
  control_mode = (Control_ModeState){0};
  last_frame_sequence = 0U;
}

bool Control_IsEsp32Mode(void)
{
  return control_mode.esp32;
}

bool Control_TakeKey2(void)
{
  const bool event = control_mode.key2_event;
  control_mode.key2_event = false;
  return event;
}

void Control_Update(uint32_t now, const SBUS_State *receiver)
{
  const bool has_frame = (receiver->flags & SBUS_FLAG_HAS_FRAME) != 0U;
  const bool fresh_frame = has_frame &&
                           ((uint32_t)(now - receiver->last_frame_ms) < CONTROL_TIMEOUT_MS);
  const bool failsafe = (receiver->flags & (SBUS_FLAG_FRAME_LOST | SBUS_FLAG_FAILSAFE)) != 0U;
  const bool new_frame = receiver->frame_sequence != last_frame_sequence;

  if (fresh_frame && !failsafe && new_frame)
  {
    last_frame_sequence = receiver->frame_sequence;

    /* SWF（CH10）：低 = 遥控，高 = ESP32，连续 3 帧确认。 */
    const bool want_esp32 =
        receiver->channels[CONTROL_MODE_SBUS_CHANNEL - 1U] > CONTROL_SBUS_CENTER;
    if (want_esp32 == control_mode.candidate)
    {
      if (control_mode.frames < CONTROL_CENTER_FRAMES)
      {
        ++control_mode.frames;
      }
    }
    else
    {
      control_mode.candidate = want_esp32;
      control_mode.frames = 1U;
    }
    if ((control_mode.frames >= CONTROL_CENTER_FRAMES) &&
        (want_esp32 != control_mode.esp32))
    {
      control_mode.esp32 = want_esp32;
      control_watch.armed = false;
      control_watch.centered_frames = 0U;
      Servo_Stop();
      Chassis_Stop(now);
    }

    /* KEY2（CH12）：仅 ESP32 模式下按下时产生一次事件。 */
    const bool key2_down =
        receiver->channels[CONTROL_KEY2_SBUS_CHANNEL - 1U] > CONTROL_KEY2_PRESSED;
    if (key2_down && !control_mode.key2_down && control_mode.esp32)
    {
      control_mode.key2_event = true;
    }
    control_mode.key2_down = key2_down;
  }

  if (!fresh_frame || failsafe)
  {
    if (!control_mode.esp32)
    {
      control_watch.armed = false;
      control_watch.centered_frames = 0U;
      Servo_Stop();
      Chassis_Stop(now);
    }
    return;
  }

  if (control_mode.esp32)
  {
    return;
  }

  /* SWC前推时CH7低于中间区，后推时高于中间区。 */
  const uint16_t swc_channel = receiver->channels[CONTROL_SERVO_SBUS_CHANNEL - 1U];
  if (swc_channel < CONTROL_SERVO_SWC_FORWARD_MAX)
  {
    Servo_SetClockwisePercent(SERVO_TARGET_SPEED_PERCENT);
  }
  else if (swc_channel > CONTROL_SERVO_SWC_BACKWARD_MIN)
  {
    Servo_SetCounterClockwisePercent(SERVO_TARGET_SPEED_PERCENT);
  }
  else
  {
    Servo_Stop();
  }

  /* CH4/CH3 are the left stick; CH1 is the right stick's horizontal axis. */
  const Control_Stick left_stick = Control_ReadStick(receiver->channels[3],
                                                      receiver->channels[2]);
  const Control_Stick right_turn_stick = Control_ReadStick(receiver->channels[0],
                                                           CONTROL_SBUS_CENTER);
  if (!control_watch.armed)
  {
    if (new_frame)
    {
      if ((left_stick.x == 0) && (left_stick.y == 0) &&
          (right_turn_stick.x == 0))
      {
        if (control_watch.centered_frames < CONTROL_CENTER_FRAMES)
        {
          ++control_watch.centered_frames;
        }
        control_watch.armed = control_watch.centered_frames >= CONTROL_CENTER_FRAMES;
      }
      else
      {
        control_watch.centered_frames = 0U;
      }
    }
    return;
  }

  if (!new_frame)
  {
    return;
  }

  /* CH3 up is forward; CH4 left is strafe-left; CH1 right is clockwise. */
  const int16_t forward = left_stick.y;
  const int16_t left = -left_stick.x;
  const int16_t right_turn = right_turn_stick.x;
  if ((forward == 0) && (left == 0) && (right_turn == 0))
  {
    Chassis_Stop(now);
  }
  else
  {
    Chassis_Drive(forward, left, right_turn, CONTROL_SBUS_MAX_DUTY_PERCENT, now);
  }
}
