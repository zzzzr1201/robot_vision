 #include "motor.h"
#include "tim.h"

#include <stdbool.h>

#define MOTOR_REVERSE_DELAY_MS 100U

typedef struct
{
  GPIO_TypeDef *in1_port;
  uint16_t in1;
  GPIO_TypeDef *in2_port;
  uint16_t in2;
  TIM_HandleTypeDef *timer;
  uint32_t channel;
  bool invert;
} MotorConfig;

typedef struct
{
  uint32_t stopped_ms;
  int8_t last_direction;
  bool running;
  bool ready;
} MotorState;

/* Inversion settings inherit each driver channel's polarity until wheel calibration. */
/* 编号 1、2、3、4 依次对应右前、右后、左前、左后。invert 用于补偿电气方向。 */
static const MotorConfig motors[MOTOR_COUNT] =
{
  [MOTOR_WHEEL_RIGHT_FRONT - 1U] = /* Board 1 A, PWM PB6 */
    {GPIOA, GPIO_PIN_5, GPIOA, GPIO_PIN_4, &htim4, TIM_CHANNEL_1, .invert = false},
  [MOTOR_WHEEL_RIGHT_REAR - 1U] = /* Board 1 B, PWM PB1 */
    {MOTOR2_BIN1_GPIO_Port, MOTOR2_BIN1_Pin, MOTOR2_BIN2_GPIO_Port, MOTOR2_BIN2_Pin,
     &htim3, TIM_CHANNEL_4, .invert = true},
  [MOTOR_WHEEL_LEFT_FRONT - 1U] = /* Board 2 A, PWM PB9 */
    {GPIOB, GPIO_PIN_7, GPIOB, GPIO_PIN_8, &htim4, TIM_CHANNEL_4, .invert = true},
  [MOTOR_WHEEL_LEFT_REAR - 1U] = /* Board 2 B, PWM PB0 */
    {GPIOB, GPIO_PIN_5, GPIOB, GPIO_PIN_4, &htim3, TIM_CHANNEL_3, .invert = false}
};
static MotorState motor_state[MOTOR_COUNT];
static bool motor_gpio_ready;
static bool motors_initialized;

/* 定时器还没初始化时，先把四路 PWM 脚拉低，方向脚置成刹车状态。 */
void Motor_EarlyStop(void)
{
  GPIO_InitTypeDef gpio = {0};
  __HAL_RCC_AFIO_CLK_ENABLE();
  __HAL_AFIO_REMAP_SWJ_NOJTAG(); /* Release PB3/PB4 and keep SWD. */
  CLEAR_BIT(DBGMCU->CR, DBGMCU_CR_TRACE_IOEN); /* Release PB3 from SWO. */
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /* Preload low PWM and brake direction levels before enabling outputs. */
  HAL_GPIO_WritePin(GPIOB, GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_6 | GPIO_PIN_9, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_4 | GPIO_PIN_5 | MOTOR2_BIN1_Pin, GPIO_PIN_SET);
  HAL_GPIO_WritePin(GPIOB, MOTOR2_BIN2_Pin | GPIO_PIN_4 | GPIO_PIN_5 | GPIO_PIN_7 | GPIO_PIN_8,
                    GPIO_PIN_SET);
  gpio.Mode = GPIO_MODE_OUTPUT_PP;
  gpio.Pull = GPIO_NOPULL;
  gpio.Speed = GPIO_SPEED_FREQ_LOW;
  gpio.Pin = GPIO_PIN_4 | GPIO_PIN_5 | MOTOR2_BIN1_Pin;
  HAL_GPIO_Init(GPIOA, &gpio);
  gpio.Pin = GPIO_PIN_0 | GPIO_PIN_1 | MOTOR2_BIN2_Pin | GPIO_PIN_4 | GPIO_PIN_5 |
             GPIO_PIN_6 | GPIO_PIN_7 | GPIO_PIN_8 | GPIO_PIN_9;
  HAL_GPIO_Init(GPIOB, &gpio);
  motor_gpio_ready = true;
}

static void Motor_WriteDuty(const MotorConfig *motor, uint32_t percent)
{
  /* Change only this CCR, including when another wheel shares the timer. */
  __HAL_TIM_SET_COMPARE(motor->timer, motor->channel,
                        ((__HAL_TIM_GET_AUTORELOAD(motor->timer) + 1U) * percent) / 100U);
}

void Motor_StopOne(uint32_t id, uint32_t now)
{
  if ((id < 1U) || (id > MOTOR_COUNT))
  {
    return;
  }
  if (!motor_gpio_ready)
  {
    Motor_EarlyStop();
  }

  const MotorConfig *motor = &motors[id - 1U];
  MotorState *state = &motor_state[id - 1U];
  if (motor->in1_port == motor->in2_port)
  {
    HAL_GPIO_WritePin(motor->in1_port, motor->in1 | motor->in2, GPIO_PIN_SET);
  }
  else
  {
    HAL_GPIO_WritePin(motor->in1_port, motor->in1, GPIO_PIN_SET);
    HAL_GPIO_WritePin(motor->in2_port, motor->in2, GPIO_PIN_SET);
  }
  if (state->ready)
  {
    Motor_WriteDuty(motor, 0U);
  }
  /* 只在轮子从运行变为停车时记时间，连续发停车指令不会延长换向等待。 */
  if (state->running)
  {
    state->stopped_ms = now;
    state->running = false;
  }
}

void Motor_Stop(uint32_t now)
{
  for (uint32_t id = 1U; id <= MOTOR_COUNT; ++id)
  {
    Motor_StopOne(id, now);
  }
}

void Motor_Init(void)
{
  Motor_Stop(HAL_GetTick());
  if (motors_initialized)
  {
    return;
  }
  if ((htim3.Instance != TIM3) || (htim4.Instance != TIM4))
  {
    Error_Handler();
    return;
  }

  for (uint32_t i = 0U; i < MOTOR_COUNT; ++i)
  {
    if (__HAL_TIM_GET_AUTORELOAD(motors[i].timer) >= 0xFFFFU)
    {
      Error_Handler();
      return;
    }
  }

  for (uint32_t i = 0U; i < MOTOR_COUNT; ++i)
  {
    const MotorConfig *motor = &motors[i];
    __HAL_TIM_DISABLE_OCxPRELOAD(motor->timer, motor->channel);
    Motor_WriteDuty(motor, 0U);
    if (HAL_TIM_PWM_Start(motor->timer, motor->channel) != HAL_OK)
    {
      Error_Handler();
      return;
    }
    motor_state[i].ready = true;
  }
  motors_initialized = true;
}

void Motor_SetWheelPercent(uint32_t id, int32_t percent, uint32_t now)
{
  if ((id < 1U) || (id > MOTOR_COUNT))
  {
    return;
  }
  if (!motors_initialized || (percent == 0))
  {
    Motor_StopOne(id, now);
    return;
  }
  if (percent > 100) percent = 100;
  if (percent < -100) percent = -100;

  const MotorConfig *motor = &motors[id - 1U];
  MotorState *state = &motor_state[id - 1U];
  const int8_t direction = percent > 0 ? 1 : -1;
  /* 收到反方向指令时先刹车。停满 100 ms 后，仍收到反向指令才继续驱动。 */
  if ((state->last_direction != 0) && (state->last_direction != direction))
  {
    if (state->running)
    {
      Motor_StopOne(id, now);
    }
    /* Only a fresh command after the brake interval can start this wheel. */
    if ((uint32_t)(now - state->stopped_ms) < MOTOR_REVERSE_DELAY_MS)
    {
      return;
    }
  }

  if (!state->running)
  {
    /* 方向脚结合指令正负和 invert 设置，PWM 只使用占空比的大小。 */
    const bool reverse_electrical = (direction < 0) != motor->invert;
    HAL_GPIO_WritePin(reverse_electrical ? motor->in1_port : motor->in2_port,
                      reverse_electrical ? motor->in1 : motor->in2, GPIO_PIN_RESET);
    state->last_direction = direction;
    state->running = true;
  }
  Motor_WriteDuty(motor, (uint32_t)(percent > 0 ? percent : -percent));
}
