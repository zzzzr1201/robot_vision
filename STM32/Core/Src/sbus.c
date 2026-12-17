#include "sbus.h"

#include "main.h"
#include "usart.h"

#define SBUS_FRAME_SIZE 25U
#define SBUS_RX_BUFFER_SIZE (SBUS_FRAME_SIZE + 1U)

static uint8_t sbus_rx[SBUS_RX_BUFFER_SIZE];
static volatile SBUS_State sbus_state;

static void SBUS_StartReceive(void)
{
  if (HAL_UARTEx_ReceiveToIdle_IT(&huart1, sbus_rx, sizeof(sbus_rx)) != HAL_OK)
  {
    Error_Handler();
  }
}

void SBUS_Init(void)
{
  for (uint32_t i = 0U; i < SBUS_CHANNEL_COUNT; ++i)
  {
    sbus_state.channels[i] = 0U;
  }
  sbus_state.last_frame_ms = 0U;
  sbus_state.frame_sequence = 0U;
  sbus_state.flags = 0U;
  SBUS_StartReceive();
}

SBUS_State SBUS_GetState(void)
{
  SBUS_State snapshot;
  const uint32_t interrupt_mask = __get_PRIMASK();
  __disable_irq();
  snapshot.last_frame_ms = sbus_state.last_frame_ms;
  snapshot.frame_sequence = sbus_state.frame_sequence;
  snapshot.flags = sbus_state.flags;
  for (uint32_t i = 0U; i < SBUS_CHANNEL_COUNT; ++i)
  {
    snapshot.channels[i] = sbus_state.channels[i];
  }
  __set_PRIMASK(interrupt_mask);
  return snapshot;
}

void HAL_UARTEx_RxEventCallback(UART_HandleTypeDef *huart, uint16_t size)
{
  if (huart != &huart1)
  {
    return;
  }

  if ((size == SBUS_FRAME_SIZE) && (sbus_rx[0] == 0x0FU) &&
      ((sbus_rx[24] == 0x00U) || ((sbus_rx[24] & 0xCFU) == 0x04U)))
  {
    uint16_t channels[SBUS_CHANNEL_COUNT];
    uint32_t bits = 0U;
    uint32_t bit_count = 0U;
    uint32_t byte_index = 1U;

    for (uint32_t i = 0U; i < SBUS_CHANNEL_COUNT; ++i)
    {
      while (bit_count < 11U)
      {
        bits |= (uint32_t)sbus_rx[byte_index++] << bit_count;
        bit_count += 8U;
      }
      channels[i] = (uint16_t)(bits & 0x07FFU);
      bits >>= 11U;
      bit_count -= 11U;
    }

    for (uint32_t i = 0U; i < SBUS_CHANNEL_COUNT; ++i)
    {
      sbus_state.channels[i] = channels[i];
    }
    sbus_state.flags = (uint32_t)sbus_rx[23] | SBUS_FLAG_HAS_FRAME;
    sbus_state.last_frame_ms = HAL_GetTick();
    ++sbus_state.frame_sequence;
  }
  else
  {
    sbus_state.flags &= ~SBUS_FLAG_HAS_FRAME;
  }

  SBUS_StartReceive();
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
  if (huart == &huart1)
  {
    sbus_state.flags &= ~SBUS_FLAG_HAS_FRAME;
    HAL_UART_AbortReceive(huart);
    __HAL_UART_CLEAR_OREFLAG(huart);
    SBUS_StartReceive();
  }
}
