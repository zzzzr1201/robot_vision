#ifndef END_CHASSIS_COMMAND_H
#define END_CHASSIS_COMMAND_H

#include "stm32f1xx_hal.h"

HAL_StatusTypeDef END_ChassisCommand_Init(UART_HandleTypeDef *uart);
HAL_StatusTypeDef END_ChassisCommand_Poll(void);
void END_ChassisCommand_SendTp(void);

#endif
