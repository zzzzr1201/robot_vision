#ifndef CONTROL_H
#define CONTROL_H

#include "sbus.h"

void Control_Init(void);
void Control_Update(uint32_t now, const SBUS_State *receiver);
bool Control_IsEsp32Mode(void);
bool Control_TakeKey2(void);

#endif
