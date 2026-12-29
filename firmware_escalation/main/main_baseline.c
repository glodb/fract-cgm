// Baseline firmware for the memory measurement: same project, same sdkconfig, empty main loop.
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
void app_main(void) { for (;;) vTaskDelay(pdMS_TO_TICKS(1000)); }
