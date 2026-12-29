# S1_VARIANT (cmake -D): "baseline" = empty main loop (no model, no interpreter, no features); "stage1" = deployment-like (model + interpreter + C features, no replay, no golden data);
# anything else = the full test firmware (replay + benchmark + embedded golden binary).
if(S1_VARIANT STREQUAL "baseline")
  idf_component_register(SRCS "main_baseline.c" INCLUDE_DIRS ".")
elseif(S1_VARIANT STREQUAL "stage1")
  idf_component_register(SRCS "main_stage1.cc" "features.c" INCLUDE_DIRS "." REQUIRES esp_timer)
else()
  idf_component_register(SRCS "main.cc" "features.c" INCLUDE_DIRS "." REQUIRES esp_driver_uart esp_timer esp_system esp_psram mbedtls EMBED_FILES "../data/golden_raw.bin")
  target_compile_definitions(${COMPONENT_LIB} PRIVATE S1_TIMING)
endif()
if(DEFINED S1_ARENA)
  target_compile_definitions(${COMPONENT_LIB} PRIVATE S1_ARENA=${S1_ARENA})
endif()
