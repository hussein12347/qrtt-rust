# Bundles the prebuilt engine and its ONNX Runtime next to the app.
cmake_minimum_required(VERSION 3.14)
set(PROJECT_NAME "qrtt")
project(${PROJECT_NAME}_plugin LANGUAGES C)

add_library(${PROJECT_NAME}_plugin SHARED "qrtt_plugin.c")
set_target_properties(${PROJECT_NAME}_plugin PROPERTIES
  OUTPUT_NAME "${PROJECT_NAME}_plugin"
  C_VISIBILITY_PRESET hidden
)

set(QRTT_NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/native/linux-x64")
if(NOT EXISTS "${QRTT_NATIVE}/libqrtt_vad.so")
  message(FATAL_ERROR "qrtt: native/linux-x64/libqrtt_vad.so is missing")
endif()

install(TARGETS ${PROJECT_NAME}_plugin
  LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
)
install(FILES
  "${QRTT_NATIVE}/libqrtt_vad.so"
  "${QRTT_NATIVE}/libonnxruntime.so"
  DESTINATION "${CMAKE_INSTALL_PREFIX}/lib"
)
