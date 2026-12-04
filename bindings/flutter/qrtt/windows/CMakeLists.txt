# Bundles the prebuilt engine, its ONNX Runtime and the C++ runtime DLLs next to
# the app executable.
cmake_minimum_required(VERSION 3.14)
set(PROJECT_NAME "qrtt")
project(${PROJECT_NAME} LANGUAGES CXX)

add_library(${PROJECT_NAME} SHARED "qrtt_plugin.cpp")
set_target_properties(${PROJECT_NAME} PROPERTIES
  OUTPUT_NAME "${PROJECT_NAME}"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_compile_definitions(${PROJECT_NAME} PRIVATE FLUTTER_PLUGIN_IMPL)
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")

set(QRTT_NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/native/windows-x64")
if(NOT EXISTS "${QRTT_NATIVE}/qrtt_vad.dll")
  message(FATAL_ERROR "qrtt: native/windows-x64/qrtt_vad.dll is missing")
endif()

install(TARGETS ${PROJECT_NAME} RUNTIME DESTINATION "${CMAKE_INSTALL_PREFIX}" ARCHIVE DESTINATION "${CMAKE_INSTALL_PREFIX}")
install(FILES
  "${QRTT_NATIVE}/qrtt_vad.dll"
  "${QRTT_NATIVE}/onnxruntime.dll"
  "${QRTT_NATIVE}/libc++.dll"
  "${QRTT_NATIVE}/libunwind.dll"
  DESTINATION "${CMAKE_INSTALL_PREFIX}"
)
