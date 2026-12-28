# Flutter copies the prebuilt engine and ONNX Runtime next to the app executable.
cmake_minimum_required(VERSION 3.14)
project(qrtt_library LANGUAGES CXX)

set(QRTT_NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/../native/windows-x64")
set(qrtt_bundled_libraries
  "${QRTT_NATIVE}/qrtt_vad.dll"
  "${QRTT_NATIVE}/onnxruntime.dll"
  PARENT_SCOPE
)
