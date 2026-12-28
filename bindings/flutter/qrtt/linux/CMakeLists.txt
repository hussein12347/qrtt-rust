# Flutter copies the prebuilt engine and ONNX Runtime next to the app executable.
cmake_minimum_required(VERSION 3.14)
project(qrtt_library LANGUAGES CXX)

set(QRTT_NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/../native/linux-x64")
set(qrtt_bundled_libraries
  "${QRTT_NATIVE}/libqrtt_vad.so"
  "${QRTT_NATIVE}/libonnxruntime.so"
  PARENT_SCOPE
)
