# native

| File | Built with |
| --- | --- |
| `linux-x64/libqrtt_vad.so` | `cargo build --release --lib` |
| `linux-x64/libonnxruntime.so` | ONNX Runtime 1.23.2, from the PyPI wheel |
| `windows-x64/qrtt_vad.dll` | MSVC, C runtime linked in |
| `windows-x64/onnxruntime.dll` | ONNX Runtime 1.23.2 win-x64 |

`tool/build_native.sh` rebuilds the engine libraries.
