# native

The prebuilt engine lives here in the published package:

```
native/linux-x64/libqrtt_vad.so       built with cargo build --release (x86_64-unknown-linux-gnu)
native/linux-x64/libonnxruntime.so    ONNX Runtime 1.23.2, from the PyPI wheel
native/windows-x64/qrtt_vad.dll       built with llvm-mingw (x86_64-pc-windows-gnu)
native/windows-x64/onnxruntime.dll    ONNX Runtime 1.23.2 win-x64
native/windows-x64/libc++.dll         llvm-mingw runtime
native/windows-x64/libunwind.dll      llvm-mingw runtime
```

The binaries are not in git (60 MB per branch); they ship in the release zip and are
rebuilt with `tool/build_native.sh`.
