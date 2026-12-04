Put the shared library here, one folder per ABI:

```
jniLibs/arm64-v8a/libqrtt_vad.so
jniLibs/armeabi-v7a/libqrtt_vad.so
jniLibs/x86_64/libqrtt_vad.so
```

Build them with the Android NDK:

```
export NDK=$ANDROID_HOME/ndk/26.1.10909125
export CC_aarch64_linux_android=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang
export AR_aarch64_linux_android=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-ar
cargo build --release --target aarch64-linux-android
```

The ONNX Runtime shared library for Android comes from
`com.microsoft.onnxruntime:onnxruntime-android:1.23.2`; add that dependency and the
loader finds `libonnxruntime.so` from the AAR (set `ORT_DYLIB_PATH` if you ship your
own copy).
