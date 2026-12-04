# jniLibs

`libqrtt_vad.so` for arm64-v8a, armeabi-v7a and x86_64 is bundled here, built from the
same Rust source with NDK r27c. `libc++_shared.so` next to it is the C++ runtime the
engine links against, taken from the same NDK.

To rebuild one ABI:

```
export CC_aarch64_linux_android=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android21-clang
export CXX_aarch64_linux_android=${CC_aarch64_linux_android}++
export AR_aarch64_linux_android=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-ar
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$CC_aarch64_linux_android
cargo build --release --target aarch64-linux-android --lib
cp target/aarch64-linux-android/release/libqrtt_vad.so <this folder>/arm64-v8a/
```
