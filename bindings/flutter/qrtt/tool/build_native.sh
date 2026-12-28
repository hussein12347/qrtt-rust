#!/usr/bin/env bash
# Rebuilds the engine libraries this package bundles, for the platforms the current machine
# can build: Android everywhere (cargo install cargo-ndk, ANDROID_NDK_HOME set), plus the
# machine's own desktop platform.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here/../../.."          # the Rust crate

jni="$here/android/src/main/jniLibs"
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86_64 --platform 21 build --release --lib
bin="$(echo "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin)"
for t in aarch64-linux-android:arm64-v8a:aarch64-linux-android \
         armv7-linux-androideabi:armeabi-v7a:arm-linux-androideabi \
         x86_64-linux-android:x86_64:x86_64-linux-android; do
  IFS=: read -r target abi sysroot <<< "$t"
  mkdir -p "$jni/$abi"
  "$bin/llvm-strip" --strip-unneeded -o "$jni/$abi/libqrtt_vad.so" "target/$target/release/libqrtt_vad.so"
  "$bin/llvm-strip" --strip-unneeded -o "$jni/$abi/libc++_shared.so" "$bin/../sysroot/usr/lib/$sysroot/libc++_shared.so"
done

case "$(uname -s)" in
  Linux)
    cargo build --release --lib
    cp target/release/libqrtt_vad.so "$here/native/linux-x64/" ;;
  MINGW* | MSYS*)
    # The C and C++ runtime goes inside, so the DLL needs nothing installed.
    RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-pc-windows-msvc
    out=target/x86_64-pc-windows-msvc/release
    cp "$out/qrtt_vad.dll" "$here/native/windows-x64/"
    cp "$out/qrtt_vad.dll" "$out/qrtt_vad.exe" "$here/../../windows/qrtt-windows/bin/" ;;
esac
