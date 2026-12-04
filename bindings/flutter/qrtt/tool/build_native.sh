#!/usr/bin/env bash
# Rebuilds the native libraries this package bundles. Run from the package root.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")/.."
cd "$here/../.."          # the Rust crate (bindings/flutter/qrtt -> crate root)

# Linux x64
cargo build --release --lib
mkdir -p "$here/native/linux-x64"
cp target/release/libqrtt_vad.so "$here/native/linux-x64/"

# Android (needs $NDK, e.g. r27c)
T="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
for t in aarch64-linux-android:arm64-v8a armv7-linux-androideabi:armeabi-v7a x86_64-linux-android:x86_64; do
  target="${t%%:*}"; abi="${t##*:}"
  cc="$T/${target%%-*}-linux-android21-clang"
  [ "$target" = armv7-linux-androideabi ] && cc="$T/armv7a-linux-androideabi21-clang"
  CC_"${target//-/_}"="$cc" CXX_"${target//-/_}"="$cc++" \
  AR_"${target//-/_}"="$T/llvm-ar" \
  CARGO_TARGET_"$(echo "$target" | tr 'a-z-' 'A-Z_')"_LINKER="$cc" \
  cargo build --release --lib --target "$target"
  mkdir -p "$here/android/src/main/jniLibs/$abi"
  cp "target/$target/release/libqrtt_vad.so" "$here/android/src/main/jniLibs/$abi/"
done

# Windows x64: see bindings/windows/README.md for the llvm-mingw recipe.
echo "now drop the Windows DLLs into native/windows-x64/ (see the repo's windows branch)"
