// Thin FFI layer: the C ABI declared in qrtt.h. No logic lives here.

import 'dart:ffi';
import 'dart:io' show Platform;

import 'package:ffi/ffi.dart';

typedef NewNative = Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, Float, Int32);
typedef NewDart = Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, double, int);
typedef FreeNative = Void Function(Pointer<Void>);
typedef FreeDart = void Function(Pointer<Void>);
typedef SetNative = Int32 Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>);
typedef SetDart = int Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>);
typedef RunFileNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>);
typedef RunFileDart = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>);
typedef RunPcmNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Float>, Size, Uint32);
typedef RunPcmDart = Pointer<Utf8> Function(Pointer<Void>, Pointer<Float>, int, int);
typedef StrFreeNative = Void Function(Pointer<Utf8>);
typedef StrFreeDart = void Function(Pointer<Utf8>);
typedef U32Native = Uint32 Function();
typedef U32Dart = int Function();
typedef StrNative = Pointer<Utf8> Function();
typedef StrDart = Pointer<Utf8> Function();

/// The loaded engine library.
class QrttBindings {
  QrttBindings._(DynamicLibrary lib)
      : newEngine = lib.lookupFunction<NewNative, NewDart>('qrtt_engine_new'),
        freeEngine = lib.lookupFunction<FreeNative, FreeDart>('qrtt_engine_free'),
        set = lib.lookupFunction<SetNative, SetDart>('qrtt_engine_set'),
        runFile = lib.lookupFunction<RunFileNative, RunFileDart>('qrtt_run_file'),
        runPcm = lib.lookupFunction<RunPcmNative, RunPcmDart>('qrtt_run_pcm'),
        strFree = lib.lookupFunction<StrFreeNative, StrFreeDart>('qrtt_string_free'),
        abiVersion = lib.lookupFunction<U32Native, U32Dart>('qrtt_abi_version'),
        version = lib.lookupFunction<StrNative, StrDart>('qrtt_version');

  final NewDart newEngine;
  final FreeDart freeEngine;
  final SetDart set;
  final RunFileDart runFile;
  final RunPcmDart runPcm;
  final StrFreeDart strFree;
  final U32Dart abiVersion;
  final StrDart version;

  static QrttBindings? _cached;

  /// Library file name the engine is packaged under on this platform.
  static String get libraryName {
    if (Platform.isWindows) return 'qrtt_vad.dll';
    if (Platform.isMacOS) return 'libqrtt_vad.dylib';
    return 'libqrtt_vad.so';
  }

  /// Opens the engine. On iOS and macOS the engine is linked into the app
  /// binary (a static library), everywhere else it is a shared library that
  /// ships inside this package.
  ///
  /// [libraryPath] overrides the search, which is what a desktop test or an
  /// unusual install needs.
  factory QrttBindings.open({String? libraryPath}) {
    final cached = _cached;
    if (cached != null && libraryPath == null) return cached;
    final lib = _load(libraryPath);
    final bindings = QrttBindings._(lib);
    final abi = bindings.abiVersion();
    if (abi != 1) {
      throw StateError('qrtt engine ABI $abi, this package speaks ABI 1');
    }
    if (libraryPath == null) _cached = bindings;
    return bindings;
  }

  static DynamicLibrary _load(String? path) {
    if (path != null) return DynamicLibrary.open(path);
    if (Platform.isIOS || Platform.isMacOS) return DynamicLibrary.process();
    try {
      return DynamicLibrary.open(libraryName);
    } on ArgumentError catch (e) {
      throw StateError(
        'Could not load $libraryName. On a desktop build the library must sit '
        'next to the app (the package installs it there); in a test pass '
        'libraryPath. Original error: $e',
      );
    }
  }

  /// Engine version string from the Rust crate.
  String get engineVersion => version().toDartString();
}
