// Thin FFI layer: the C ABI declared in qrtt.h. No logic lives here.

import 'dart:ffi';
import 'dart:io' show Platform;

import 'package:ffi/ffi.dart';

typedef _Text = Pointer<Utf8>;
typedef _Engine = Pointer<Void>;

/// The loaded engine library.
class QrttBindings {
  QrttBindings._(this._lib);

  final DynamicLibrary _lib;

  late final newEngine = _lib.lookupFunction<_Engine Function(_Text, _Text, Float, Int32),
      _Engine Function(_Text, _Text, double, int)>('qrtt_engine_new');
  late final freeEngine =
      _lib.lookupFunction<Void Function(_Engine), void Function(_Engine)>('qrtt_engine_free');
  late final set = _lib.lookupFunction<Int32 Function(_Engine, _Text, _Text),
      int Function(_Engine, _Text, _Text)>('qrtt_engine_set');
  late final runFile = _lib
      .lookupFunction<_Text Function(_Engine, _Text), _Text Function(_Engine, _Text)>('qrtt_run_file');
  late final runPcm = _lib.lookupFunction<_Text Function(_Engine, Pointer<Float>, Size, Uint32),
      _Text Function(_Engine, Pointer<Float>, int, int)>('qrtt_run_pcm');
  late final strFree = _lib.lookupFunction<Void Function(_Text), void Function(_Text)>('qrtt_string_free');
  late final abiVersion = _lib.lookupFunction<Uint32 Function(), int Function()>('qrtt_abi_version');
  late final version = _lib.lookupFunction<_Text Function(), _Text Function()>('qrtt_version');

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
