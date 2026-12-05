import 'dart:io';

import 'package:flutter/services.dart' show rootBundle;
import 'package:path_provider/path_provider.dart';

/// Installs the data this package ships (reference tables, tokens and the
/// Silero VAD model) into the app's support directory, once.
class QrttData {
  QrttData._();

  /// Asset path -> path inside the data directory.
  static const Map<String, String> assets = {
    'assets/data/ordered_quran_phonemes.json': 'ordered_quran_phonemes.json',
    'assets/data/ph_index.npy': 'ph_index.npy',
    'assets/data/ref_norm_ph.txt': 'ref_norm_ph.txt',
    'assets/data/surah_info.json': 'surah_info.json',
    'assets/data/onnx/tokens.txt': 'onnx/tokens.txt',
    'assets/models/silero_vad_half.onnx': 'onnx/silero_vad_half.onnx',
  };

  static Directory? _cached;

  /// Default location: `<app support>/qrtt/data`.
  static Future<Directory> defaultDirectory() async {
    final support = await getApplicationSupportDirectory();
    return Directory('${support.path}/qrtt/data');
  }

  /// Copies the bundled files into [into] (default [defaultDirectory]) and
  /// returns it. Files that are already there are left alone, so this is cheap
  /// after the first run.
  static Future<Directory> install({
    Directory? into,
    void Function(String message)? onProgress,
  }) async {
    if (into == null) {
      final cached = _cached;
      if (cached != null && await cached.exists()) return cached;
    }
    final dir = into ?? await defaultDirectory();
    await dir.create(recursive: true);
    for (final entry in assets.entries) {
      final target = File('${dir.path}/${entry.value}');
      if (await target.exists() && await target.length() > 0) continue;
      onProgress?.call('installing ${entry.value}');
      await target.parent.create(recursive: true);
      final bytes = await rootBundle.load(entry.key);
      await target.writeAsBytes(
        bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes),
        flush: true,
      );
    }
    if (into == null) _cached = dir;
    return dir;
  }
}
