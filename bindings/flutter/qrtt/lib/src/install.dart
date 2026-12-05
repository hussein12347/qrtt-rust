import 'dart:io';

import 'package:flutter/services.dart' show ByteData, rootBundle;
import 'package:path_provider/path_provider.dart';

import 'assets.dart';
import 'model.dart';

/// Installs the data this package ships (reference tables, tokens and the
/// Silero VAD model) into the app's support directory, once.
class QrttData {
  QrttData._();

  static Directory? _cached;

  /// Default location: `<app support>/qrtt/data`.
  static Future<Directory> defaultDirectory() async {
    final support = await getApplicationSupportDirectory();
    return Directory('${support.path}/qrtt/data');
  }

  /// Where the CTC model lives by default: `<app support>/qrtt/models`.
  static Future<Directory> modelDirectory() async {
    final support = await getApplicationSupportDirectory();
    return Directory('${support.path}/qrtt/models');
  }

  /// `<modelDirectory>/zipformer_p_arabic_v3.int8.onnx`.
  static Future<File> defaultModelFile() async {
    final dir = await modelDirectory();
    return File('${dir.path}/${QrttModel.fileName}');
  }

  /// The package's own assets live under `packages/qrtt/` inside a host app; in
  /// this package's own tests they are plain keys. Try the app form first.
  static Future<ByteData> _loadOwnAsset(String key) async {
    try {
      return await rootBundle.load('packages/qrtt/$key');
    } catch (_) {
      return await rootBundle.load(key);
    }
  }

  /// Copies a model the app itself bundles as an asset into [into] (default
  /// [modelDirectory]) and returns the file. Use this when the app ships the CTC
  /// model inside its own assets instead of downloading it: declare the asset in
  /// the app's pubspec, for example `assets/models/zipformer_p_arabic_v3.int8.onnx`,
  /// and pass the same key to [Qrtt.open] as `modelAsset`.
  ///
  /// The copy happens once. A marker file records which asset was installed, so
  /// later launches reuse the file without reading the asset again.
  ///
  /// Memory: Flutter reads an asset whole, so the copy peaks at about the size of
  /// the model (roughly 80 MB free RAM for the default 72.7 MB file). That is fine
  /// on a modern phone or desktop, but it is a one-time cost to plan for; the
  /// download path writes the file in 64 KB chunks and does not have it.
  static Future<File> installModelFromAsset(
    String assetKey, {
    Directory? into,
    void Function(int received, int total)? onProgress,
  }) async {
    final dir = into ?? await modelDirectory();
    final target = File('${dir.path}/${QrttModel.fileName}');
    final marker = File('${dir.path}/.qrtt-model-asset');
    if (await target.exists() &&
        await marker.exists() &&
        (await marker.readAsString()).trim() == assetKey) {
      return target;
    }
    await dir.create(recursive: true);
    final data = await rootBundle.load(assetKey);
    onProgress?.call(0, data.lengthInBytes);
    await target.writeAsBytes(
      data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
      flush: true,
    );
    await marker.writeAsString(assetKey, flush: true);
    onProgress?.call(data.lengthInBytes, data.lengthInBytes);
    return target;
  }

  /// Copies the bundled files into [into] (default [defaultDirectory]) and
  /// returns it. Files already there are left alone, so this is cheap after the
  /// first run.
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
    for (final entry in QrttAssets.files.entries) {
      final target = File('${dir.path}/${entry.value}');
      if (await target.exists() && await target.length() > 0) continue;
      onProgress?.call('installing ${entry.value}');
      await target.parent.create(recursive: true);
      final bytes = await _loadOwnAsset(entry.key);
      await target.writeAsBytes(
        bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes),
        flush: true,
      );
    }
    if (into == null) _cached = dir;
    return dir;
  }
}
