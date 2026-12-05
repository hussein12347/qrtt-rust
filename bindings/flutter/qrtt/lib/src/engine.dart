import 'dart:convert';
import 'dart:ffi';
import 'dart:io' show Directory, File;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'bindings.dart';

/// Anything the engine refused: a missing file, a bad setting, a decode error.
class QrttException implements Exception {
  QrttException(this.message);
  final String message;
  @override
  String toString() => 'QrttException: $message';
}

/// One word of a recitation with its timing in seconds.
class QrttWord {
  QrttWord(this.text, this.start, this.end, {this.ayah, this.surah, this.confidence});

  final String text;
  final double start;
  final double end;
  final int? ayah;
  final int? surah;
  final double? confidence;

  @override
  String toString() => '$text  ${start.toStringAsFixed(3)}s - ${end.toStringAsFixed(3)}s';
}

/// The five documents the engine produces, keyed by file name.
class QrttResult {
  QrttResult(this.artifacts);

  final Map<String, dynamic> artifacts;

  Map<String, dynamic> get output => (artifacts['output.json'] as Map).cast<String, dynamic>();
  Map<String, dynamic> get phonemes =>
      (artifacts['ctc_aligned_phonemes.json'] as Map).cast<String, dynamic>();
  Map<String, dynamic> get rawTranscription =>
      (artifacts['raw_transcription.json'] as Map).cast<String, dynamic>();
  Map<String, dynamic> get recoveredSpeech =>
      (artifacts['recovered_speech.json'] as Map).cast<String, dynamic>();
  Map<String, dynamic> get quranCaption =>
      (artifacts['qurancaption_segments.json'] as Map).cast<String, dynamic>();

  /// Every word in `output.json`, in order, flattened across ayahs.
  List<QrttWord> get words {
    final out = <QrttWord>[];
    final surahs = output['surahs'];
    if (surahs is! List) return out;
    for (final surah in surahs) {
      if (surah is! Map) continue;
      final surahNo = surah['surah'] is int ? surah['surah'] as int : null;
      final ayahs = surah['ayahs'];
      if (ayahs is! List) continue;
      for (final ayah in ayahs) {
        if (ayah is! Map) continue;
        final ayahNo = ayah['ayah'] is int ? ayah['ayah'] as int : null;
        final segments = ayah['segments'];
        if (segments is! List) continue;
        for (final seg in segments) {
          if (seg is! Map) continue;
          final segWords = seg['words'];
          if (segWords is! List) continue;
          for (final word in segWords) {
            if (word is! Map) continue;
            final text = word['word'];
            final start = word['start'];
            final end = word['end'];
            if (text is! String || start is! num || end is! num) continue;
            out.add(QrttWord(
              text,
              start.toDouble(),
              end.toDouble(),
              ayah: ayahNo,
              surah: surahNo,
              confidence: word['confidence'] is num ? (word['confidence'] as num).toDouble() : null,
            ));
          }
        }
      }
    }
    return out;
  }
}

/// A live engine handle. Not thread safe: use one handle per isolate.
class QrttEngine {
  QrttEngine._(this._bindings, this._handle, this.dataDir, this.modelPath);

  final QrttBindings _bindings;
  final Pointer<Void> _handle;
  final String dataDir;
  final String modelPath;
  bool _closed = false;

  /// Opens an engine against an explicit data directory and model file.
  /// [dataDir] holds the reference data and `onnx/` (tokens, VAD model);
  /// [modelPath] is the CTC model. In an app, [Qrtt.open] fills both in.
  static QrttEngine open({
    required String dataDir,
    required String modelPath,
    String qiraat = 'hafs',
    double blankPenalty = 4.0,
    int threads = 1,
    String? libraryPath,
  }) {
    if (!Directory(dataDir).existsSync()) {
      throw QrttException('data directory not found: $dataDir');
    }
    if (!File(modelPath).existsSync()) {
      throw QrttException('model file not found: $modelPath');
    }
    final b = QrttBindings.open(libraryPath: libraryPath);
    final dir = dataDir.toNativeUtf8();
    final q = qiraat.toNativeUtf8();
    try {
      final handle = b.newEngine(dir, q, blankPenalty, threads);
      if (handle == nullptr) {
        throw QrttException('the engine could not start with dataDir=$dataDir');
      }
      final engine = QrttEngine._(b, handle, dataDir, modelPath);
      engine._set('zip_model', modelPath);
      return engine;
    } finally {
      malloc.free(dir);
      malloc.free(q);
    }
  }

  void _set(String key, String value) {
    final k = key.toNativeUtf8();
    final v = value.toNativeUtf8();
    try {
      if (_bindings.set(_handle, k, v) != 0) {
        throw QrttException('the engine rejected $key=$value');
      }
    } finally {
      malloc.free(k);
      malloc.free(v);
    }
  }

  /// Transcribes an audio file (mp3, wav, flac, ogg). Decoding happens inside
  /// the engine, so nothing else is needed on the host.
  QrttResult runFile(String audioPath) {
    if (_closed) throw QrttException('engine is closed');
    if (!File(audioPath).existsSync()) {
      throw QrttException('audio file not found: $audioPath');
    }
    final path = audioPath.toNativeUtf8();
    Pointer<Utf8> out;
    try {
      out = _bindings.runFile(_handle, path);
    } finally {
      malloc.free(path);
    }
    return _decode(out);
  }

  /// Transcribes mono float samples at 16 kHz, for hosts that decode audio
  /// themselves (platform players, browsers).
  QrttResult runPcm(Float32List samples, {int sampleRate = 16000}) {
    if (_closed) throw QrttException('engine is closed');
    if (sampleRate != 16000) {
      throw QrttException('the engine takes 16 kHz samples, got $sampleRate');
    }
    final ptr = malloc<Float>(samples.length);
    try {
      for (var i = 0; i < samples.length; i++) {
        ptr[i] = samples[i];
      }
      final out = _bindings.runPcm(_handle, ptr, samples.length, sampleRate);
      return _decode(out);
    } finally {
      malloc.free(ptr);
    }
  }

  QrttResult _decode(Pointer<Utf8> out) {
    if (out == nullptr) throw QrttException('the engine returned no result');
    try {
      final decoded = jsonDecode(out.toDartString());
      if (decoded is! Map) throw QrttException('unreadable engine result');
      if (decoded['ok'] != true) {
        throw QrttException('${decoded['error'] ?? 'engine error'}');
      }
      final artifacts = decoded['artifacts'];
      if (artifacts is! Map) throw QrttException('result has no artifacts');
      return QrttResult(artifacts.cast<String, dynamic>());
    } finally {
      _bindings.strFree(out);
    }
  }

  void close() {
    if (_closed) return;
    _closed = true;
    _bindings.freeEngine(_handle);
  }
}
