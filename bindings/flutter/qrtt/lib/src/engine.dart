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
  QrttWord(this.text, this.start, this.end, {this.ayah, this.surah, this.score});

  final String text;
  final double start;
  final double end;
  final int? ayah;
  final int? surah;

  /// How well the recited sounds match the word, 0 to 1.
  final double? score;

  @override
  String toString() => '$text  ${start.toStringAsFixed(3)}s - ${end.toStringAsFixed(3)}s';
}

/// The documents the engine produces, keyed by file name.
class QrttResult {
  QrttResult(this.artifacts);

  final Map<String, dynamic> artifacts;

  Map<String, dynamic> get output => _document('output.json');
  Map<String, dynamic> get phonemes => _document('ctc_aligned_phonemes.json');
  Map<String, dynamic> get rawTranscription => _document('raw_transcription.json');
  Map<String, dynamic> get recoveredSpeech => _document('recovered_speech.json');

  Map<String, dynamic> _document(String name) => (artifacts[name] as Map).cast<String, dynamic>();

  /// Every word in `output.json`, in order, flattened across ayahs.
  List<QrttWord> get words => [
        for (final surah in output['surahs'] as List)
          for (final ayah in surah['ayahs'] as List)
            for (final segment in ayah['segments'] as List)
              for (final word in segment['words'] as List)
                QrttWord(
                  word['word'] as String,
                  (word['start'] as num).toDouble(),
                  (word['end'] as num).toDouble(),
                  ayah: ayah['ayah'] as int?,
                  surah: surah['surah'] as int?,
                  score: (word['score'] as num?)?.toDouble(),
                ),
      ];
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
  /// [threads] 0 is the engine's default; the model's output depends slightly on it.
  static QrttEngine open({
    required String dataDir,
    required String modelPath,
    String qiraat = 'hafs',
    double blankPenalty = 4.0,
    int threads = 0,
    String? libraryPath,
  }) {
    if (!Directory(dataDir).existsSync()) {
      throw QrttException('data directory not found: $dataDir');
    }
    if (!File(modelPath).existsSync()) {
      throw QrttException('model file not found: $modelPath');
    }
    final b = QrttBindings.open(libraryPath: libraryPath);
    final handle = using((arena) => b.newEngine(dataDir.toNativeUtf8(allocator: arena),
        qiraat.toNativeUtf8(allocator: arena), blankPenalty, threads));
    if (handle == nullptr) {
      throw QrttException('the engine could not start with dataDir=$dataDir');
    }
    return QrttEngine._(b, handle, dataDir, modelPath).._set('zip_model', modelPath);
  }

  void _set(String key, String value) {
    final result = using((arena) => _bindings.set(
        _handle, key.toNativeUtf8(allocator: arena), value.toNativeUtf8(allocator: arena)));
    if (result != 0) throw QrttException('the engine rejected $key=$value');
  }

  /// Transcribes an audio file (mp3, wav, flac, ogg). Decoding happens inside
  /// the engine, so nothing else is needed on the host.
  QrttResult runFile(String audioPath) {
    if (_closed) throw QrttException('engine is closed');
    if (!File(audioPath).existsSync()) {
      throw QrttException('audio file not found: $audioPath');
    }
    return _decode(using((arena) => _bindings.runFile(_handle, audioPath.toNativeUtf8(allocator: arena))));
  }

  /// Transcribes mono float samples at 16 kHz, for hosts that decode audio
  /// themselves (platform players, browsers).
  QrttResult runPcm(Float32List samples, {int sampleRate = 16000}) {
    if (_closed) throw QrttException('engine is closed');
    if (sampleRate != 16000) {
      throw QrttException('the engine takes 16 kHz samples, got $sampleRate');
    }
    return _decode(using((arena) {
      final copy = arena<Float>(samples.length)..asTypedList(samples.length).setAll(0, samples);
      return _bindings.runPcm(_handle, copy, samples.length, sampleRate);
    }));
  }

  QrttResult _decode(Pointer<Utf8> out) {
    if (out == nullptr) throw QrttException('the engine returned no result');
    try {
      final reply = jsonDecode(out.toDartString()) as Map;
      if (reply['ok'] != true) throw QrttException('${reply['error'] ?? 'engine error'}');
      return QrttResult((reply['artifacts'] as Map).cast<String, dynamic>());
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
