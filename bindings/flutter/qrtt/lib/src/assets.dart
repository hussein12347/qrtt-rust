/// The files this package ships. They are Flutter assets; [QrttData.install]
/// copies them to disk once, so the engine can read them as ordinary files.
class QrttAssets {
  QrttAssets._();

  /// Asset path -> path inside the engine's data directory.
  static const Map<String, String> files = {
    'assets/data/ordered_quran_phonemes.json': 'ordered_quran_phonemes.json',
    'assets/data/ph_index.npy': 'ph_index.npy',
    'assets/data/ref_norm_ph.txt': 'ref_norm_ph.txt',
    'assets/data/surah_info.json': 'surah_info.json',
    'assets/data/onnx/tokens.txt': 'onnx/tokens.txt',
    'assets/models/silero_vad_half.onnx': 'onnx/silero_vad_half.onnx',
  };
}
