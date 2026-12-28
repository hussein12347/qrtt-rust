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
    'assets/data/mappings/bazzi-to-hafs.json': 'mappings/bazzi-to-hafs.json',
    'assets/data/mappings/dimashqi-to-hafs.json': 'mappings/dimashqi-to-hafs.json',
    'assets/data/mappings/duri-to-hafs.json': 'mappings/duri-to-hafs.json',
    'assets/data/mappings/madani-first-to-hafs.json': 'mappings/madani-first-to-hafs.json',
    'assets/data/mappings/qaloon-to-hafs.json': 'mappings/qaloon-to-hafs.json',
    'assets/data/mappings/qunbul-to-hafs.json': 'mappings/qunbul-to-hafs.json',
    'assets/data/mappings/susi-to-hafs.json': 'mappings/susi-to-hafs.json',
    'assets/data/mappings/warsh-to-hafs.json': 'mappings/warsh-to-hafs.json',
    'assets/data/onnx/tokens.txt': 'onnx/tokens.txt',
    'assets/models/silero_vad_half.onnx': 'onnx/silero_vad_half.onnx',
  };
}
