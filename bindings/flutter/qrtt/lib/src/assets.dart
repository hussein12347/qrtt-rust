/// The files this package ships. They are Flutter assets; [QrttData.install]
/// copies them to disk once, so the engine can read them as ordinary files.
class QrttAssets {
  QrttAssets._();

  static const _mappings = ['bazzi', 'dimashqi', 'duri', 'madani-first', 'qaloon', 'qunbul', 'susi', 'warsh'];

  /// Asset path -> path inside the engine's data directory.
  static final Map<String, String> files = {
    for (final name in const [
      'ordered_quran_phonemes.json',
      'ph_index.npy',
      'ref_norm_ph.txt',
      'surah_info.json',
      'onnx/tokens.txt',
    ])
      'assets/data/$name': name,
    for (final name in _mappings) 'assets/data/mappings/$name-to-hafs.json': 'mappings/$name-to-hafs.json',
    'assets/models/silero_vad_half.onnx': 'onnx/silero_vad_half.onnx',
  };
}
