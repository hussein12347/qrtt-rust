/// Word-level timings for Quran recitations, from the Rust engine.
///
/// ```dart
/// final engine = await Qrtt.open();                 // installs the bundled data
/// final result = engine.runFile('recitation.mp3');  // needs the CTC model
/// for (final w in result.words) {
///   print('${w.text} ${w.start} - ${w.end}');
/// }
/// engine.close();
/// ```
library;
export 'src/assets.dart' show QrttAssets;
export 'src/bindings.dart' show QrttBindings;
export 'src/engine.dart' show QrttEngine, QrttException, QrttResult, QrttWord;
export 'src/install.dart' show QrttData;
export 'src/model.dart' show QrttModel;
export 'src/qrtt.dart' show Qrtt;
