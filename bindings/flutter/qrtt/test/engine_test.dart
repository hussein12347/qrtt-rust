// Runs the bundled engine on a real recitation.
//
//   LD_LIBRARY_PATH=native/linux-x64 QRTT_TEST_AUDIO=file.mp3 \
//   QRTT_TEST_MODEL=/path/to/zipformer_p_arabic_v3.int8.onnx flutter test
//
import 'dart:io';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_test/flutter_test.dart';
import 'package:qrtt/qrtt.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('the library loads and speaks ABI 1', () {
    final b = QrttBindings.open(libraryPath: 'native/linux-x64/libqrtt_vad.so');
    expect(b.abiVersion(), 1);
    expect(b.engineVersion, isNotEmpty);
  });

  test('the bundled assets are part of the package', () async {
    final tokens = await rootBundle.loadString('assets/data/onnx/tokens.txt');
    expect(tokens.trim().split('\n').length, greaterThan(50));
    for (final asset in QrttAssets.files.keys) {
      final data = await rootBundle.load(asset);
      expect(data.lengthInBytes, greaterThan(0), reason: asset);
    }
  });

  test('bundled data + a real model transcribe a file', () {
    final audio = Platform.environment['QRTT_TEST_AUDIO'];
    final model = Platform.environment['QRTT_TEST_MODEL'];
    if (audio == null || model == null) {
      // No model or audio supplied: the library and asset checks still ran.
      return;
    }
    final data = Directory.systemTemp.createTempSync('qrtt_data');
    for (final entry in QrttAssets.files.entries) {
      final target = File('${data.path}/${entry.value}');
      target.parent.createSync(recursive: true);
      File(entry.key).copySync(target.path);
    }
    final engine = QrttEngine.open(
      dataDir: data.path,
      modelPath: model,
      libraryPath: 'native/linux-x64/libqrtt_vad.so',
    );
    try {
      final result = engine.runFile(audio);
      final words = result.words;
      expect(words, isNotEmpty);
      for (final word in words) {
        expect(word.end, greaterThanOrEqualTo(word.start));
        expect(word.text.trim(), isNotEmpty);
      }
      // ignore: avoid_print
      print('${words.length} words, first ${words.first}, last ${words.last}');
    } finally {
      engine.close();
    }
  });
}
