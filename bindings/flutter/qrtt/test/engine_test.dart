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

  test('a model bundled as an asset is copied once and reused', () async {
    final dir = Directory.systemTemp.createTempSync('qrtt_asset');
    // The VAD model stands in for the CTC model here: same copy path, 1.3 MB
    // instead of 72.7 MB.
    const key = 'assets/models/silero_vad_half.onnx';
    final first = await QrttData.installModelFromAsset(key, into: dir);
    expect(await first.exists(), isTrue);
    final firstLength = await first.length();
    expect(firstLength, greaterThan(1000000));
    final marker = File('${dir.path}/.qrtt-model-asset');
    expect((await marker.readAsString()).trim(), key);

    // Second call must not copy again: touch the file and check it survives.
    await first.writeAsBytes([1, 2, 3], flush: true);
    final second = await QrttData.installModelFromAsset(key, into: dir);
    expect(await second.length(), 3);
    // A different asset key re-installs.
    final third = await QrttData.installModelFromAsset('assets/data/onnx/tokens.txt', into: dir);
    expect(await third.length(), isNot(3));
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
