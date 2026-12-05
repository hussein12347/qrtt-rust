import 'dart:io';

import 'engine.dart';
import 'install.dart';
import 'model.dart';

/// Entry points that do the setup for an app: bundled data, model lookup.
class Qrtt {
  Qrtt._();

  /// Prepares an engine. The bundled reference data and the VAD model are
  /// installed into the app's support directory on the first call, so the only
  /// thing an app supplies is the CTC model file:
  ///
  /// ```dart
  /// final engine = await Qrtt.open(modelPath: '/path/to/zipformer_p_arabic_v3.int8.onnx');
  /// ```
  ///
  /// Three ways to give the app the model:
  ///
  ///  * [modelPath]: a file that already exists on the device.
  ///  * [modelAsset]: an asset key of a model the app bundles in its own assets,
  ///    e.g. `assets/models/zipformer_p_arabic_v3.int8.onnx`. It is copied into the
  ///    support directory once and reused after that.
  ///  * neither: the default location, which is where [QrttModel.download] puts it.
  ///
  /// [dataDir] overrides the bundled data directory, [modelDir] the directory the
  /// asset copy and the default lookup use.
  static Future<QrttEngine> open({
    String? modelPath,
    String? modelAsset,
    String? dataDir,
    Directory? modelDir,
    String qiraat = 'hafs',
    double blankPenalty = 4.0,
    int threads = 1,
    String? libraryPath,
    void Function(String message)? onProgress,
    void Function(int received, int total)? onModelProgress,
  }) async {
    if (modelPath != null && modelAsset != null) {
      throw ArgumentError('pass modelPath or modelAsset, not both');
    }
    final data = dataDir != null ? Directory(dataDir) : await QrttData.install(onProgress: onProgress);
    final String model;
    if (modelPath != null) {
      model = modelPath;
    } else if (modelAsset != null) {
      model = (await QrttData.installModelFromAsset(
        modelAsset,
        into: modelDir,
        onProgress: onModelProgress,
      ))
          .path;
    } else if (modelDir != null) {
      model = '${modelDir.path}/${QrttModel.fileName}';
    } else {
      model = (await QrttData.defaultModelFile()).path;
    }
    if (!File(model).existsSync()) {
      throw QrttException(
        'No model file at $model. Three ways to supply it: pass modelPath, pass '
        'modelAsset for a model your app bundles as an asset, or download it from '
        '${QrttModel.url} with QrttModel.download(into: await QrttData.modelDirectory()).',
      );
    }
    return QrttEngine.open(
      dataDir: data.path,
      modelPath: model,
      qiraat: qiraat,
      blankPenalty: blankPenalty,
      threads: threads,
      libraryPath: libraryPath,
    );
  }
}
