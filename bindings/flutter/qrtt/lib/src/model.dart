import 'dart:io';

/// The CTC model. It is the one file this package does not bundle: it is 70 MB
/// and published by its own project, so the app supplies the path or downloads
/// it once.
class QrttModel {
  QrttModel._();

  static const String fileName = 'zipformer_p_arabic_v3.int8.onnx';

  /// Where to download it. Put this link in your app's install notes.
  static const String url =
      'https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx';

  /// Size of the published file, for a progress bar before the server answers.
  static const int expectedBytes = 72705392;

  /// Downloads the model into [into] and returns the file. Pass [onProgress] to
  /// show progress; it reports bytes received and the total when known.
  static Future<File> download({
    required Directory into,
    void Function(int received, int? total)? onProgress,
  }) async {
    await into.create(recursive: true);
    final target = File('${into.path}/$fileName');
    final partial = File('${into.path}/$fileName.part');

    final client = HttpClient();
    try {
      final request = await client.getUrl(Uri.parse(url));
      request.followRedirects = true;
      final response = await request.close();
      if (response.statusCode != 200) {
        throw HttpException('model download failed: HTTP ${response.statusCode}', uri: Uri.parse(url));
      }
      final total = response.contentLength > 0 ? response.contentLength : expectedBytes;
      final sink = partial.openWrite();
      var received = 0;
      await for (final chunk in response) {
        sink.add(chunk);
        received += chunk.length;
        onProgress?.call(received, total);
      }
      await sink.close();
      if (await partial.length() < 1000000) {
        throw HttpException(
          'model download looks truncated (${await partial.length()} bytes)',
          uri: Uri.parse(url),
        );
      }
      await partial.rename(target.path);
      return target;
    } finally {
      client.close(force: true);
    }
  }
}
