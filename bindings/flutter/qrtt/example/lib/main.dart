import 'package:flutter/material.dart';
import 'package:qrtt/qrtt.dart';

void main() => runApp(const QrttExampleApp());

class QrttExampleApp extends StatelessWidget {
  const QrttExampleApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'qrtt',
      theme: ThemeData(useMaterial3: true),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _modelController = TextEditingController();
  final _audioController = TextEditingController();
  QrttEngine? _engine;
  List<QrttWord> _words = const [];
  String _status = 'Idle';
  double _download = 0;
  bool _busy = false;

  @override
  void dispose() {
    _engine?.close();
    _modelController.dispose();
    _audioController.dispose();
    super.dispose();
  }

  Future<void> _fetchModel() async {
    setState(() {
      _busy = true;
      _status = 'Downloading the model (70 MB)';
    });
    try {
      final file = await QrttModel.download(
        into: await QrttData.modelDirectory(),
        onProgress: (received, total) {
          setState(() => _download = total == null || total == 0 ? 0 : received / total);
        },
      );
      _modelController.text = file.path;
      setState(() => _status = 'Model ready at ${file.path}');
    } catch (e) {
      setState(() => _status = 'Download failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  Future<void> _transcribe() async {
    setState(() {
      _busy = true;
      _status = 'Loading the engine';
      _words = const [];
    });
    try {
      // Two ways to supply the model: a path the user has, or an asset the app
      // bundles (Qrtt.open(modelAsset: 'assets/models/zipformer_p_arabic_v3.int8.onnx')).
      final engine = _engine ??= await Qrtt.open(
        modelPath: _modelController.text.trim().isEmpty ? null : _modelController.text.trim(),
      );
      setState(() => _status = 'Transcribing');
      final result = engine.runFile(_audioController.text.trim());
      setState(() {
        _words = result.words;
        _status = '${_words.length} words';
      });
    } on QrttException catch (e) {
      setState(() => _status = e.message);
    } catch (e) {
      setState(() => _status = '$e');
    } finally {
      setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('qrtt example')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            TextField(
              controller: _modelController,
              decoration: const InputDecoration(
                labelText: 'Model file (leave empty for the default location)',
                hintText: '/path/to/zipformer_p_arabic_v3.int8.onnx',
              ),
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                OutlinedButton(
                  onPressed: _busy ? null : _fetchModel,
                  child: const Text('Download model'),
                ),
                const SizedBox(width: 12),
                if (_download > 0 && _download < 1)
                  Expanded(child: LinearProgressIndicator(value: _download)),
              ],
            ),
            const SizedBox(height: 16),
            TextField(
              controller: _audioController,
              decoration: const InputDecoration(
                labelText: 'Audio file',
                hintText: '/path/to/recitation.mp3',
              ),
            ),
            const SizedBox(height: 16),
            FilledButton(
              onPressed: _busy ? null : _transcribe,
              child: const Text('Transcribe'),
            ),
            const SizedBox(height: 8),
            Text(_status),
            const SizedBox(height: 8),
            Expanded(
              child: ListView.builder(
                itemCount: _words.length,
                itemBuilder: (context, i) {
                  final w = _words[i];
                  return ListTile(
                    dense: true,
                    title: Text(w.text),
                    subtitle: Text('${w.start.toStringAsFixed(3)}s - ${w.end.toStringAsFixed(3)}s'),
                    trailing: Text(w.ayah == null ? '' : '${w.surah}:${w.ayah}'),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
