## 0.2.0

- Bundles the engine for Android, Windows x64 and Linux x64, the reference data
  and the Silero VAD model, so an app only supplies the CTC model file.
- `Qrtt.open()` installs the bundled data on first run and finds the model.
- `QrttModel.download()` fetches the CTC model with progress.
- Windows build ships the C++ runtime DLLs the engine needs.

## 0.1.0

- First FFI wrapper: engine handle, `runFile`, `runPcm`, JSON artifacts.
