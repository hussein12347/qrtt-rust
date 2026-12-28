## 0.3.0

- Rebuilt Windows and Android libraries with fixes that make the timings equal to Python's.
- Every qiraat works: the mapping files are now bundled.
- Fixed Windows and Linux app builds, which could not find the native libraries.
- `QrttWord.score` replaces `confidence`, which was always null.
- `threads` defaults to the engine's own default (2), as in Python.
- Removed `QrttResult.quranCaption`; the engine no longer produces that document.
- The Windows C++ runtime DLLs are no longer needed.

## 0.2.2

- Licence corrected. The engine is not MIT: it carries the upstream QuranReciteToText
  covenant, which is free for all end users, forbids commercial use and passes through to
  every derivative. `LICENSE` and the README's licence table now say that, and they are
  explicit about what it means for an app that bundles or downloads the model.

## 0.2.1

- `Qrtt.open(modelAsset: ...)`: an app can bundle the CTC model as one of its own
  assets and the package copies it into the support directory once, so there is no
  download at all. `QrttData.installModelFromAsset` is the underlying call.
- Fixed the bundled data assets being looked up as `assets/...` instead of
  `packages/qrtt/assets/...`, which broke `Qrtt.open()` inside a host app. Both forms
  are tried now.

## 0.2.0

- Bundles the engine for Android, Windows x64 and Linux x64, the reference data
  and the Silero VAD model, so an app only supplies the CTC model file.
- `Qrtt.open()` installs the bundled data on first run and finds the model.
- `QrttModel.download()` fetches the CTC model with progress.
- Windows build ships the C++ runtime DLLs the engine needs.

## 0.1.0

- First FFI wrapper: engine handle, `runFile`, `runPcm`, JSON artifacts.
