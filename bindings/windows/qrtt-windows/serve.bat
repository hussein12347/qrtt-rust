@echo off
rem Starts the local HTTP server for the web package and the Flutter app.
setlocal
set HERE=%~dp0
set ORT_DYLIB_PATH=%HERE%lib\onnxruntime.dll
set ONNX_NUM_THREADS=1
if "%~1"=="" (set PORT=8787) else (set PORT=%~1)
"%HERE%bin\qrtt_vad.exe" --serve --port %PORT% --data-dir "%HERE%bin\data"
