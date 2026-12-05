@echo off
rem Starts the local engine with its built-in page, then opens it in the browser.
setlocal
set HERE=%~dp0
set ORT_DYLIB_PATH=%HERE%onnxruntime.dll
set ONNX_NUM_THREADS=1
if "%~1"=="" (set PORT=8787) else (set PORT=%~1)
if not exist "%HERE%data\onnx\zipformer_p_arabic_v3.int8.onnx" (
  echo Models are missing. Run fetch.bat first.
  pause
  exit /b 1
)
start "" /min "%~dp0open.bat" %PORT%
"%HERE%qrtt_vad.exe" --serve --port %PORT% --data-dir "%HERE%data" --home "%HERE%qhome"
echo.
echo server stopped.
pause
