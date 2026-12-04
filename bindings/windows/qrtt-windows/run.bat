@echo off
rem run.bat recitation.mp3 [outdir]
setlocal
set HERE=%~dp0
set ORT_DYLIB_PATH=%HERE%onnxruntime.dll
set ONNX_NUM_THREADS=1
if "%~1"=="" (
  echo usage: run.bat recitation.mp3 [outdir]
  pause
  exit /b 1
)
if "%~2"=="" (set OUT=%HERE%out) else (set OUT=%~2)
if not exist "%HERE%data\onnx\zipformer_p_arabic_v3.int8.onnx" (
  echo Models are missing. Run fetch.bat first.
  pause
  exit /b 1
)
"%HERE%qrtt_vad.exe" --audio "%~1" --export-dir "%OUT%" --data-dir "%HERE%data"
echo.
echo artifacts are in %OUT%
pause
