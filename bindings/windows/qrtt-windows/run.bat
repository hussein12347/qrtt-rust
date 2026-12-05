@echo off
rem run.bat <audio file> [export dir]
setlocal
set HERE=%~dp0
set ORT_DYLIB_PATH=%HERE%lib\onnxruntime.dll
set ONNX_NUM_THREADS=1
if "%~2"=="" (set OUT=%HERE%out) else (set OUT=%~2)
"%HERE%bin\qrtt_vad.exe" --audio "%~1" --export-dir "%OUT%" --data-dir "%HERE%bin\data"
