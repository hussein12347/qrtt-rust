@echo off
rem run.bat <audio file> [export folder] [qiraat]
setlocal
set HERE=%~dp0
set ORT_DYLIB_PATH=%HERE%bin\onnxruntime.dll
if "%~2"=="" (set OUT=%HERE%out) else (set OUT=%~2)
if "%~3"=="" (set QIRAAT=hafs) else (set QIRAAT=%~3)
"%HERE%bin\qrtt_vad.exe" --audio "%~1" --export-dir "%OUT%" --data-dir "%HERE%data" --qiraat "%QIRAAT%"
