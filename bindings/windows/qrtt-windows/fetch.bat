@echo off
rem Downloads the CTC model (72.7 MB). The data files and the VAD model are already in data\.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0fetch.ps1"
pause
