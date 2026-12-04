@echo off
rem Waits for the engine to bind, then opens the page. Called by serve.bat.
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:%1/
