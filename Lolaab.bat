@echo off
rem Start Lolaab in the background (no console). Log: %APPDATA%\Lolaab\lolaab.log
cd /d "%~dp0"
set "PATH=%LOCALAPPDATA%\Programs\Ollama;%PATH%"
start "" /B ".venv\Scripts\pythonw.exe" -m lolaab
