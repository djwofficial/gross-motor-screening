@echo off
rem Windows + NVIDIA: double-click, pick a recorded video, and it plays in the score window like
rem a live session. Same as: python -m app.ui --video clip.mp4 --device cuda --show-score
rem Or drag a video file onto this file.
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "VIDEO=%~1"
if "%VIDEO%"=="" for /f "usebackq delims=" %%f in (`powershell -NoProfile -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Filter = Videos|*.mp4;*.mov;*.avi;*.mkv;*.m4v|All files|*.*; if ($d.ShowDialog() -eq OK) { $d.FileName }"`) do set "VIDEO=%%f"
if "%VIDEO%"=="" (echo No video picked. & pause & exit /b 0)
echo Video: %VIDEO%
"%PY%" -m app.ui --video "%VIDEO%" --device cuda --show-score
if errorlevel 1 pause
