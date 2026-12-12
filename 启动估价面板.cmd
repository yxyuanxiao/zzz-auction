@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\pythonw.exe" (
  echo 请先按 README.md 安装虚拟环境和依赖。
  pause
  exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" -X utf8 "%~dp0panel.py"
if errorlevel 1 pause
