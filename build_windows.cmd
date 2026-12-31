@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Create .venv with Python 3.12 first. See README.md.
  exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements.txt pyinstaller==6.22.3 || exit /b 1
.venv\Scripts\python.exe -m PyInstaller --clean --noconfirm --onedir --windowed --name PatchLens --add-data "patchlens/texture.onnx:patchlens" run.py || exit /b 1
copy LICENSE dist\PatchLens\LICENSE
copy THIRD_PARTY.md dist\PatchLens\THIRD_PARTY.md
