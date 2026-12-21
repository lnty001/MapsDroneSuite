@echo off
REM MapsDrone Suite launcher for Windows. First run creates a virtual environment and installs dependencies.
cd /d "%~dp0"
if not exist .venv (
  echo Setting up MapsDrone Suite, please wait...
  py -3 -m venv .venv || python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  where nvidia-smi >nul 2>nul && pip install cupy-cuda12x
) else (
  call .venv\Scripts\activate.bat
)
python -m mapsdrone %*
