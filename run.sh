#!/usr/bin/env bash
# MapsDrone Suite launcher for Linux / macOS
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  command -v nvidia-smi >/dev/null && pip install cupy-cuda12x || true
else
  . .venv/bin/activate
fi
python -m mapsdrone "$@"
