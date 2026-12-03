#!/usr/bin/env bash
# HelmetWatch one-command start for macOS / Linux.
# First run: creates .venv and installs pinned packages. Later runs start in seconds.
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for cand in python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)'; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.11 or 3.12 is required (https://www.python.org/downloads/)." >&2
  exit 1
fi

[ -x .venv/bin/python ] || "$PY" -m venv .venv

if ! cmp -s requirements.txt .venv/installed-requirements.txt; then
  echo "Installing packages (first run takes a few minutes)..."
  .venv/bin/python -m pip install --upgrade pip
  # On Linux the default PyPI torch is the large CUDA build; the CPU build is enough here.
  if [ "$(uname -s)" = "Linux" ]; then
    .venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
  else
    .venv/bin/python -m pip install -r requirements.txt
  fi
  cp requirements.txt .venv/installed-requirements.txt
fi

echo "Starting HelmetWatch on http://127.0.0.1:7860 (Ctrl+C to stop)"
exec .venv/bin/python app.py
