#!/usr/bin/env bash
set -euo pipefail
VENV="${1:-.venv}"
cd "$(dirname "$0")/.."
python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
pip install --only-binary=:all: -r requirements.txt
python - << 'PY'
import numpy, pandas, sklearn
print("OK", "numpy", numpy.__version__, "pandas", pandas.__version__, "sklearn", sklearn.__version__)
PY
