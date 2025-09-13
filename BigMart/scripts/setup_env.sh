#!/usr/bin/env bash
set -euo pipefail
VENV="${1:-.venv}"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
pip install --only-binary=:all: -v numpy==2.3.3 pandas==2.3.2 scikit-learn==1.7.2
python - << 'PY'
import numpy, pandas, sklearn
print("OK", "numpy", numpy.__version__, "pandas", pandas.__version__, "sklearn", sklearn.__version__)
PY
