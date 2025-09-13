# scripts\setup_env.ps1
param(
  [string]$Py = "py",
  [string]$PyVer = "-3.13",
  [string]$VenvPath = ".venv"
)

Write-Host "==> Creating venv at $VenvPath"
& $Py $PyVer -m venv $VenvPath

Write-Host "==> Activating venv"
$activate = Join-Path $VenvPath "Scripts\Activate.ps1"
. $activate

Write-Host "==> Upgrading pip, setuptools, wheel"
python -m pip install --upgrade pip setuptools wheel

Write-Host "==> Showing versions"
python -V
pip -V

Write-Host "==> Installing pinned, wheel-only deps (no source builds)"
# Use only prebuilt wheels and be verbose so we can see progress
$pkgs = @(
  "numpy==2.3.3",
  "pandas==2.3.2",
  "scikit-learn==1.7.2"
)
pip install --only-binary=:all: -v $pkgs

Write-Host "==> Freeze to requirements.lock (non-authoritative)"
pip freeze | Out-File -Encoding ASCII "requirements.lock"

Write-Host "==> Import smoke test"
python -c "import numpy, pandas, sklearn; print('OK', 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'sklearn', sklearn.__version__)"

Write-Host "==> Done. To use this venv later in this shell:"
Write-Host ". $((Join-Path $VenvPath "Scripts\Activate.ps1"))"
