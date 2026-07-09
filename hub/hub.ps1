# Levanta el hub + apps de experimentos + MLflow usando el python del entorno .conda.
# Uso:
#   .\hub\hub.ps1                 # todo el stack
#   .\hub\hub.ps1 --no-mlflow
#   .\hub\hub.ps1 --only m1
$python = Join-Path $PSScriptRoot "..\.conda\python.exe"
& $python (Join-Path $PSScriptRoot "run.py") @args
