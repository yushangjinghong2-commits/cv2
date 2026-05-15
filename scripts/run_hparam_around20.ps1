$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

python .\cv_hw2_project\scripts\sweep_classification_hparams.py `
  --preset around20 `
  --models c1 c2
