param(
    [string]$Python = 'python',
    [int]$Port = 8002
)

$ErrorActionPreference = 'Stop'
$env:SVM_BACKEND = 'joblib'
$env:SVM_MODEL_DIR = Join-Path $PSScriptRoot 'models'
if (-not (Test-Path -LiteralPath (Join-Path $env:SVM_MODEL_DIR 'svm_model.joblib'))) {
    throw 'The trained Joblib model is missing from the models directory.'
}
& $Python -B -m uvicorn main:app --app-dir $PSScriptRoot --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
