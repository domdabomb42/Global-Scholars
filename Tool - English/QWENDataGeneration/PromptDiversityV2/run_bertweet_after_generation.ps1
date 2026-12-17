# Resume the V2 Qwen run, then train and evaluate BERTweet binary only.
# Run from any directory. Every stage stops the script if its command fails.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$modelCode = Join-Path $projectRoot 'Tool - English\ModelCode\PromptDiversityV2'

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python virtual environment not found: $python"
}

function Invoke-PythonStage {
    param([string]$ScriptPath, [string[]]$StageArguments)
    Write-Host "`nRunning: $ScriptPath $($StageArguments -join ' ')" -ForegroundColor Cyan
    & $python -X utf8 $ScriptPath @StageArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Stage failed with exit code $LASTEXITCODE`: $ScriptPath"
    }
}

Invoke-PythonStage (Join-Path $PSScriptRoot 'generationCode\run.py') @(
    'generate', '--dataset', 'all', '--batch-size', '10', '--seed', '42')
Invoke-PythonStage (Join-Path $PSScriptRoot 'generationCode\finalize.py') @()

# Ollama normally keeps the Qwen model loaded briefly; release VRAM before BERTweet.
$loadedModels = & ollama ps
if ($LASTEXITCODE -ne 0) {
    throw 'Could not check Ollama before GPU training'
}
if ($loadedModels -match 'qwen3\.5:4b') {
    & ollama stop qwen3.5:4b
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not unload qwen3.5:4b from Ollama before GPU training'
    }
}

Invoke-PythonStage (Join-Path $modelCode 'trainingCode\train.py') @(
    '--model', 'BERTweet', '--learning-rates', '1e-5,2e-5,3e-5', '--seeds', '42',
    '--max-epochs', '5', '--eval-steps', '100', '--checkpoint-steps', '100',
    '--patience', '3', '--early-stopping-threshold', '0.001')

Invoke-PythonStage (Join-Path $modelCode 'evaluationCode\evaluate.py') @(
    '--model', 'BERTweet', '--checkpoint', 'best_loss')

foreach ($rate in @('1e-05', '2e-05', '3e-05')) {
    Invoke-PythonStage (Join-Path $modelCode 'poolingCode\evaluate_pools.py') @(
        '--model', 'BERTweet', '--run', "lr_${rate}_seed_42", '--checkpoint', 'best_loss')
}

Invoke-PythonStage (Join-Path $modelCode 'evaluationCode\evaluate_external_llms.py') @()
Write-Host "`nQwen generation, BERTweet training, language evaluation, pooling, and Gemini/ChatGPT comparison completed." -ForegroundColor Green
