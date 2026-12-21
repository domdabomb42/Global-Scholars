param([switch]$Execute)

$workspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$modelRoot = (Resolve-Path -LiteralPath (Join-Path $workspace 'Tool - English\ModelCode')).Path
$keep = @(
    '5class\run\epochs_2_2_3_seed_42_3a8e491aed01_ae198c1c2f48_fc394e289f19\BERTweet\model\model.safetensors'
    '5class\run\epochs_2_2_3_seed_42_3a8e491aed01_ae198c1c2f48_fc394e289f19\DeBERTa\model\model.safetensors'
    '5class\run\epochs_3_3_5_seed_42_3a8e491aed01_b5c0d37db7b0_fc394e289f19_clean_1dc866bf5877_es2\mBERT\model\model.safetensors'
    'PromptDiversityV2\fourClassCombined\run\seed_42_3a8e491aed01_fc394e289f19\BERTweet\model\model.safetensors'
    'PromptDiversityV2\fourClassCombined\run\seed_42_3a8e491aed01_fc394e289f19\DeBERTa\model\model.safetensors'
    'PromptDiversityV2\fourClassMBERT\run\seed_42_3a8e491aed01_fc394e289f19\mBERT\model\model.safetensors'
)
$checkpointNames = @('model.safetensors', 'optimizer.pt', 'scheduler.pt')
$files = @()
foreach ($subdir in @('5class', 'PromptDiversityV2')) {
    $files += Get-ChildItem -LiteralPath (Join-Path $modelRoot $subdir) -Recurse -File |
        Where-Object { $_.Name -in $checkpointNames -and $_.FullName -notlike '*\.venv\*' }
}
$targets = @($files | Where-Object {
    $relative = $_.FullName.Substring($modelRoot.Length + 1)
    $relative -notin $keep
})
foreach ($file in $targets) {
    $resolved = (Resolve-Path -LiteralPath $file.FullName).Path
    if (-not $resolved.StartsWith($modelRoot + [IO.Path]::DirectorySeparatorChar,
                                  [StringComparison]::OrdinalIgnoreCase)) {
        throw "Checkpoint path escaped model directory: $resolved"
    }
    if ($file.Name -notin $checkpointNames) { throw "Unexpected filename: $resolved" }
}
$bytes = ($targets | Measure-Object Length -Sum).Sum
$targets | ForEach-Object {
    '{0:N0} MB  {1}' -f ($_.Length / 1MB), $_.FullName.Substring($modelRoot.Length + 1)
}
'Found {0} obsolete checkpoint files; approximately {1:N2} GB.' -f $targets.Count, ($bytes / 1GB)
if (-not $Execute) {
    'Preview only. Rerun with -Execute to delete exactly the files listed above.'
    exit 0
}
if ($targets.Count -eq 0) {
    'No obsolete checkpoint files remain.'
    exit 0
}
if ($targets.Count -ne 21) {
    throw "Expected 21 obsolete checkpoint files, found $($targets.Count). Review the list before updating this script."
}
foreach ($file in $targets) { Remove-Item -LiteralPath $file.FullName -Force }
'Removed {0} obsolete checkpoint files.' -f $targets.Count
$smokePartial = Join-Path $workspace 'global_scholars_experiments\outputs\smoke\neural\hierarchical\best.pt'
if (Test-Path -LiteralPath $smokePartial) {
    $resolvedPartial = (Resolve-Path -LiteralPath $smokePartial).Path
    if (-not $resolvedPartial.StartsWith($workspace + [IO.Path]::DirectorySeparatorChar,
                                          [StringComparison]::OrdinalIgnoreCase)) {
        throw "Smoke checkpoint path escaped workspace: $resolvedPartial"
    }
    Remove-Item -LiteralPath $resolvedPartial -Force
    'Removed incomplete neural smoke checkpoint.'
}
