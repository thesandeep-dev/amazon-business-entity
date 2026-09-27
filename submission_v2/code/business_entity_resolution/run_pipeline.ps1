$ErrorActionPreference = "Stop"

$packageRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$python = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $python) {
    throw "Python was not found on PATH. Create a Python 3.12 environment and install requirements.txt first."
}

$datasetRoot = if ([string]::IsNullOrWhiteSpace($env:DATASET_DIR)) {
    Join-Path $packageRoot "dataset"
} else {
    (Resolve-Path $env:DATASET_DIR).Path
}
$env:DATASET_DIR = $datasetRoot
$requiredRawFiles = @(
    "train\train_source1.tsv",
    "train\train_source2.tsv",
    "train\train_source3.tsv",
    "train\train_ground_truth.tsv",
    "test\test_source1.tsv",
    "test\test_source2.tsv",
    "test\test_source3.tsv"
)
$missing = @($requiredRawFiles | Where-Object { -not (Test-Path (Join-Path $datasetRoot $_)) })
if ($missing.Count -gt 0) {
    throw "Official challenge data is missing under $datasetRoot. Missing: $($missing -join ', ')"
}

$codeRoot = Join-Path $packageRoot "code\business_entity_resolution"
& $python.Source (Join-Path $codeRoot "prepare_data.py")
& $python.Source (Join-Path $codeRoot "blocking.py") --split train
& $python.Source (Join-Path $codeRoot "blocking.py") --split test
& $python.Source (Join-Path $codeRoot "train_baseline.py")
& $python.Source (Join-Path $codeRoot "infer.py")
& $python.Source (Join-Path $codeRoot "validate_submission.py") `
    --matching (Join-Path $packageRoot "output\matching_results.tsv") `
    --candidate (Join-Path $packageRoot "output\candidate_pairs.tsv") `
    --test-dir (Join-Path $datasetRoot "test")
