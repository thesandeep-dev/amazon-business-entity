$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Expected .venv\Scripts\python.exe. Create/activate the project environment first."
}

$python = (Resolve-Path ".\.venv\Scripts\python.exe").Path
$datasetDir = if ([string]::IsNullOrWhiteSpace($env:DATASET_DIR)) {
    (Resolve-Path ".\official_dataset").Path
} else {
    (Resolve-Path $env:DATASET_DIR).Path
}
$env:DATASET_DIR = $datasetDir

& $python ".\src\prepare_data.py"
& $python ".\src\blocking.py" --split train
& $python ".\src\blocking.py" --split test
& $python ".\src\train_baseline.py"
& $python ".\src\infer.py"
& $python ".\utils\validate_submission.py" `
    --matching ".\submission\output\matching_results.tsv" `
    --candidate ".\submission\output\candidate_pairs.tsv" `
    --test-dir (Join-Path $datasetDir "test")