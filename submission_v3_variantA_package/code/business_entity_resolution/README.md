# Business Entity Resolution Pipeline

This directory is intended to be placed at `code/business_entity_resolution/`
inside the final archive. The archive root must contain:

```text
code/business_entity_resolution/
dataset/train/
dataset/test/
output/
Documentation_template.md
```

Install the exact direct dependencies from PowerShell at the archive root:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -r .\code\business_entity_resolution\requirements.txt
```

Place the seven official TSV files under `dataset/train/` and `dataset/test/`,
then run the packaged pipeline from the archive root:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& .\.venv\Scripts\Activate.ps1
& .\.venv\Scripts\python.exe -c "import sys; print(sys.version)"
& .\code\business_entity_resolution\run_pipeline.ps1
```

The runner prepares Parquet data, creates train and test candidates, trains the
LightGBM model, persists and loads the validation threshold, writes
`output/matching_results.tsv` and `output/candidate_pairs.tsv`, and runs the
packaged validator. It stops before processing when official data is missing;
training and inference also fail if their required Parquet, model, or threshold
artifacts are missing.

Optional settings:

```powershell
$env:DUCKDB_TEMP_DIR = (Join-Path (Get-Location) "duckdb_tmp")
$env:DUCKDB_MEMORY_LIMIT = "8GB"
```

Do not include `.venv`, `dataset`, `data_processed`, `models`, `duckdb_tmp`,
`__pycache__`, or other generated artifacts in the submission ZIP. Create the
archive from the repository after real outputs have been generated with:

```powershell
$staging = Join-Path $env:TEMP "amazon_ml_submission_package"
Remove-Item $staging -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $staging -Force | Out-Null
Copy-Item .\submission\code $staging -Recurse
Copy-Item .\submission\docs $staging -Recurse
Copy-Item .\submission\output $staging -Recurse
Copy-Item .\submission\Documentation_template.md $staging -Force
Get-ChildItem $staging -Directory -Recurse -Force |
	Where-Object { $_.Name -in @(".venv", "__pycache__", "dataset", "data_processed", "models", "duckdb_tmp") } |
	Remove-Item -Recurse -Force
Get-ChildItem $staging -File -Recurse -Force |
	Where-Object { $_.Extension -in @(".pyc", ".pyo", ".parquet") } |
	Remove-Item -Force
Compress-Archive -Path (Join-Path $staging "*") -DestinationPath .\submission.zip -Force
Remove-Item $staging -Recurse -Force
```