$ErrorActionPreference = "Stop"
python make_demo.py
if ($LASTEXITCODE -ne 0) { throw "Could not make the demo input" }
python -m shelf_audit replay --config configs/demo.json --frames data/demo.jsonl --output runs/demo
if ($LASTEXITCODE -ne 0) { throw "The demo did not finish" }