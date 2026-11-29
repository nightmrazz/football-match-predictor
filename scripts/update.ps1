$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$log = Join-Path $root "reports\update.log"
$py = Join-Path $root ".venv\Scripts\python.exe"
# Python writes UTF-8; cmd appends its bytes as-is (PowerShell 5.1's *>> would write UTF-16 into the same file).
$env:PYTHONIOENCODING = "utf-8"
"=== $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
cmd /c "`"$py`" -m src.data_loader update >> `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) { "UPDATE FAILED (exit $LASTEXITCODE)" | Out-File $log -Append -Encoding utf8; exit 1 }
cmd /c "`"$py`" -m pytest -q -p no:warnings >> `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) { "TESTS FAILED (exit $LASTEXITCODE)" | Out-File $log -Append -Encoding utf8; exit 1 }
cmd /c "`"$py`" -m src.journal >> `"$log`" 2>&1"
