param([Parameter(Position=0)][string]$Task='status',[Parameter(ValueFromRemainingArguments=$true)][string[]]$Options)
$ErrorActionPreference='Stop'
$env:HF_HOME=Join-Path $PSScriptRoot '.cache/huggingface'
$env:TORCH_HOME=Join-Path $PSScriptRoot '.cache/torch'
$env:UV_CACHE_DIR=Join-Path $PSScriptRoot '.cache/uv'
$env:TORCHINDUCTOR_CACHE_DIR=Join-Path $PSScriptRoot '.cache/inductor'
$env:TRITON_CACHE_DIR=Join-Path $PSScriptRoot '.cache/triton'
$python=Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
Push-Location $PSScriptRoot
try {
    switch ($Task) {
        'download' { & $python -B -X utf8 download_qwen.py }
        'python' { & $python -B -X utf8 @Options }
        default { & $python -B -u -X utf8 control.py $Task @Options }
    }
    if ($LASTEXITCODE) {throw "V2 command exited with $LASTEXITCODE"}
} finally { Pop-Location }
