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
        'pilot' { & $python -B -u -X utf8 train_launch.py pilot }
        'train-dashboard' { & $python -B -u -X utf8 train_launch.py view }
        'dashboard' { & $python -B -u -X utf8 cache_dashboard.py @Options }
        'cache' { & $python -B -u -X utf8 cache_dashboard.py --start }
        'download' { & $python -B -X utf8 download_qwen.py }
        'python' { & $python -B -X utf8 @Options }
        default {
            if ($Options.Count -eq 1 -and $Options[0] -eq 'train' -and
                $Task.TrimStart('/') -in @('pause','release','resume','stop','retry','status')) {
                & $python -B -u -X utf8 train_launch.py ($Task.TrimStart('/').ToLowerInvariant())
            } else {
                & $python -B -u -X utf8 control.py $Task @Options
            }
        }
    }
    if ($LASTEXITCODE) {throw "V2 command exited with $LASTEXITCODE"}
} finally { Pop-Location }
