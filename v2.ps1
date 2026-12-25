param([Parameter(Position=0)][string]$Task='help',[Parameter(ValueFromRemainingArguments=$true)][string[]]$Options)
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
        'full' { & $python -B -u -X utf8 train_launch.py full }
        'python' { & $python -B -u -X utf8 @Options }
        'download' { & $python -B -u -X utf8 download_qwen.py }
        'cache' { & $python -B -u -X utf8 validation_cache.py training }
        'validation' { & $python -B -u -X utf8 validation_cache.py validation }
        'test' { & $python -B -u -X utf8 validation_cache.py test }
        default { throw 'Choose python, download, cache, validation, test, pilot or full' }
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
