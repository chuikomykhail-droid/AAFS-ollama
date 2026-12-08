# Ollama without the installer: everything on D:, nothing on C:.
#   powershell -ExecutionPolicy Bypass -File scripts\setup_ollama.ps1
# Downloads (resumable) the portable Ollama build, starts the server with models stored on D:,
# and pulls the two models the agent uses. Run it again any time to just start the server.
param(
    [string]$Dir = 'D:\Soft\ollama',
    [string]$Version = 'v0.40.21',
    [string[]]$Models = @('qwen3:4b-instruct-2507-q4_K_M', 'embeddinggemma:300m')
)
$ErrorActionPreference = 'Stop'
$zip = "D:\Soft\ollama-dl\ollama-windows-amd64.zip"
$exe = Join-Path $Dir 'ollama.exe'

if (-not (Test-Path $exe)) {
    New-Item -ItemType Directory -Force (Split-Path $zip) | Out-Null
    # -C - resumes a partial download
    curl.exe -L -C - -o $zip "https://github.com/ollama/ollama/releases/download/$Version/ollama-windows-amd64.zip"
    Expand-Archive -Force $zip $Dir
}

$env:OLLAMA_MODELS = Join-Path $Dir 'models'          # models on D:, not in %USERPROFILE%\.ollama
$env:OLLAMA_FLASH_ATTENTION = '1'                      # needed for the 8-bit KV cache below
$env:OLLAMA_KV_CACHE_TYPE = 'q8_0'                     # halves the context memory: more layers fit on a 4 GB GPU
try { Invoke-RestMethod http://127.0.0.1:11434/api/version | Out-Null }
catch {
    Start-Process -WindowStyle Minimized $exe 'serve'
    Start-Sleep 3
}
foreach ($m in $Models) { & $exe pull $m }
& $exe list
