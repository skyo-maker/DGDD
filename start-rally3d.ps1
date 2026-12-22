param([int]$Port = 8765, [switch]$NoBrowser, [switch]$CheckGPU,
      [ValidateSet("auto", "cpu", "cuda")][string]$Device)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (!$CheckGPU -and $Port -gt 0) {
    $replayUrl = "http://127.0.0.1:$Port/"
    try {
        $catalog = Invoke-RestMethod -Uri ($replayUrl + "api/sessions") -TimeoutSec 2
        if ($catalog.PSObject.Properties["sessions"] -and $catalog.PSObject.Properties["videos"]) {
            Write-Output "Rally 3D is already running at $replayUrl"
            if ($Device) { Write-Output "Restart the existing server to change the inference device." }
            if (!$NoBrowser) { Start-Process $replayUrl }
            exit 0
        }
    } catch {
        # No existing local workspace is listening on the requested port.
    }
}
$interpreters = @()
if ($env:RALLY3D_PYTHON) { $interpreters += $env:RALLY3D_PYTHON }
$interpreters += @(".venv\Scripts\python.exe", "$env:USERPROFILE\Anaconda3\envs\omni\python.exe", "python")
foreach ($candidate in $interpreters) {
    $interpreter = Get-Command $candidate -ErrorAction SilentlyContinue
    if (!$interpreter) { continue }
    try {
        # Windows PowerShell 5 can turn redirected Python stderr into a
        # terminating NativeCommandError when probing an incompatible runtime.
        & $interpreter.Source -c "from rally3d.runtime import use_local_runtime; use_local_runtime()" 2>$null
    } catch {
        continue
    }
    if ($LASTEXITCODE -ne 0) { continue }
    if ($CheckGPU) {
        & $interpreter.Source -m rally3d check-gpu
        exit $LASTEXITCODE
    }
    $launchArgs = @("-m", "rally3d", "serve", "--port", "$Port")
    if ($Device) { $launchArgs += @("--device", $Device) }
    if (!$NoBrowser) { $launchArgs += "--open" }
    & $interpreter.Source @launchArgs
    exit $LASTEXITCODE
}
Write-Error "Install rally3d/requirements.txt or set RALLY3D_PYTHON to a compatible Python executable."
