<#
Laptop: start the detector (YOLO + AprilTag localization + navigation).

  .\scripts\laptop_detector.ps1                      # address from last time
  .\scripts\laptop_detector.ps1 -Pi 192.168.178.13   # new address (saved)
  .\scripts\laptop_detector.ps1 -Record D:\rec\take1 # also record for a demo video
  .\scripts\laptop_detector.ps1 -- --no-pan-aim      # extra detector arguments

Start the robot first (scripts/pi_launch.sh on the Pi). Press q in a window,
or Ctrl+C here, to stop.
#>
param(
    [string]$Pi,
    [string]$Record,
    [switch]$NoCheck,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Extra
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'pi_address.ps1')
$addr = Resolve-PiAddress $Pi

if (-not $NoCheck) {
    try {
        $null = Invoke-WebRequest "http://${addr}:9091/status" -TimeoutSec 3 -UseBasicParsing
    } catch {
        Write-Warning "robot at $addr is not answering on port 9091 - is it launched? (starting anyway; -NoCheck skips this test)"
    }
}

$cmd = @('-u', 'laptop_detector.py', '--pi', $addr, '--slam',
         '--cam-height', '0.15', '--conf', '0.5', '--gate-radius', '0.8',
         '--tentative-stale-sec', '60', '--confirm-min-obs', '3',
         '--miss-prune', '12')
if ($Record) {
    $cmd += @('--record', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Record))
}
if ($Extra) { $cmd += $Extra }

Push-Location (Join-Path $PSScriptRoot '..\laptop')
try {
    Write-Host "python $($cmd -join ' ')"
    & python @cmd
} finally {
    Pop-Location
}
