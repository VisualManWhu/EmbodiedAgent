<#
Laptop: start the Telegram bot.

  .\scripts\laptop_bot.ps1                      # address from last time
  .\scripts\laptop_bot.ps1 -Pi 192.168.178.13   # new address (saved)
  .\scripts\laptop_bot.ps1 -Record D:\rec\take1 # also log command times for a demo video

The token and authorized user ids stay in laptop/telegram_bot_config.txt,
which is never committed. Ctrl+C stops the bot.
#>
param(
    [string]$Pi,
    [string]$Record
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'pi_address.ps1')
$addr = Resolve-PiAddress $Pi
Write-Host "robot address: $addr"

$cmd = @('-u', 'telegram_bot.py')
if ($Record) {
    $cmd += @('--record', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Record))
}

Push-Location (Join-Path $PSScriptRoot '..\laptop')
try {
    & python @cmd
} finally {
    Pop-Location
}
