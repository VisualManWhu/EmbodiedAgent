# Shared by the laptop start scripts: one place holds the robot's address.
#
# The address lives in laptop/telegram_bot_config.txt (PI_IP=...), the file
# the bot already reads. Passing -Pi to either start script saves it there,
# so the next start of either one needs no argument.

$script:ConfigPath = Join-Path $PSScriptRoot '..\laptop\telegram_bot_config.txt'

function Get-PiAddress {
    if (-not (Test-Path $script:ConfigPath)) { return $null }
    foreach ($line in [IO.File]::ReadAllLines($script:ConfigPath)) {
        if ($line -match '^\s*PI_IP\s*=\s*(\S+)') { return $Matches[1] }
    }
    return $null
}

function Set-PiAddress([string]$Address) {
    if ($Address -notmatch '^\d{1,3}(\.\d{1,3}){3}$') {
        throw "not an IPv4 address: $Address"
    }
    if (-not (Test-Path $script:ConfigPath)) {
        throw "missing $script:ConfigPath (copy telegram_bot_config.example.txt and fill it in)"
    }
    $found = $false
    $lines = foreach ($line in [IO.File]::ReadAllLines($script:ConfigPath)) {
        if ($line -match '^\s*PI_IP\s*=') { $found = $true; "PI_IP=$Address" }
        else { $line }
    }
    if (-not $found) { $lines = @($lines) + "PI_IP=$Address" }
    # UTF-8 without BOM: the bot's parser would read a BOM into the first key
    [IO.File]::WriteAllLines($script:ConfigPath, [string[]]$lines,
                             (New-Object Text.UTF8Encoding($false)))
}

function Resolve-PiAddress([string]$Address) {
    if ($Address) {
        if ($Address -ne (Get-PiAddress)) {
            Set-PiAddress $Address
            Write-Host "robot address saved: $Address"
        }
        return $Address
    }
    $saved = Get-PiAddress
    if (-not $saved) { throw 'no robot address: pass -Pi <address>' }
    return $saved
}
