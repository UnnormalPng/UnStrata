#Requires -Version 5.1
<#
mock_engine.ps1
===============
Switch UnStrata to the mock engine so contributors can run and test the app without a GPU.

The mock engine (Stage 2C-1) is an in-process OpenAI-compatible listener inside unstrata.exe:
`"engineMode": "mock"` in Release/data/engine_config.json makes the host answer /health,
/v1/models and /v1/chat/completions with the scripted completion. No weights, no VRAM, no RAM
pressure, no python and no engine binary - only port 8080 must be free.

What this script does:
  - backs up Release/data/engine_config.json to a *.mock-backup file,
  - writes a mock-mode config with a sample script.

The retired worker-era version of this script also wrote engine_kind.json as {"engine": "legacy"}
and demanded Release\engine\legacy.exe. The mock decides before any engine choice or binary is
read, so this script leaves engine_kind.json alone and needs no engine binary at all.

Usage:
  powershell -NoProfile -File scripts\mock_engine.ps1                  # enable the mock engine
  powershell -NoProfile -File scripts\mock_engine.ps1 -Restore         # put the previous config back
  powershell -NoProfile -File scripts\mock_engine.ps1 -Show            # show the current mode
  powershell -NoProfile -File scripts\mock_engine.ps1 -Script "Hello, world" -Delay 0.2
#>

[CmdletBinding()]
param(
    # Put the previous config back (the mock engine was enabled by this script).
    [switch]$Restore,
    # Report the current engine mode and any backups, then exit.
    [switch]$Show,
    # The replayed completion text: a thinking block followed by the mock's greeting.
    [string]$Script = "Thinking about it.</thinking>`n`nHello from the mock engine.",
    # Seconds per token while the mock replays (paces the stream for testing).
    [double]$Delay = 0.5
)

$ErrorActionPreference = 'Stop'

# --- Locate the repository root (this script lives in <root>\scripts) ---
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DataDir = Join-Path $RepoRoot 'Release\data'
$Config = Join-Path $DataDir 'engine_config.json'
$Kind = Join-Path $DataDir 'engine_kind.json'
$ConfigBackup = $Config + '.mock-backup'

# Write UTF-8 without BOM (the host strips a BOM, but the repo convention is none).
function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    [System.IO.File]::WriteAllText($Path, $Text, [System.Text.UTF8Encoding]::new($false))
}

# Escape one string for a JSON literal (backslash, quote, the control characters).
function Escape-Json {
    param([string]$s)
    $s = $s.Replace('\', '\\')
    $s = $s.Replace('"', '\"')
    $s = $s.Replace("`r", '\r')
    $s = $s.Replace("`n", '\n')
    $s = $s.Replace("`t", '\t')
    return $s
}

if ($Show) {
    if (Test-Path $Config) {
        $cfg = ConvertFrom-Json ([System.IO.File]::ReadAllText($Config))
        Write-Host "engineMode: $($cfg.engineMode)"
    } else {
        Write-Host "engineMode: (no engine_config.json)"
    }
    if (Test-Path $Kind) {
        $kind = ConvertFrom-Json ([System.IO.File]::ReadAllText($Kind))
        Write-Host "engine kind choice: $($kind.engine) (read-only: this script no longer writes it)"
    } else {
        Write-Host "engine kind choice: (no engine_kind.json)"
    }
    if (Test-Path $ConfigBackup) { Write-Host "backup present: $ConfigBackup" }
    return
}

if ($Restore) {
    $restored = $false
    if (Test-Path $ConfigBackup) {
        Move-Item $ConfigBackup $Config -Force
        Write-Host "Restored engine_config.json from backup"
        $restored = $true
    } else {
        Write-Host "No engine_config.json backup to restore"
    }
    if (-not $restored) {
        Write-Host "Nothing to restore: the mock engine was never enabled."
    }
    return
}

# Enable (default)
# The mock decides before any engine choice or binary is read (Stage 2C-1), so no engine binary is
# needed and no engine kind is written: the config alone puts the host into mock mode.
if ([string]::IsNullOrWhiteSpace($Script)) {
    throw "-Script must not be empty"
}
if ($Delay -lt 0) {
    throw "-Delay must be >= 0"
}
if (Test-Path $Config) {
    Copy-Item $Config $ConfigBackup -Force
    Write-Host "Backed up engine_config.json -> $ConfigBackup"
} else {
    Write-Host "No engine_config.json to back up"
}
# The args array must carry the mock flags in flag/value pairs: the in-process mock lifts them out
# of the config and replays the script at the given pace.
$delayStr = $Delay.ToString([System.Globalization.CultureInfo]::InvariantCulture)
$json = @"
{
  "args": [
    "--script",
    "$(Escape-Json $Script)",
    "--script-delay",
    "$delayStr"
  ],
  "engineMode": "mock",
  "model_name": "mock"
}
"@
Write-Utf8NoBom $Config $json
Write-Host "Mock engine enabled: engineMode=mock, script delay ${Delay}s"
Write-Host "Start the app; the engine comes up on port 8080 with no weights."
