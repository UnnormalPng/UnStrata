#Requires -Version 5.1
<#
bootstrap_tools.ps1
===================
Bootstrap the external tools this release ships in Release/bin/ and Release/engine/.

The release does not commit these binaries (see .gitignore). This script
documents where each one comes from and downloads it into its target folder when
it is missing, so a fresh checkout can be run without hunting release pages.

Tools managed here:
  - llama-server.exe        llama.cpp   (ggml-org/llama.cpp)    MIT                 -> Release/engine/
  - whisper-cli.exe + dll   whisper.cpp (ggerganov/whisper.cpp) MIT                 -> Release/bin/
  - rg.exe                  ripgrep     (BurntSushi/ripgrep)    MIT / Unlicense     -> Release/bin/

Notes:
  - llama-server.exe is kept in Release/engine/ so its ggml-*.dll never collide with the
    whisper-cli/rg set that lives in Release/bin/. The preferred path for the engine is the
    channel updater (the "Install channel" action in the UI), which verifies SHA-256 and rolls
    back on failure; this script's llama-server entry is a manual fallback. Its tag is a
    placeholder - pin $LlamaServerTag to the release that produced the ggml-*.dll shipped
    beside it, and set its Sha256/Size to enable verification for that one too.
  - There is no Python launcher here any more: weight downloads run through the release's own
    native resumable stream (src-tauri/src/download.rs), so uv.exe is not a tool of this release.
  - All downloads land in git-ignored folders (Release/bin/ and Release/engine/); nothing is committed.
  - Every download is verified by size and SHA-256 before any byte is copied into the release
    folders, so a truncated or tampered stream can never be installed.
  - The download URLs follow each project's standard Windows asset naming; the asset names and
    hashes below were verified against the live release pages (see src-tauri/src/bootstrap.rs,
    which pins the same values).

Usage:
  powershell -ExecutionPolicy Bypass -File scripts\bootstrap_tools.ps1
  powershell -ExecutionPolicy Bypass -File scripts\bootstrap_tools.ps1 -CheckOnly
  powershell -ExecutionPolicy Bypass -File scripts\bootstrap_tools.ps1 -Tool rg
  powershell -ExecutionPolicy Bypass -File scripts\bootstrap_tools.ps1 -Tool whisper-cli
#>

[CmdletBinding()]
param(
    # Skip downloads; only report which tools are present or missing.
    [switch]$CheckOnly,
    # Override the target directory (defaults to <repo root>\Release\bin).
    [string]$BinDir,
    # Install only this tool by name (llama-server, whisper-cli, rg).
    [string]$Tool
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# --- Locate the repository root (this script lives in <root>\scripts) ---
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $BinDir) { $BinDir = Join-Path $RepoRoot 'Release\bin' }
if (-not (Test-Path $BinDir)) {
    New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
}
# llama-server gets its own folder so the ggml-*.dll it needs never sit beside the whisper/rg set.
$EngineDir = Join-Path $RepoRoot 'Release\engine'
if (-not (Test-Path $EngineDir)) {
    New-Item -ItemType Directory -Path $EngineDir -Force | Out-Null
}

# --- Pin these versions (verify against each project's release page) ---
# The tags below have no 'v' prefix: ripgrep tags releases without one, and whisper.cpp
# ships its Windows binaries under a build tag (b5454), not a semantic version.
$LlamaServerTag = 'b12345'   # <-- placeholder; match the Release/engine/ggml-*.dll that is already shipped
$WhisperCppTag  = 'b5454'
$RipgrepTag     = '15.0.0'

# --- Tool definitions: target files, download URL, how to unpack, and the verified hash/size ---
# Each URL is precomputed into a variable so the array literal below only ever holds plain values.
$WhisperUrl = "https://github.com/ggerganov/whisper.cpp/releases/download/$WhisperCppTag/whisper-bin-x64.zip"
$RipgrepUrl = "https://github.com/BurntSushi/ripgrep/releases/download/$RipgrepTag/ripgrep-$RipgrepTag-x86_64-pc-windows-msvc.zip"
$LlamaUrl   = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaServerTag/llama-server-win-x64-avx2.exe"

$Tools = @(
    @{
        Name    = 'llama-server'
        Dir     = $EngineDir
        Targets = @('llama-server.exe')
        Url     = $LlamaUrl
        Unpack  = 'none'
        Sha256  = ''
        Size    = 0
        Source  = 'https://github.com/ggml-org/llama.cpp'
        License = 'MIT'
    },
    @{
        Name    = 'whisper-cli'
        Dir     = $BinDir
        Targets = @('whisper-cli.exe', 'whisper.dll')
        Url     = $WhisperUrl
        Unpack  = 'zip'
        Sha256  = '6ba69e3482d7826214f90a6a9c84ca07782aec1e1d0c6a7c30c994fd5d816ccb'
        Size    = 9168428
        Source  = 'https://github.com/ggerganov/whisper.cpp'
        License = 'MIT'
    },
    @{
        Name    = 'rg'
        Dir     = $BinDir
        Targets = @('rg.exe')
        Url     = $RipgrepUrl
        Unpack  = 'zip'
        Sha256  = '21a98bf42c4da97ca543c010e764cc6dec8b9b7538d05f8d21874016385e0860'
        Size    = 1805250
        Source  = 'https://github.com/BurntSushi/ripgrep'
        License = 'MIT / Unlicense'
    }
)

function Get-Tool {
    param([string]$Name, [string]$Url, [string[]]$Targets, [string]$Unpack, [string]$Dir, [string]$Sha256, [int64]$Size)
    $missing = @($Targets | Where-Object { -not (Test-Path (Join-Path $Dir $_)) })
    if ($missing.Count -eq 0) {
        Write-Host "[$Name] present in $Dir"
        return
    }
    $pinned = ($Size -gt 0) -and ($Sha256 -match '^[0-9a-fA-F]{64}$')
    if ($CheckOnly) {
        $note = if ($pinned) { '' } else { ' (unpinned fallback; prefer channel updater)' }
        Write-Host "[$Name] missing: $($missing -join ', ')$note"
        return
    }
    if (-not $pinned) {
        if ($Tool) {
            throw "[$Name] refused: unverified download (pin tag, Size > 0, and 64-hex Sha256 first)."
        }
        Write-Warning "[$Name] skipped: no pinned size/SHA-256 configured (use the UI channel updater or pin tag/size/SHA-256)."
        return
    }
    Write-Host "[$Name] downloading from $Url"
    $tmp = Join-Path $env:TEMP ("bootstrap_" + $Name + "_" + (Get-Random))
    $zipDir = $tmp + '_extract'
    try {
        Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing -TimeoutSec 300
        # Verify size and SHA-256 before anything may leave the temp folder.
        $actualSize = (Get-Item -Path $tmp).Length
        if ($actualSize -ne $Size) {
            throw "[$Name] size mismatch: expected $Size bytes, got $actualSize"
        }
        $actualHash = (Get-FileHash -Path $tmp -Algorithm SHA256).Hash
        if ($actualHash -ne $Sha256) {
            throw "[$Name] SHA-256 mismatch: expected $Sha256, got $actualHash"
        }
        if ($Unpack -eq 'zip') {
            Expand-Archive -Path $tmp -DestinationPath $zipDir -Force
            foreach ($t in $Targets) {
                $found = Get-ChildItem -Path $zipDir -Recurse -Filter $t | Select-Object -First 1
                if (-not $found) { throw "Could not find '$t' in the archive for $Name" }
                Copy-Item -Path $found.FullName -Destination (Join-Path $Dir $t) -Force
            }
        }
        else {
            Copy-Item -Path $tmp -Destination (Join-Path $Dir ($Targets[0])) -Force
        }
    }
    finally {
        if (Test-Path -LiteralPath $zipDir) { Remove-Item -LiteralPath $zipDir -Recurse -Force -ErrorAction SilentlyContinue }
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
    }
    Write-Host "[$Name] installed to $Dir"
}

Write-Host "Bootstrap tools into: $BinDir (whisper-cli, rg) and $EngineDir (llama-server)"
$selected = if ($Tool) { $Tools | Where-Object { $_.Name -eq $Tool } } else { $Tools }
if ($Tool -and @($selected).Count -eq 0) {
    $names = $Tools | ForEach-Object { $_.Name }
    throw "Unknown tool '$Tool' (expected one of: $($names -join ', '))"
}
# Note: the loop variable is $entry, not $tool - PowerShell names are case-insensitive, so a $tool
# loop variable would collide with the $Tool parameter and silently break iteration over the array.
foreach ($entry in $selected) {
    Get-Tool `
        -Name $entry.Name `
        -Url $entry.Url `
        -Targets $entry.Targets `
        -Unpack $entry.Unpack `
        -Dir $entry.Dir `
        -Sha256 $entry.Sha256 `
        -Size $entry.Size
}
Write-Host "Done."
