# build_update_manifest.ps1 - writes update-manifest.json, the source the release self-updater
# (src-tauri/src/app_update.rs) diffs this machine against.
#
# The manifest names every file the sync may manage: the whole tracked UI tree under Release/ui/ and
# nothing else. Release/data/, Release/models/ and Release/engine/ are never listed - user data,
# sessions, the usage ledger and the engine are the person's and the updater refuses them on sight.
# The release binary is listed with its hash for the record; it carries no download url, so the
# updater reports it as needing a published release asset instead of fetching a file the repository
# does not ship.
#
# Usage: powershell -NoProfile -File scripts/build_update_manifest.ps1
# Output: update-manifest.json at the repository root (UTF-8 without BOM, ASCII).

param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = 'Stop'
$uiRoot = Join-Path $RepoRoot 'Release\ui'
if (-not (Test-Path $uiRoot)) { throw "the UI tree is missing: $uiRoot" }

# The version is the one Cargo.toml carries, never a second number typed here.
$cargoPath = Join-Path $RepoRoot 'src-tauri\Cargo.toml'
$version = 'unknown'
if (Test-Path $cargoPath) {
    $line = Select-String -Path $cargoPath -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1
    if ($line) { $version = $line.Matches[0].Groups[1].Value }
}

$files = [ordered]@{}
Get-ChildItem $uiRoot -Recurse -File | Sort-Object FullName | ForEach-Object {
    # Paths are relative to the release root: the updater joins them onto Release\ itself, so a UI
    # file is named "ui/..." and never "Release/ui/...".
    $rel = 'ui/' + $_.FullName.Substring($uiRoot.Length + 1).Replace('\', '/')
    $files[$rel] = [ordered]@{
        sha256 = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        size   = $_.Length
    }
}

$exe = Join-Path $RepoRoot 'Release\unstrata.exe'
if (Test-Path $exe) {
    $files['unstrata.exe'] = [ordered]@{
        sha256 = (Get-FileHash -Path $exe -Algorithm SHA256).Hash.ToLowerInvariant()
        size   = (Get-Item $exe).Length
    }
}

$manifest = [ordered]@{
    version   = $version
    generated = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    files     = $files
    removed   = @()
}

$json = $manifest | ConvertTo-Json -Depth 6
$dest = Join-Path $RepoRoot 'update-manifest.json'
[System.IO.File]::WriteAllText($dest, $json, (New-Object System.Text.UTF8Encoding($false)))
Write-Host ("wrote {0} ({1} files, version {2})" -f $dest, $files.Count, $version)