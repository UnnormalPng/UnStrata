# Installs the freshly built binary over Release\unstrata.exe.
#
# The running window locks that file, and the app is single-instance: while it is open a second copy
# hands off to it and exits, so nothing can be verified or replaced underneath it. This script waits for
# the window to close, then copies. It never kills a process - that stays the person's decision.

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$src = Join-Path $repo 'src-tauri\target\release\unstrata_v2.exe'
$dst = Join-Path $repo 'Release\unstrata.exe'

if (-not (Test-Path $src)) { throw "nothing built at $src" }
Write-Output "waiting for UnStrata to close (source: $src)"
while ($true) {
  $running = Get-Process -Name unstrata -ErrorAction SilentlyContinue
  if (-not $running) {
    try {
      Copy-Item $src $dst -Force
      $i = Get-Item $dst
      Write-Output "installed: $($i.FullName)  $([math]::Round($i.Length/1MB,1)) MB  $($i.LastWriteTime)"
      break
    } catch {
      Write-Output "still locked, retrying: $($_.Exception.Message.Split([Environment]::NewLine)[0])"
    }
  }
  Start-Sleep -Seconds 3
}
