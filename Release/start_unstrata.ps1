# Launch UnStrata_V2 from outside any job object.
# Start-Process here inherits this shell's job; explorer.exe hands the process to the shell,
# which lives outside the launching shell's job, so the window survives the shell closing.
param(
    # The host next to this script by default. An absolute path was a promise about one machine:
    # a clone anywhere else had no launcher. Pass -Exe to start a build from another folder.
    [string]$Exe = ""
)
if (-not $Exe) { $Exe = Join-Path $PSScriptRoot 'unstrata.exe' }
$resolved = Resolve-Path -LiteralPath $Exe -ErrorAction SilentlyContinue
if (-not $resolved) {
    Write-Error "no unstrata.exe at $Exe (this script looks beside itself; pass -Exe <path>)"
    exit 1
}
$Exe = $resolved.Path
$explorer = Get-Process explorer -ErrorAction SilentlyContinue | Select-Object -First 1
if ($explorer) {
    Start-Process -FilePath "explorer.exe" -ArgumentList ('"' + $Exe + '"')
    Write-Output "launched through explorer.exe (outside this shell's job): $Exe"
} else {
    Start-Process -FilePath $Exe -WindowStyle Hidden
    Write-Output "launched directly: $Exe"
}
