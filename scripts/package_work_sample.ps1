# Builds the clean, license-safe receiver folder or ZIP through the cross-platform packager.
#
# Usage: powershell -File scripts/package_work_sample.ps1 [-Destination <zip>]
#        powershell -File scripts/package_work_sample.ps1 -CleanDirectory <folder>

param(
    [string]$Destination = "",
    [string]$CleanDirectory = "",
    [switch]$ReplaceClean
)

$ErrorActionPreference = "Stop"
if ($Destination -ne "" -and $CleanDirectory -ne "") {
    throw "Choose either Destination or CleanDirectory, not both."
}
if ($ReplaceClean -and $CleanDirectory -eq "") {
    throw "ReplaceClean requires CleanDirectory."
}
$packager = Join-Path $PSScriptRoot "package_work_sample.py"
$arguments = @($packager)
if ($CleanDirectory -ne "") {
    $arguments += @("--clean-directory", $CleanDirectory)
    if ($ReplaceClean) {
        $arguments += "--replace-clean"
    }
} elseif ($Destination -ne "") {
    $arguments += @("--destination", $Destination)
}

& python @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Work-sample packaging failed with exit code $LASTEXITCODE"
}
