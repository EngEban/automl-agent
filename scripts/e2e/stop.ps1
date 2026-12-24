$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$paths = Get-MelyronE2EPaths
Set-MelyronE2EEnvironmentFromFile -EnvFile $paths.EnvFile
$composeArguments = Get-MelyronE2EComposeArguments -Paths $paths
& docker @composeArguments down
if ($LASTEXITCODE -ne 0) {
    throw "E2E services failed to stop (docker compose exit $LASTEXITCODE)."
}
Write-Host "E2E containers and network stopped. The isolated PostgreSQL volume, generated environment file, and temporary artifacts were preserved."
