$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$paths = Get-MelyronE2EPaths
Set-MelyronE2EEnvironmentFromFile -EnvFile $paths.EnvFile
$composeArguments = Get-MelyronE2EComposeArguments -Paths $paths
& docker @composeArguments exec -T e2e-api python scripts/e2e_smoke.py
if ($LASTEXITCODE -ne 0) {
    throw "Backend E2E service smoke check failed (exit $LASTEXITCODE)."
}

Push-Location (Join-Path $paths.RepoRoot "frontend")
try {
    & npm.cmd run e2e:smoke
    if ($LASTEXITCODE -ne 0) {
        throw "Playwright E2E infrastructure smoke failed (exit $LASTEXITCODE)."
    }
} finally {
    Pop-Location
}
