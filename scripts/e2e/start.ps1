$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$paths = Get-MelyronE2EPaths
New-Item -ItemType Directory -Force -Path $paths.StateRoot, $paths.ArtifactDirectory | Out-Null

if (-not (Test-Path -LiteralPath $paths.EnvFile -PathType Leaf)) {
    $postgresBytes = [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32)
    $redisBytes = [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32)
    $secretBytes = [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(48)
    $providerBytes = [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32)
    $seededBytes = [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(24)
    $postgresPassword = [Convert]::ToHexString($postgresBytes)
    $redisPassword = [Convert]::ToHexString($redisBytes)
    $secretKey = [Convert]::ToHexString($secretBytes)
    $providerKey = [Convert]::ToBase64String($providerBytes).Replace("+", "-").Replace("/", "_")
    $seededPassword = [Convert]::ToHexString($seededBytes)
    $artifactPath = $paths.ArtifactDirectory.Replace("\", "/")
    $lines = @(
        "MELYRON_E2E_POSTGRES_PASSWORD=$postgresPassword",
        "MELYRON_E2E_REDIS_PASSWORD=$redisPassword",
        "MELYRON_E2E_SECRET_KEY=$secretKey",
        "MELYRON_E2E_PROVIDER_CREDENTIAL_ENCRYPTION_KEY=$providerKey",
        "MELYRON_E2E_ARTIFACT_DIR=$artifactPath",
        "MELYRON_E2E_SEEDED_EMAIL=e2e-seeded@example.com",
        "MELYRON_E2E_SEEDED_PASSWORD=$seededPassword"
    )
    $utf8WithoutBom = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllLines($paths.EnvFile, $lines, $utf8WithoutBom)
}

# Backfill the seeded-account password into env files created before
# INF-1; the e2e-seed service refuses to start without it.
if (-not (Select-String -LiteralPath $paths.EnvFile -Pattern '^MELYRON_E2E_SEEDED_PASSWORD=' -Quiet)) {
    $seededBytes = [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(24)
    $seededPassword = [Convert]::ToHexString($seededBytes)
    Add-Content -LiteralPath $paths.EnvFile -Value @(
        "MELYRON_E2E_SEEDED_EMAIL=e2e-seeded@example.com",
        "MELYRON_E2E_SEEDED_PASSWORD=$seededPassword"
    )
}

Set-MelyronE2EEnvironmentFromFile -EnvFile $paths.EnvFile
$composeArguments = Get-MelyronE2EComposeArguments -Paths $paths
& docker @composeArguments up -d --build
if ($LASTEXITCODE -ne 0) {
    throw "E2E services failed to start (docker compose exit $LASTEXITCODE)."
}

$deadline = (Get-Date).AddMinutes(5)
$apiReady = $false
while ((Get-Date) -lt $deadline) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:18100/health" -TimeoutSec 3
        if ($health.status -eq "healthy") {
            $apiReady = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $apiReady) {
    throw "E2E API did not become healthy within five minutes. Run scripts/e2e/smoke.ps1 or inspect the E2E container logs."
}

Write-Host "Isolated E2E services are ready. Run scripts/e2e/smoke.ps1 to verify API, database, worker, mock provider, and browser connectivity."
Write-Host "Temporary artifacts: $($paths.ArtifactDirectory)"
