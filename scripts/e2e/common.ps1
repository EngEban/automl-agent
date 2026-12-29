function Get-MelyronE2EPaths {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
    $stateRoot = Join-Path ([System.IO.Path]::GetTempPath()) "melyron-e2e"
    return [PSCustomObject]@{
        RepoRoot = $repoRoot
        StateRoot = $stateRoot
        EnvFile = Join-Path $stateRoot "compose.env"
        ArtifactDirectory = Join-Path $stateRoot "artifacts"
        ComposeFile = Join-Path $repoRoot "docker\docker-compose.e2e.yml"
    }
}

function Set-MelyronE2EEnvironmentFromFile {
    param([Parameter(Mandatory = $true)][string]$EnvFile)

    if (-not (Test-Path -LiteralPath $EnvFile -PathType Leaf)) {
        throw "E2E environment file is missing. Run scripts/e2e/start.ps1 first."
    }
    $values = @{}
    foreach ($line in Get-Content -LiteralPath $EnvFile) {
        if ($line -match '^([A-Z0-9_]+)=(.*)$') {
            $values[$Matches[1]] = $Matches[2]
        }
    }
    $required = @(
        "MELYRON_E2E_POSTGRES_PASSWORD",
        "MELYRON_E2E_REDIS_PASSWORD",
        "MELYRON_E2E_SECRET_KEY",
        "MELYRON_E2E_PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
        "MELYRON_E2E_ARTIFACT_DIR",
        "MELYRON_E2E_SEEDED_PASSWORD"
    )
    foreach ($name in $required) {
        if (-not $values.ContainsKey($name) -or [string]::IsNullOrWhiteSpace($values[$name])) {
            throw "E2E environment file is missing $name."
        }
        [Environment]::SetEnvironmentVariable($name, $values[$name], "Process")
    }
    $expectedArtifactPath = (Join-Path ([System.IO.Path]::GetTempPath()) "melyron-e2e\artifacts").Replace("\", "/")
    if ($values["MELYRON_E2E_ARTIFACT_DIR"] -cne $expectedArtifactPath) {
        throw "MELYRON_E2E_ARTIFACT_DIR must remain under the dedicated temporary E2E directory."
    }
}

function Get-MelyronE2EComposeArguments {
    param([Parameter(Mandatory = $true)]$Paths)
    return @(
        "compose",
        "--project-name", "melyron-e2e",
        "--file", $Paths.ComposeFile,
        "--env-file", $Paths.EnvFile
    )
}
