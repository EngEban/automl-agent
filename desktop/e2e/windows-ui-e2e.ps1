[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallerPath,
    [Parameter(Mandatory = $true)]
    [string]$DiagnosticsDir,
    [Parameter(Mandatory = $true)]
    [string]$TauriDriverPath,
    [Parameter(Mandatory = $true)]
    [string]$EdgeDriverDir
)

# Installs the packaged NSIS build and drives the real installed
# window through tauri-driver (WebDriver -> msedgedriver ->
# WebView2). This is the user-journey gate: first-run name, CSV
# upload through the dialog, Standard AutoML, results, PDF report
# download, and a tour of every workspace page. It runs before the
# API-level runtime smoke and leaves the runner clean for it
# (app uninstalled, per-user data removed; both are disposable CI
# state, never user data).

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$InstallDir = Join-Path $env:LOCALAPPDATA 'Melyron'
$AppPath = Join-Path $InstallDir 'Melyron.exe'
$DataDir = Join-Path $env:LOCALAPPDATA 'com.melyron.desktop'
$DownloadsDir = Join-Path $env:USERPROFILE 'Downloads'
$CsvPath = Join-Path $PSScriptRoot 'fixtures/penguins.csv'
$DriverProcess = $null
$StartedAt = Get-Date

New-Item -ItemType Directory -Force -Path $DiagnosticsDir | Out-Null
$DiagnosticsDir = (Resolve-Path $DiagnosticsDir).Path
$InstallerPath = (Resolve-Path $InstallerPath).Path

function Write-Step([string]$Message) {
    $elapsed = [int]((Get-Date) - $StartedAt).TotalSeconds
    Write-Host "[windows-ui-e2e +${elapsed}s] $Message"
}

function Assert-True([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw $Message }
}

function Wait-Until {
    param(
        [int]$TimeoutSeconds,
        [string]$Description,
        [scriptblock]$Condition
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (& $Condition) { return }
        Start-Sleep -Seconds 2
    }
    throw "Timed out after ${TimeoutSeconds}s waiting for: $Description"
}

try {
    Assert-True (-not (Get-Process Melyron -ErrorAction SilentlyContinue)) `
        'Melyron already running before UI E2E'
    Assert-True (Test-Path $CsvPath) "Fixture CSV missing: $CsvPath"
    Assert-True (Test-Path $TauriDriverPath) "tauri-driver missing: $TauriDriverPath"
    Assert-True (Test-Path (Join-Path $EdgeDriverDir 'msedgedriver.exe')) `
        "msedgedriver.exe missing in: $EdgeDriverDir"

    # Disposable CI state only: a previous job on this runner must
    # not turn the first-run journey into a returning-user one.
    if (Test-Path $DataDir) {
        Write-Step "Removing leftover CI data dir: $DataDir"
        Remove-Item $DataDir -Recurse -Force
    }

    Write-Step "Installing NSIS package: $InstallerPath"
    $installer = Start-Process $InstallerPath -ArgumentList '/S' -PassThru -Wait
    Assert-True ($installer.ExitCode -eq 0) `
        "Installer exited with code $($installer.ExitCode)"
    Assert-True (Test-Path $AppPath) "Installed app missing: $AppPath"

    # tauri-driver finds msedgedriver through PATH.
    $env:PATH = "$EdgeDriverDir;$env:PATH"
    Write-Step 'Starting tauri-driver on port 4444'
    $DriverProcess = Start-Process $TauriDriverPath `
        -ArgumentList '--port', '4444' -PassThru `
        -RedirectStandardOutput (Join-Path $DiagnosticsDir 'tauri-driver.out.log') `
        -RedirectStandardError (Join-Path $DiagnosticsDir 'tauri-driver.err.log')
    Wait-Until -TimeoutSeconds 60 -Description 'tauri-driver /status' -Condition {
        if ($DriverProcess.HasExited) {
            throw "tauri-driver exited early with code $($DriverProcess.ExitCode)"
        }
        try {
            $status = Invoke-RestMethod -Uri 'http://127.0.0.1:4444/status' -TimeoutSec 3
            return [bool]$status.value.ready
        } catch {
            return $false
        }
    }

    $env:MELYRON_APP_PATH = $AppPath
    $env:MELYRON_E2E_CSV = $CsvPath
    $env:MELYRON_E2E_DIAG = $DiagnosticsDir
    $env:MELYRON_E2E_DOWNLOADS = $DownloadsDir
    Write-Step 'Driving the installed app UI (upload, train, report, tour)'
    & node (Join-Path $PSScriptRoot 'windows-ui-e2e.mjs')
    Assert-True ($LASTEXITCODE -eq 0) "UI E2E script exited with code $LASTEXITCODE"
    Write-Step 'Windows UI E2E passed'
} catch {
    $flat = ($_.Exception.Message -replace '[\r\n]+', '~' -replace '\s+', ' ')
    if ($flat.Length -gt 3000) { $flat = $flat.Substring(0, 3000) }
    Write-Host "::error::Windows UI E2E failed: $($flat -replace '%', '%25')"
    throw
} finally {
    # Leave the runner exactly as the runtime smoke expects it:
    # no app, no backend, no install, no per-user data.
    try {
        if ($DriverProcess -and -not $DriverProcess.HasExited) {
            Stop-Process -Id $DriverProcess.Id -Force -ErrorAction SilentlyContinue
        }
        Get-Process Melyron -ErrorAction SilentlyContinue |
            Stop-Process -Force -ErrorAction SilentlyContinue
        Get-Process melyron-backend -ErrorAction SilentlyContinue |
            Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 3
        $uninstaller = Join-Path $InstallDir 'uninstall.exe'
        if (Test-Path $uninstaller) {
            Start-Process $uninstaller -ArgumentList '/S' -Wait `
                -ErrorAction SilentlyContinue | Out-Null
        }
        foreach ($logName in @('shell.log', 'supervisor.log')) {
            $logPath = Join-Path $DataDir "logs/$logName"
            if (Test-Path $logPath) {
                Copy-Item $logPath (Join-Path $DiagnosticsDir "ui-e2e-$logName") -Force
            }
        }
        if (Test-Path $DataDir) {
            Remove-Item $DataDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    } catch {
        Write-Warning "UI E2E cleanup warning: $_"
    }
}
