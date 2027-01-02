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
# HKLM WebView2 policy state, restored in finally (see below).
$PolicyKey = 'HKLM:\SOFTWARE\Policies\Microsoft\Edge\WebView2\AdditionalBrowserArguments'
$PolicyValueName = 'Melyron.exe'
$PolicyPrevious = $null
$PolicySet = $false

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

function Get-VersionMajor([string]$Text) {
    if ($Text -match '(\d+)\.\d+\.\d+\.\d+') { return [int]$Matches[1] }
    return $null
}

# msedgedriver must match the WebView2 *runtime* major, not the
# Edge browser major: on GitHub-hosted runners the browser can be
# a major ahead of the runtime (observed Edge/driver 159 vs
# runtime 158), and a mismatched driver fails session creation
# with the opaque "DevToolsActivePort file doesn't exist". The
# workflow downloads a driver before this script runs; if it does
# not match the installed runtime, fetch the matching one here so
# the fix does not depend on a workflow-file upload.
function Resolve-MatchingEdgeDriver {
    param(
        [string]$CurrentDriverPath,
        [string]$RuntimeVersion,
        [string]$WorkDir
    )
    $runtimeMajor = Get-VersionMajor $RuntimeVersion
    if ($null -eq $runtimeMajor) {
        Write-Warning "WebView2 runtime version unknown; keeping provided msedgedriver"
        return $CurrentDriverPath
    }
    $currentVersion = (& $CurrentDriverPath --version 2>&1 | Out-String).Trim()
    if ((Get-VersionMajor $currentVersion) -eq $runtimeMajor) {
        Write-Step "msedgedriver major matches WebView2 runtime $RuntimeVersion"
        return $CurrentDriverPath
    }
    Write-Step ("msedgedriver '$currentVersion' does not match WebView2 " +
        "runtime $RuntimeVersion; downloading a matching driver")
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor
        [Net.SecurityProtocolType]::Tls12
    $candidates = @($RuntimeVersion)
    try {
        # LATEST_RELEASE_<major>_WINDOWS returns UTF-16LE with BOM.
        $latestFile = Join-Path $WorkDir 'edgedriver-latest.txt'
        Invoke-WebRequest -UseBasicParsing `
            -Uri "https://msedgedriver.microsoft.com/LATEST_RELEASE_${runtimeMajor}_WINDOWS" `
            -OutFile $latestFile
        $latestText = [IO.File]::ReadAllText(
            $latestFile, [Text.Encoding]::Unicode)
        if ($latestText -match '(\d+\.\d+\.\d+\.\d+)') {
            if ($Matches[1] -ne $RuntimeVersion) {
                $candidates += $Matches[1]
            }
        }
    } catch {
        Write-Warning "Could not query latest $runtimeMajor driver: $_"
    }
    foreach ($candidate in $candidates) {
        try {
            $zip = Join-Path $WorkDir "edgedriver-$candidate.zip"
            Invoke-WebRequest -UseBasicParsing `
                -Uri "https://msedgedriver.microsoft.com/$candidate/edgedriver_win64.zip" `
                -OutFile $zip
            $extractDir = Join-Path $WorkDir "edgedriver-$candidate"
            Expand-Archive $zip -DestinationPath $extractDir -Force
            $downloaded = Get-ChildItem $extractDir -Recurse `
                -Filter msedgedriver.exe | Select-Object -First 1
            if (-not $downloaded) { continue }
            $downloadedVersion = (& $downloaded.FullName --version 2>&1 |
                Out-String).Trim()
            Write-Step "Downloaded msedgedriver: $downloadedVersion"
            if ((Get-VersionMajor $downloadedVersion) -eq $runtimeMajor) {
                return $downloaded.FullName
            }
            Write-Warning "Downloaded driver still mismatched: $downloadedVersion"
        } catch {
            Write-Warning "Driver $candidate download failed: $_"
        }
    }
    throw ("No msedgedriver matching WebView2 runtime $RuntimeVersion " +
        "could be obtained (provided driver: $currentVersion)")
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

    # Batch 05 (A): first-launch entry points. Both shortcuts must
    # exist and resolve to the installed exe. tauri-driver needs
    # the exe path directly, so launching *via* the shortcut is
    # not drivable here; target resolution is the proven part and
    # COVERAGE.md records the rest as unverified.
    $desktopShortcut = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Melyron.lnk'
    $startMenuCandidates = @(
        (Join-Path ([Environment]::GetFolderPath('Programs')) 'Melyron.lnk'),
        (Join-Path ([Environment]::GetFolderPath('Programs')) 'Melyron\Melyron.lnk')
    )
    $startMenuShortcut = $startMenuCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    Assert-True (Test-Path $desktopShortcut) "Desktop shortcut missing: $desktopShortcut"
    Assert-True ($null -ne $startMenuShortcut) 'Start Menu shortcut missing'
    $shell = New-Object -ComObject WScript.Shell
    foreach ($shortcut in @($desktopShortcut, $startMenuShortcut)) {
        $target = $shell.CreateShortcut($shortcut).TargetPath
        Assert-True ($target -eq $AppPath) `
            "Shortcut $shortcut targets '$target', expected '$AppPath'"
    }
    Write-Step 'Desktop + Start Menu shortcuts proven (exist, target installed exe)'

    # Diagnostics first: a DevToolsActivePort session failure is
    # only diagnosable with the exact Edge / WebView2 / driver
    # versions and the elevation state in the log.
    $edgeDriverPath = Join-Path $EdgeDriverDir 'msedgedriver.exe'
    $driverVersion = (& $edgeDriverPath --version 2>&1 | Out-String).Trim()
    Write-Step "msedgedriver: $driverVersion"
    $runtimeVersion = $null
    foreach ($regPath in @(
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
        'HKLM:\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
        'HKCU:\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
    )) {
        $props = Get-ItemProperty $regPath -ErrorAction SilentlyContinue
        $pv = if ($props -and $props.PSObject.Properties['pv']) {
            $props.pv
        } else { $null }
        if ($pv) { $runtimeVersion = $pv; break }
    }
    Write-Step "WebView2 runtime version: $runtimeVersion"
    $edgeDriverPath = Resolve-MatchingEdgeDriver `
        -CurrentDriverPath $edgeDriverPath `
        -RuntimeVersion $runtimeVersion `
        -WorkDir $DiagnosticsDir
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]$identity
    $isElevated = $principal.IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
    Write-Step "E2E process elevated (administrator): $isElevated"

    # Root cause of "session not created: DevToolsActivePort file
    # doesn't exist" on GitHub-hosted Windows runners: steps run
    # elevated, and since WebView2 150 an elevated app ignores the
    # WEBVIEW2_* environment variables msedgedriver uses to open
    # the remote-debugging port (MicrosoftEdge/WebView2Feedback
    # #5640, by design). The debugging port never opens, so the
    # driver never finds DevToolsActivePort. Real users run the
    # app non-elevated, so the faithful fix is to drive it
    # non-elevated too: launch tauri-driver (and therefore
    # msedgedriver and the app) with a restricted basic-user token
    # via runas /trustlevel. As a second layer, set the machine
    # policy WebView2 still honours when elevated, scoped to
    # Melyron.exe only, and restore it in finally.
    if ($isElevated) {
        try {
            if (-not (Test-Path $PolicyKey)) {
                New-Item -Path $PolicyKey -Force | Out-Null
            }
            $existing = Get-ItemProperty $PolicyKey -ErrorAction SilentlyContinue
            if ($existing -and $existing.PSObject.Properties[$PolicyValueName]) {
                $PolicyPrevious = $existing.$PolicyValueName
            }
            New-ItemProperty -Path $PolicyKey -Name $PolicyValueName `
                -PropertyType String -Force `
                -Value '--remote-debugging-port=0' | Out-Null
            $PolicySet = $true
            Write-Step 'Set HKLM WebView2 AdditionalBrowserArguments policy for Melyron.exe'
        } catch {
            Write-Warning "Could not set HKLM WebView2 policy: $_"
        }
    }

    $driverOut = Join-Path $DiagnosticsDir 'tauri-driver.out.log'
    $driverErr = Join-Path $DiagnosticsDir 'tauri-driver.err.log'
    if ($isElevated) {
        # A launcher .cmd keeps quoting exact through runas and
        # captures driver output; --native-driver removes any PATH
        # dependence under the restricted token.
        $launcher = Join-Path $DiagnosticsDir 'launch-tauri-driver.cmd'
        @(
            '@echo off'
            "`"$TauriDriverPath`" --port 4444 --native-driver `"$edgeDriverPath`" > `"$driverOut`" 2> `"$driverErr`""
        ) | Set-Content -Path $launcher -Encoding Ascii
        Write-Step 'Starting tauri-driver de-elevated (runas /trustlevel:0x20000) on port 4444'
        $runas = Join-Path $env:SystemRoot 'System32\runas.exe'
        $runasArg = '/trustlevel:0x20000 "cmd.exe /c \"' + $launcher + '\""'
        $DriverProcess = Start-Process $runas -PassThru -ArgumentList $runasArg
    } else {
        Write-Step 'Starting tauri-driver on port 4444'
        $DriverProcess = Start-Process $TauriDriverPath `
            -ArgumentList '--port', '4444', '--native-driver', $edgeDriverPath `
            -PassThru `
            -RedirectStandardOutput $driverOut `
            -RedirectStandardError $driverErr
    }
    Wait-Until -TimeoutSeconds 90 -Description 'tauri-driver /status' -Condition {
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
    $detail = $_.Exception.Message
    foreach ($logName in @('tauri-driver.out.log', 'tauri-driver.err.log')) {
        $logPath = Join-Path $DiagnosticsDir $logName
        if (Test-Path $logPath) {
            $tail = (Get-Content $logPath -Tail 20 -ErrorAction SilentlyContinue |
                Out-String).Trim()
            if ($tail) { $detail += " | $logName tail: $tail" }
        }
    }
    $flat = ($detail -replace '[\r\n]+', '~' -replace '\s+', ' ')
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
        # The de-elevated driver is not a child we hold a handle
        # to (runas returns after launching), so stop it by name.
        Get-Process tauri-driver -ErrorAction SilentlyContinue |
            Stop-Process -Force -ErrorAction SilentlyContinue
        Get-Process msedgedriver -ErrorAction SilentlyContinue |
            Stop-Process -Force -ErrorAction SilentlyContinue
        if ($PolicySet) {
            if ($null -ne $PolicyPrevious) {
                New-ItemProperty -Path $PolicyKey -Name $PolicyValueName `
                    -PropertyType String -Force `
                    -Value $PolicyPrevious | Out-Null
            } else {
                Remove-ItemProperty -Path $PolicyKey `
                    -Name $PolicyValueName -ErrorAction SilentlyContinue
            }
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
