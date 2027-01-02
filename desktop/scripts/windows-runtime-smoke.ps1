[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallerPath,
    [Parameter(Mandatory = $true)]
    [string]$DiagnosticsDir,
    # Optional true two-version upgrade proof: when a previous
    # release's installer is supplied, the clean install uses it,
    # real data is created on that version, and the upgrade phase
    # installs -InstallerPath over it. CI builds only one version,
    # so the default run simulates the payload change instead
    # (stale _internal files + corrupted payload + data checks)
    # and records in evidence exactly which proof ran. A schema
    # migration from a genuinely older database is only proven
    # with -PreviousInstallerPath pointing at an older build.
    [string]$PreviousInstallerPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$script:InstallDir = Join-Path $env:LOCALAPPDATA 'Melyron'
$script:AppPath = Join-Path $script:InstallDir 'Melyron.exe'
$script:SidecarPath = Join-Path $script:InstallDir 'melyron-backend.exe'
$script:DataDir = Join-Path $env:LOCALAPPDATA 'com.melyron.desktop'
$script:ShellLog = Join-Path $script:DataDir 'logs/shell.log'
$script:SupervisorLog = Join-Path $script:DataDir 'logs/supervisor.log'
$script:AppProcess = $null
$script:Generation = $null
$script:HealthInstanceId = $null
$script:Evidence = [ordered]@{}
$script:CurrentStep = 'starting'
$script:StartedAt = Get-Date

New-Item -ItemType Directory -Force -Path $DiagnosticsDir | Out-Null
$DiagnosticsDir = (Resolve-Path $DiagnosticsDir).Path
$InstallerPath = (Resolve-Path $InstallerPath).Path
if ($PreviousInstallerPath) {
    $PreviousInstallerPath = (Resolve-Path $PreviousInstallerPath).Path
}
$script:OtherNameProcess = $null

function Write-Step([string]$Message) {
    $script:CurrentStep = $Message
    $elapsed = [int]((Get-Date) - $script:StartedAt).TotalSeconds
    Write-Host "[windows-runtime-smoke +${elapsed}s] $Message"
}

function Get-HttpErrorText($ErrorRecord) {
    # Invoke-RestMethod throws with the status line only; the
    # FastAPI detail body is in ErrorDetails and is the actual
    # diagnosis (422 field, 409 conflict, ...).
    $detail = $null
    try { $detail = $ErrorRecord.ErrorDetails.Message } catch { }
    if ($detail) { return "$($ErrorRecord.Exception.Message) body=$detail" }
    return $ErrorRecord.Exception.Message
}

function Assert-True([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw $Message }
}

function Get-LineCount([string]$Path) {
    if (-not (Test-Path $Path)) { return 0 }
    return @(Get-Content -Path $Path -ErrorAction SilentlyContinue).Count
}

function Get-NewLines([string]$Path, [int]$Offset) {
    if (-not (Test-Path $Path)) { return @() }
    $lines = @(Get-Content -Path $Path -ErrorAction SilentlyContinue)
    # Log rotation shrinks the file below the offset; everything
    # present is new then, not nothing (which would false-pass
    # supervisor failures or time out Wait-Workers).
    if ($lines.Count -lt $Offset) { return @($lines) }
    if ($lines.Count -eq $Offset) { return @() }
    return @($lines[$Offset..($lines.Count - 1)])
}

function Get-BackendProcesses {
    # Scoped to THIS install dir, like the installer guard: a
    # same-named process from another install/directory (the smoke
    # starts one on purpose) is not an orphan of this app and must
    # neither fail nor be killed by these checks.
    $prefix = $script:InstallDir.TrimEnd('\') + '\'
    return @(Get-CimInstance Win32_Process -Filter "Name = 'melyron-backend.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.ExecutablePath -and
            $_.ExecutablePath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
        })
}

function Get-ProcessById([int]$ProcessId) {
    return Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue |
        Select-Object -First 1
}

function Wait-Until {
    param(
        [Parameter(Mandatory = $true)][scriptblock]$Condition,
        [Parameter(Mandatory = $true)][int]$TimeoutSeconds,
        [Parameter(Mandatory = $true)][string]$Description,
        [int]$PollSeconds = 2
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $lastError = $null
    while ((Get-Date) -lt $deadline) {
        try {
            $value = & $Condition
            if ($value) { return $value }
        } catch {
            # Fatal conditions (app exited, supervisor failure, a
            # terminal AutoML state) must fail fast. Swallowing them
            # here turned a ~1-minute failure into a full timeout
            # (the 37-minute Desktop run) and hid the real cause.
            if ($_.Exception.Message -like 'FATAL:*') { throw }
            $lastError = $_
        }
        Start-Sleep -Seconds $PollSeconds
    }
    if ($lastError) {
        throw "Timed out waiting for $Description. Last error: $lastError"
    }
    throw "Timed out waiting for $Description."
}

function Copy-Diagnostics {
    # Per-item isolation: one locked log must not cancel the rest
    # of the diagnostics, evidence.json included.
    try {
        New-Item -ItemType Directory -Force -Path $DiagnosticsDir | Out-Null
    } catch {
        Write-Warning "Could not create diagnostics dir: $_"
        return
    }
    foreach ($path in @($script:ShellLog, $script:SupervisorLog)) {
        foreach ($candidate in @($path, "$path.1")) {
            try {
                if (Test-Path $candidate) {
                    Copy-Item $candidate (Join-Path $DiagnosticsDir (Split-Path $candidate -Leaf)) -Force
                }
            } catch {
                Write-Warning "Could not copy ${candidate}: $_"
            }
        }
    }
    try {
        $processes = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -in @('Melyron.exe', 'melyron-backend.exe') } |
            Select-Object ProcessId, ParentProcessId, Name, ExecutablePath, CommandLine, CreationDate)
        $processes | ConvertTo-Json -Depth 4 |
            Set-Content (Join-Path $DiagnosticsDir 'processes.json') -Encoding utf8
    } catch {
        Write-Warning "Could not snapshot processes: $_"
    }
    try {
        if (Test-Path $script:DataDir) {
            Get-ChildItem $script:DataDir -Recurse -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -ne 'secrets.env' } |
                Select-Object FullName, Length, LastWriteTime |
                ConvertTo-Json -Depth 3 |
                Set-Content (Join-Path $DiagnosticsDir 'data-files.json') -Encoding utf8
        }
    } catch {
        Write-Warning "Could not list data files: $_"
    }
    try {
        $script:Evidence['current_step'] = $script:CurrentStep
        $script:Evidence['elapsed_seconds'] =
            [int]((Get-Date) - $script:StartedAt).TotalSeconds
        $script:Evidence | ConvertTo-Json -Depth 8 |
            Set-Content (Join-Path $DiagnosticsDir 'evidence.json') -Encoding utf8
    } catch {
        Write-Warning "Could not write evidence: $_"
    }
}

function Install-App([string]$Phase, [string]$Path = $InstallerPath) {
    Write-Step "Installing NSIS package ($Phase): $Path"
    $process = Start-Process $Path -ArgumentList '/S' -PassThru -Wait
    if ($process.ExitCode -ne 0) {
        throw "Installer ($Phase) exited with code $($process.ExitCode)"
    }
    Assert-True (Test-Path $script:AppPath) "Installed app missing: $script:AppPath"
    Assert-True (Test-Path $script:SidecarPath) "Installed sidecar missing: $script:SidecarPath"
    Assert-True (Test-Path (Join-Path $script:InstallDir '_internal')) 'Installed _internal missing'
    Get-ChildItem $script:InstallDir | Select-Object Name, Length | Format-Table | Out-Host
}

function Invoke-InstallerRaw([string]$Phase) {
    # Installer runs that are EXPECTED to be refused (downgrade,
    # locked payload) or whose refusal is an acceptable outcome
    # (upgrade while the app is running): return the exit code and
    # let the caller assert the invariant for either outcome.
    Write-Step "Running NSIS package expecting possible refusal ($Phase)"
    $process = Start-Process $InstallerPath -ArgumentList '/S' -PassThru -Wait
    Write-Step "Installer ($Phase) exited with code $($process.ExitCode)"
    return $process.ExitCode
}

function Get-InstallDirProcesses {
    $prefix = $script:InstallDir.TrimEnd('\') + '\'
    return @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object {
            $_.ExecutablePath -and
            $_.ExecutablePath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
        })
}

function Get-DisplayVersion {
    $key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Melyron'
    try {
        return [string](Get-ItemProperty -Path $key -ErrorAction Stop).DisplayVersion
    } catch {
        return $null
    }
}

function Start-OtherNameProcess {
    # A same-named backend process from a DIFFERENT directory (a
    # renamed ping.exe): the installer must never kill by image
    # name, so this process has to survive every install/uninstall
    # below. The old kill-by-name hooks would have terminated it.
    $otherDir = Join-Path $DiagnosticsDir 'other-install'
    New-Item -ItemType Directory -Force -Path $otherDir | Out-Null
    $dummyPath = Join-Path $otherDir 'melyron-backend.exe'
    Copy-Item (Join-Path $env:SystemRoot 'System32\ping.exe') $dummyPath -Force
    $script:OtherNameProcess = Start-Process $dummyPath `
        -ArgumentList @('-t', '127.0.0.1') -PassThru -WindowStyle Hidden
    Start-Sleep -Seconds 2
    Assert-True (-not $script:OtherNameProcess.HasExited) `
        'Other-directory same-name dummy exited immediately'
    Write-Step "Other-directory melyron-backend.exe dummy running: pid=$($script:OtherNameProcess.Id)"
}

function Assert-OtherNameProcessAlive([string]$Phase) {
    Assert-True ($null -ne $script:OtherNameProcess) 'Other-name dummy was never started'
    Assert-True (-not $script:OtherNameProcess.HasExited) `
        "Installer killed a same-named process from another directory ($Phase)"
}

function Start-AppGeneration([string]$Phase) {
    Assert-True (-not (Get-BackendProcesses)) 'Backend process already running before launch'
    $shellOffset = Get-LineCount $script:ShellLog
    $supervisorOffset = Get-LineCount $script:SupervisorLog
    $startedAt = Get-Date
    Write-Step "Launching installed app ($Phase)"
    $app = Start-Process $script:AppPath -PassThru
    $script:AppProcess = $app

    $sidecar = Wait-Until -TimeoutSeconds 180 -Description "sidecar start log ($Phase)" -Condition {
        if ($app.HasExited) { throw "FATAL: App exited during startup with code $($app.ExitCode)" }
        $terminated = @(Get-NewLines $script:ShellLog $shellOffset |
            Select-String -Pattern 'sidecar terminated')
        if ($terminated) {
            throw "FATAL: Sidecar terminated during startup ($Phase): $($terminated[-1].Line)"
        }
        $startMatches = @(Get-NewLines $script:ShellLog $shellOffset |
            Select-String -Pattern 'sidecar started pid=(\d+) port=(\d+)')
        if (-not $startMatches) { return $null }
        $match = $startMatches[-1]
        return [pscustomobject]@{
            Pid = [int]$match.Matches[0].Groups[1].Value
            Port = [int]$match.Matches[0].Groups[2].Value
        }
    }

    Wait-Until -TimeoutSeconds 300 -Description "backend /health ($Phase)" -Condition {
        if ($app.HasExited) { throw "FATAL: App exited before health with code $($app.ExitCode)" }
        # A crash-looping sidecar keeps the shell alive (banner), so
        # app-exit alone never fires; the termination line is the
        # fail-fast evidence instead of burning the full timeout.
        $terminated = @(Get-NewLines $script:ShellLog $shellOffset |
            Select-String -Pattern 'sidecar terminated')
        if ($terminated) {
            throw "FATAL: Sidecar terminated before health ($Phase): $($terminated[-1].Line)"
        }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$($sidecar.Port)/health" -TimeoutSec 3
            # Per-launch health identity must be present; the shell
            # additionally verifies the signed nonce proof before it
            # hides the splash, which this script cannot forge.
            if ($health.status -eq 'healthy' -and
                -not [string]::IsNullOrWhiteSpace([string]$health.instance_id)) {
                $script:HealthInstanceId = [string]$health.instance_id
                return $true
            }
            return $false
        } catch {
            return $false
        }
    } | Out-Null

    $generation = [pscustomobject]@{
        Phase = $Phase
        App = $app
        ServePid = $sidecar.Pid
        Port = $sidecar.Port
        InstanceId = $script:HealthInstanceId
        StartedAt = $startedAt
        ShellOffset = $shellOffset
        SupervisorOffset = $supervisorOffset
        Workers = @{}
    }
    $script:Generation = $generation
    Write-Step "Backend healthy ($Phase): serve pid=$($sidecar.Pid) port=$($sidecar.Port)"
    return $generation
}

function Get-SupervisorEvents($Generation) {
    $events = @()
    foreach ($line in Get-NewLines $script:SupervisorLog $Generation.SupervisorOffset) {
        if (-not $line.Trim()) { continue }
        try { $events += ($line | ConvertFrom-Json) } catch { }
    }
    return @($events)
}

function Assert-NoSupervisorFailures($Generation) {
    $bad = @(Get-SupervisorEvents $Generation | Where-Object {
        $_.event -in @('exited', 'restart_scheduled', 'gave_up', 'spawn_failed')
    })
    if ($bad) {
        throw "FATAL: Supervisor failure event(s) during $($Generation.Phase): $($bad | ConvertTo-Json -Compress -Depth 5)"
    }
    $shellBad = @(Get-NewLines $script:ShellLog $Generation.ShellOffset |
        Select-String -Pattern 'sidecar terminated')
    if ($shellBad) {
        throw "FATAL: Sidecar terminated during $($Generation.Phase): $($shellBad[-1].Line)"
    }
}

function Assert-CommandLine($Process, [string[]]$Fragments, [string]$Role) {
    Assert-True ($null -ne $Process) "$Role process missing"
    Assert-True ($Process.ExecutablePath -eq $script:SidecarPath) `
        "$Role executable mismatch: $($Process.ExecutablePath)"
    foreach ($fragment in $Fragments) {
        Assert-True ($Process.CommandLine -like "*$fragment*") `
            "$Role command line missing '$fragment': $($Process.CommandLine)"
    }
}

function Wait-Workers($Generation) {
    Write-Step "Waiting for training-worker, light-worker and beat ($($Generation.Phase))"
    $expected = [ordered]@{
        'training-worker' = @{
            Queues = @('training'); Profile = 'training'; Pool = 'solo'; Concurrency = 1
            Fragments = @('worker', '--queues training', '--concurrency 1', '--pool solo')
        }
        'light-worker' = @{
            Queues = @('light', 'imports', 'agent'); Profile = 'light'; Pool = 'threads'; Concurrency = 2
            Fragments = @('worker', '--queues light,imports,agent', '--concurrency 2', '--pool threads')
        }
        'beat' = @{
            Queues = @('light'); Profile = 'beat'; Pool = $null; Concurrency = $null
            Fragments = @('beat', '--data-dir')
        }
    }

    $workers = Wait-Until -TimeoutSeconds 300 -Description "all supervised children ($($Generation.Phase))" -Condition {
        Assert-NoSupervisorFailures $Generation
        $events = @(Get-SupervisorEvents $Generation)
        $started = @($events | Where-Object { $_.event -eq 'started' })
        $byChild = @{}
        foreach ($name in $expected.Keys) {
            $startMatches = @($started | Where-Object { $_.child -eq $name })
            if ($startMatches.Count -gt 1) {
                throw "FATAL: Duplicate started events for $name during $($Generation.Phase)"
            }
            if ($startMatches.Count -eq 1) { $byChild[$name] = $startMatches[0] }
        }
        if ($byChild.Count -ne 3) { return $null }
        return $byChild
    }

    foreach ($name in $expected.Keys) {
        $event = $workers[$name]
        $spec = $expected[$name]
        Assert-True ($event.role -eq $name) "$name role mismatch: $($event.role)"
        Assert-True ((@($event.queues) -join ',') -eq ($spec.Queues -join ',')) `
            "$name queues mismatch: $(@($event.queues) -join ',')"
        Assert-True ($event.profile -eq $spec.Profile) "$name profile mismatch: $($event.profile)"
        if ($null -ne $spec.Pool) {
            Assert-True ($event.pool -eq $spec.Pool) "$name pool mismatch: $($event.pool)"
            Assert-True ([int]$event.concurrency -eq $spec.Concurrency) `
                "$name concurrency mismatch: $($event.concurrency)"
        }
        if ($name -eq 'beat') {
            Assert-True ($event.schedule -eq 'maintenance.run') `
                "beat schedule mismatch: $($event.schedule)"
        }
        $process = Get-ProcessById ([int]$event.pid)
        Assert-CommandLine $process $spec.Fragments $name
        Assert-True ([int]$process.ParentProcessId -eq [int]$Generation.ServePid) `
            "$name parent $($process.ParentProcessId) != serve $($Generation.ServePid)"
        $Generation.Workers[$name] = [pscustomobject]@{
            Pid = [int]$event.pid
            Event = $event
            Process = $process
        }
    }

    $serve = Get-ProcessById ([int]$Generation.ServePid)
    Assert-CommandLine $serve @('serve', '--data-dir', "--port $($Generation.Port)") 'serve'
    Assert-True ([int]$serve.ParentProcessId -eq [int]$Generation.App.Id) `
        "serve parent $($serve.ParentProcessId) != app $($Generation.App.Id)"

    # Sustained observation: same PIDs, health, and no failure events.
    Write-Step "Observing supervised children for 30 seconds ($($Generation.Phase))"
    foreach ($tick in 1..6) {
        Start-Sleep -Seconds 5
        Assert-NoSupervisorFailures $Generation
        foreach ($name in $expected.Keys) {
            $pidToCheck = $Generation.Workers[$name].Pid
            Assert-True ($null -ne (Get-ProcessById $pidToCheck)) `
                "$name pid $pidToCheck died during sustained observation"
        }
        $healthy = $false
        foreach ($attempt in 1..3) {
            try {
                $health = Invoke-RestMethod -Uri "http://127.0.0.1:$($Generation.Port)/health" -TimeoutSec 5
                if ($health.status -eq 'healthy') { $healthy = $true; break }
            } catch { Start-Sleep -Seconds 2 }
        }
        Assert-True $healthy "Backend unhealthy during sustained observation"
    }

    # Beat schedule state must exist in the per-user data dir and be
    # touched by this generation. Celery's shelve backend may use
    # .db/.dat/.bak suffixes depending on the dbm implementation.
    # 'started' is spawn, not readiness: beat still has to import
    # Celery/settings/task modules (frozen, Defender-scanned, three
    # siblings importing in parallel) before the scheduler writes
    # its state file. Wait for the file instead of asserting it
    # exists ~30s after spawn.
    $newestBeat = Wait-Until -TimeoutSeconds 180 `
        -Description "beat schedule state file ($($Generation.Phase))" -Condition {
            Assert-NoSupervisorFailures $Generation
            $beatFiles = @(Get-ChildItem $script:DataDir -File -Filter 'beat-schedule*' -ErrorAction SilentlyContinue |
                Where-Object { $_.Length -gt 0 })
            if ($beatFiles.Count -lt 1) { return $null }
            return ($beatFiles | Sort-Object LastWriteTime -Descending | Select-Object -First 1)
        }
    # No mtime freshness assert: the only desktop schedule runs
    # every 900s, so a healthy beat may not rewrite its shelve
    # state during a short generation. Live process + state file
    # + exactly-one-process below is the honest proof.
    $beatProcesses = @(Get-BackendProcesses | Where-Object {
        $_.CommandLine -match '(^|\s)beat(\s|$)'
    })
    Assert-True ($beatProcesses.Count -eq 1) "Expected exactly one beat process, found $($beatProcesses.Count)"

    $script:Evidence["workers_$($Generation.Phase)"] = [ordered]@{
        serve_pid = $Generation.ServePid
        port = $Generation.Port
        training_worker_pid = $Generation.Workers['training-worker'].Pid
        light_worker_pid = $Generation.Workers['light-worker'].Pid
        beat_pid = $Generation.Workers['beat'].Pid
        beat_schedule_file = $newestBeat.Name
        beat_schedule_bytes = $newestBeat.Length
    }
    Write-Step "All supervised children proven ($($Generation.Phase))"
}

function Assert-LaunchSecretGuards($Generation) {
    # Forgeable loopback headers alone must no longer mint a
    # session: no secret and a wrong secret both get 403. Only the
    # shell/webview know this launch's secret.
    foreach ($headers in @(
        @{ Origin = 'http://tauri.localhost'; 'X-Melyron-Desktop-Session' = '1' },
        @{ Origin = 'http://tauri.localhost'; 'X-Melyron-Desktop-Session' = '1';
           'X-Melyron-Desktop-Launch-Secret' = ('0' * 64) }
    )) {
        $status = $null
        try {
            Invoke-RestMethod -Method Post `
                -Uri "http://127.0.0.1:$($Generation.Port)/api/auth/desktop-session" `
                -Headers $headers -TimeoutSec 30 | Out-Null
        } catch {
            if ($_.Exception.Response) {
                $status = [int]$_.Exception.Response.StatusCode
            }
        }
        Assert-True ($status -eq 403) `
            "Desktop session without the launch secret must be 403, got $status"
    }
    # Health identity is per-launch and carries no secret.
    $health = Invoke-RestMethod `
        -Uri "http://127.0.0.1:$($Generation.Port)/health" -TimeoutSec 10
    Assert-True ($health.instance_id -eq $Generation.InstanceId) `
        'Health instance_id changed within one launch'
    Write-Step "Launch-secret guards proven ($($Generation.Phase)): session 403 without secret, health instance present"
}

function Get-DesktopHeaders($Generation) {
    Assert-LaunchSecretGuards $Generation
    # The smoke cannot call desktop-session over HTTP anymore (by
    # design: it does not know the per-launch secret). It mints its
    # token through the sidecar's local CLI instead, which requires
    # read access to the per-user data dir -- the same-user trust
    # boundary the data already has, and no new HTTP auth path.
    $stdout = Join-Path $DiagnosticsDir "smoke-token-$($Generation.Phase).stdout.txt"
    $stderr = Join-Path $DiagnosticsDir "smoke-token-$($Generation.Phase).stderr.txt"
    $process = Start-Process $script:SidecarPath -ArgumentList @(
        'smoke-desktop-token',
        '--data-dir', $script:DataDir,
        '--port', [string]$Generation.Port
    ) -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    if (-not $process.WaitForExit(180000)) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        Remove-Item $stdout -Force -ErrorAction SilentlyContinue
        throw 'Smoke desktop token CLI timed out'
    }
    $output = if (Test-Path $stdout) { Get-Content $stdout -Raw } else { '' }
    # The stdout file holds a live access token: remove it before
    # any diagnostics upload can include it.
    Remove-Item $stdout -Force -ErrorAction SilentlyContinue
    if ($process.ExitCode -ne 0) {
        $errorOutput = if (Test-Path $stderr) { Get-Content $stderr -Raw } else { '' }
        throw "Smoke desktop token CLI failed, exit=$($process.ExitCode): $errorOutput"
    }
    $jsonLine = @($output -split "`r?`n" | Where-Object { $_.Trim().StartsWith('{') })[-1]
    $response = $jsonLine | ConvertFrom-Json
    Assert-True (-not [string]::IsNullOrWhiteSpace($response.access_token)) `
        'Smoke desktop token CLI did not return an access token'
    # The token is used only in-memory for this smoke process and is
    # never written to diagnostics.
    return @{ Authorization = "Bearer $($response.access_token)" }
}

function Invoke-LightTask($Generation, [string]$Phase) {
    Write-Step "Submitting real light-queue task ($Phase)"
    $stdout = Join-Path $DiagnosticsDir "light-task-$Phase.stdout.txt"
    $stderr = Join-Path $DiagnosticsDir "light-task-$Phase.stderr.txt"
    $process = Start-Process $script:SidecarPath -ArgumentList @(
        'smoke-light-task',
        '--data-dir', $script:DataDir,
        '--port', [string]$Generation.Port,
        '--timeout', '300'
    ) -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    if (-not $process.WaitForExit(360000)) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        throw "Light-task diagnostic timed out ($Phase)"
    }
    $output = if (Test-Path $stdout) { Get-Content $stdout -Raw } else { '' }
    if ($process.ExitCode -ne 0) {
        $errorOutput = if (Test-Path $stderr) { Get-Content $stderr -Raw } else { '' }
        throw "Light-task diagnostic failed ($Phase), exit=$($process.ExitCode): $errorOutput $output"
    }
    $jsonLine = @($output -split "`r?`n" | Where-Object { $_.Trim().StartsWith('{') })[-1]
    $result = $jsonLine | ConvertFrom-Json
    Assert-True ($result.queue -eq 'light') "Light task queue mismatch: $($result.queue)"
    Assert-True ($result.status -eq 'SUCCESS') "Light task status mismatch: $($result.status)"
    Assert-True ($result.result.status -eq 'disabled_desktop') `
        "Light task result mismatch: $($result.result.status)"

    # Independently prove the result was persisted in results.db.
    $env:MELYRON_SMOKE_TASK_ID = [string]$result.task_id
    $env:MELYRON_SMOKE_RESULTS_DB = Join-Path $script:DataDir 'results.db'
    $python = @'
import os
import sqlite3

path = os.environ["MELYRON_SMOKE_RESULTS_DB"]
task_id = os.environ["MELYRON_SMOKE_TASK_ID"]
conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
try:
    row = conn.execute(
        "SELECT status FROM celery_taskmeta WHERE task_id = ?",
        (task_id,),
    ).fetchone()
finally:
    conn.close()
if row is None or row[0] != "SUCCESS":
    raise SystemExit(f"persisted Celery result missing/not SUCCESS: {row!r}")
print(row[0])
'@
    $pythonStderr = Join-Path $DiagnosticsDir "light-task-$Phase.dbcheck.stderr.txt"
    $persisted = ($python | python - 2>$pythonStderr | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $persisted -ne 'SUCCESS') {
        $pythonError = if (Test-Path $pythonStderr) { Get-Content $pythonStderr -Raw } else { '' }
        throw "Persisted light-task result verification failed ($Phase): stdout=$persisted stderr=$pythonError"
    }
    Remove-Item Env:MELYRON_SMOKE_TASK_ID -ErrorAction SilentlyContinue
    Remove-Item Env:MELYRON_SMOKE_RESULTS_DB -ErrorAction SilentlyContinue
    $script:Evidence["light_task_$Phase"] = [ordered]@{
        task_id = $result.task_id
        queue = $result.queue
        status = $result.status
        persisted_status = $persisted
    }
    Write-Step "Light-worker round trip proven ($Phase): $($result.task_id)"
}

function Invoke-AutoMlRun($Generation, $Headers) {
    Write-Step 'Uploading deterministic tabular dataset and starting Standard AutoML'
    $csvPath = Join-Path $DiagnosticsDir 'windows-smoke-dataset.csv'
    $rows = @('feature_a,feature_b,label')
    foreach ($i in 0..79) {
        $a = $i % 20
        $b = [math]::Floor($i / 4) % 10
        $label = if (($a + $b) -ge 14) { 'yes' } else { 'no' }
        $rows += "$a,$b,$label"
    }
    $rows | Set-Content $csvPath -Encoding ascii

    # The packaged webview is cross-origin to the sidecar, so the
    # browser preflights the upload. A missing allow_headers entry
    # (Idempotency-Key) rejected that preflight and real uploads
    # failed as network errors while this direct-API smoke passed.
    # Prove the exact preflight the webview sends is accepted.
    try {
        $preflight = Invoke-WebRequest -Method Options `
            -Uri "http://127.0.0.1:$($Generation.Port)/api/sessions/upload" `
            -Headers @{
                Origin = 'http://tauri.localhost'
                'Access-Control-Request-Method' = 'POST'
                'Access-Control-Request-Headers' = 'authorization,content-type,idempotency-key,x-csrf-token,x-melyron-desktop-session,x-melyron-desktop-launch-secret'
                'Access-Control-Request-Private-Network' = 'true'
            } -TimeoutSec 30
    } catch {
        throw "FATAL: Upload CORS preflight rejected: $(Get-HttpErrorText $_)"
    }
    Assert-True ($preflight.StatusCode -eq 200) `
        "Upload CORS preflight status $($preflight.StatusCode)"
    $allowHeaders = [string]$preflight.Headers['Access-Control-Allow-Headers']
    Assert-True ($allowHeaders -match 'idempotency-key') `
        "Upload CORS preflight does not allow Idempotency-Key: $allowHeaders"
    Assert-True ($allowHeaders -match 'x-melyron-desktop-launch-secret') `
        "CORS preflight does not allow the launch-secret header: $allowHeaders"
    Write-Step 'Upload CORS preflight proven (Idempotency-Key allowed)'

    $uploadHeaders = @{
        Authorization = $Headers.Authorization
        'Idempotency-Key' = [guid]::NewGuid().ToString()
    }
    try {
        $session = Invoke-RestMethod -Method Post `
            -Uri "http://127.0.0.1:$($Generation.Port)/api/sessions/upload" `
            -Headers $uploadHeaders `
            -Form @{
                name = 'Windows runtime smoke dataset'
                target_column = 'label'
                file = Get-Item $csvPath
            } -TimeoutSec 120
    } catch {
        throw "Dataset upload failed: $(Get-HttpErrorText $_)"
    }
    Assert-True (-not [string]::IsNullOrWhiteSpace($session.id)) 'Upload did not return a session id'

    $runHeaders = @{
        Authorization = $Headers.Authorization
        'Idempotency-Key' = [guid]::NewGuid().ToString()
    }
    $body = @{
        session_id = $session.id
        options = @{
            target_column = 'label'
            task_type = 'classification'
            model_selection = @('DecisionTree')
            cv_folds = 2
            tuning_enabled = $false
            feature_selection_opt_out = $true
            random_state = 42
        }
    } | ConvertTo-Json -Depth 6
    try {
        $accepted = Invoke-RestMethod -Method Post `
            -Uri "http://127.0.0.1:$($Generation.Port)/api/runs/standard" `
            -Headers $runHeaders -ContentType 'application/json' -Body $body -TimeoutSec 120
    } catch {
        throw "Standard run submission failed: $(Get-HttpErrorText $_)"
    }
    Assert-True (-not [string]::IsNullOrWhiteSpace($accepted.run_id)) 'Standard run was not accepted'
    Write-Step "Standard AutoML queued: session=$($session.id) run=$($accepted.run_id)"

    # Access tokens live 15 minutes; a slow-but-healthy run must
    # not turn into 401 polling until the 900s timeout. Refresh
    # the desktop session well inside the token lifetime.
    $script:AutoMlHeaders = $Headers
    $script:AutoMlHeadersAt = Get-Date
    $run = Wait-Until -TimeoutSeconds 900 -PollSeconds 5 `
        -Description 'bounded Standard AutoML run' -Condition {
            Assert-NoSupervisorFailures $Generation
            if (((Get-Date) - $script:AutoMlHeadersAt).TotalSeconds -gt 600) {
                $script:AutoMlHeaders = Get-DesktopHeaders $Generation
                $script:AutoMlHeadersAt = Get-Date
            }
            try {
                $current = Invoke-RestMethod -Method Get `
                    -Uri "http://127.0.0.1:$($Generation.Port)/api/runs/$($accepted.run_id)" `
                    -Headers $script:AutoMlHeaders -TimeoutSec 30
            } catch {
                throw "AutoML status poll failed: $(Get-HttpErrorText $_)"
            }
            $current | ConvertTo-Json -Depth 8 |
                Set-Content (Join-Path $DiagnosticsDir 'automl-run-last.json') -Encoding utf8
            Write-Step "AutoML status=$($current.status) progress=$($current.progress_percent) step=$($current.current_step)"
            if ($current.status -in @('failed', 'cancelled', 'partially_completed')) {
                throw "FATAL: AutoML run ended $($current.status): $($current.error_code) $($current.error_message) message=$($current.message)"
            }
            if ($current.status -eq 'succeeded') { return $current }
            return $null
        }

    $run | ConvertTo-Json -Depth 8 |
        Set-Content (Join-Path $DiagnosticsDir 'automl-run.json') -Encoding utf8
    $session | ConvertTo-Json -Depth 8 |
        Set-Content (Join-Path $DiagnosticsDir 'automl-session.json') -Encoding utf8

    # Verify metrics/model/report registration directly in the real
    # desktop SQLite database. This is read-only and does not alter
    # run state.
    $env:MELYRON_SMOKE_DB = Join-Path $script:DataDir 'melyron.db'
    $env:MELYRON_SMOKE_RUN_ID = [string]$accepted.run_id
    $env:MELYRON_SMOKE_SESSION_ID = [string]$session.id
    $python = @'
import json
import os
import sqlite3
import uuid
from pathlib import Path


def _id_forms(value):
    # The API returns hyphenated UUIDs, but the models use the
    # PostgreSQL UUID type with as_uuid=False, which stores the
    # 32-char dehyphenated hex form on SQLite. A raw lookup by
    # the API form therefore finds no row even after a fully
    # successful run (proven against SQLAlchemy 2.0.59). Match
    # either stored form of the exact same id.
    parsed = uuid.UUID(value)
    return (str(parsed), parsed.hex)


run_ids = _id_forms(os.environ["MELYRON_SMOKE_RUN_ID"])
session_ids = _id_forms(os.environ["MELYRON_SMOKE_SESSION_ID"])
conn = sqlite3.connect(
    f"file:{os.environ['MELYRON_SMOKE_DB']}?mode=ro", uri=True, timeout=30
)
conn.row_factory = sqlite3.Row
try:
    run = conn.execute(
        "SELECT id, session_id, status, task_id, config_json "
        "FROM analysis_runs WHERE id IN (?, ?)",
        run_ids,
    ).fetchone()
    if run is None or run["status"] != "succeeded":
        total = conn.execute(
            "SELECT COUNT(*) FROM analysis_runs"
        ).fetchone()[0]
        raise SystemExit(
            "run row missing/not succeeded: "
            f"{dict(run) if run else None} "
            f"(looked up {run_ids!r}, analysis_runs rows={total})"
        )
    config = json.loads(run["config_json"])
    if config.get("execution_kind") != "standard_automl":
        raise SystemExit("run execution_kind is not standard_automl")
    version = conn.execute(
        """
        SELECT mv.model_name, mv.artifact_uri, mv.metrics_json
        FROM model_versions mv
        JOIN experiments e ON e.id = mv.experiment_id
        WHERE e.run_id IN (?, ?) AND e.session_id IN (?, ?)
        ORDER BY mv.created_at DESC
        LIMIT 1
        """,
        (*run_ids, *session_ids),
    ).fetchone()
    if version is None:
        raise SystemExit("model version was not registered")
    metrics = json.loads(version["metrics_json"])
    if not isinstance(metrics.get("best_score"), (int, float)):
        raise SystemExit(f"best_score metric missing: {metrics!r}")
    if not Path(version["artifact_uri"]).is_file():
        raise SystemExit(f"model artifact missing: {version['artifact_uri']}")
    # The report artifact must belong to this smoke session (the
    # session filter above) and be a real PDF: an html_only
    # fallback registers the same artifact_type with an .html
    # file, so existence alone proves nothing. Require the .pdf
    # extension (case-insensitive), a non-empty file, and the
    # %PDF- signature at offset 0.
    reports = conn.execute(
        "SELECT file_path FROM artifacts WHERE session_id IN (?, ?) "
        "AND artifact_type = 'report'",
        session_ids,
    ).fetchall()
    report_pdf = None
    report_rejections = []
    for row in reports:
        candidate = Path(row["file_path"])
        if candidate.suffix.casefold() != ".pdf":
            report_rejections.append(
                f"{candidate} (extension {candidate.suffix!r} is not .pdf)"
            )
            continue
        if not candidate.is_file():
            report_rejections.append(f"{candidate} (file missing)")
            continue
        size = candidate.stat().st_size
        if size <= 0:
            report_rejections.append(f"{candidate} (empty file)")
            continue
        with candidate.open("rb") as stream:
            signature = stream.read(5)
        if signature != b"%PDF-":
            report_rejections.append(
                f"{candidate} (size={size}, signature={signature!r} "
                "is not %PDF-)"
            )
            continue
        report_pdf = {
            "path": str(candidate),
            "name": candidate.name,
            "size_bytes": size,
            "signature_ok": True,
        }
        break
    if report_pdf is None:
        raise SystemExit(
            "no real PDF report artifact for this session: "
            f"registered={len(reports)} "
            f"rejected={report_rejections!r}"
        )
    print(json.dumps({
        "run_status": run["status"],
        "task_id": run["task_id"],
        "model_name": version["model_name"],
        "best_score": metrics["best_score"],
        "model_artifact_exists": True,
        "report_artifact_exists": True,
        "report_pdf": report_pdf,
    }, sort_keys=True))
finally:
    conn.close()
'@
    $pythonStderr = Join-Path $DiagnosticsDir 'automl-dbcheck.stderr.txt'
    $dbEvidence = ($python | python - 2>$pythonStderr | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        $pythonError = if (Test-Path $pythonStderr) { Get-Content $pythonStderr -Raw } else { '' }
        throw "AutoML database/artifact verification failed: stdout=$dbEvidence stderr=$pythonError"
    }
    $dbEvidence | Set-Content (Join-Path $DiagnosticsDir 'automl-db-evidence.json') -Encoding utf8
    Remove-Item Env:MELYRON_SMOKE_DB -ErrorAction SilentlyContinue
    Remove-Item Env:MELYRON_SMOKE_RUN_ID -ErrorAction SilentlyContinue
    Remove-Item Env:MELYRON_SMOKE_SESSION_ID -ErrorAction SilentlyContinue

    $script:Evidence['automl'] = [ordered]@{
        session_id = $session.id
        run_id = $accepted.run_id
        status = $run.status
        db_evidence = ($dbEvidence | ConvertFrom-Json)
    }
    Write-Step "Standard AutoML proven through training worker: $($accepted.run_id)"
    return [pscustomobject]@{ SessionId = $session.id; RunId = $accepted.run_id }
}

function Stop-AppGeneration($Generation, [switch]$Graceful) {
    if ($Graceful) {
        # Batch 03 shutdown policy: with no active work the window
        # close must go through immediately (no warning dialog)
        # and the shell must shut the sidecar down gracefully --
        # no orphans, SQLite unlocked, data persisted (asserted by
        # the restart generation). CloseMainWindow is the real
        # user close path (WM_CLOSE), unlike Stop-Process -Force.
        Write-Step "Gracefully closing Tauri window and verifying no orphans ($($Generation.Phase))"
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$($Generation.Port)/health" -TimeoutSec 5
        Assert-True ($null -ne $health.active_work) 'Health active_work counts missing on desktop'
        Assert-True ([int]$health.active_work.total -eq 0) "Expected no active work before graceful close, got $($health.active_work | ConvertTo-Json -Compress)"
        if (-not $Generation.App.HasExited) {
            $closed = $Generation.App.CloseMainWindow()
            Assert-True $closed 'CloseMainWindow found no main window to close'
        }
        Wait-Until -TimeoutSeconds 60 -Description "app process exit after graceful close ($($Generation.Phase))" -Condition {
            return $Generation.App.HasExited
        } | Out-Null
    } else {
        Write-Step "Force-closing Tauri shell and verifying no orphans ($($Generation.Phase))"
        if (-not $Generation.App.HasExited) {
            Stop-Process -Id $Generation.App.Id -Force
        }
    }
    Wait-Until -TimeoutSeconds 60 -Description "all backend processes to exit ($($Generation.Phase))" -Condition {
        return (-not (Get-BackendProcesses))
    } | Out-Null

    foreach ($dbName in @('melyron.db', 'broker.db', 'results.db', 'state.db')) {
        $path = Join-Path $script:DataDir $dbName
        if (-not (Test-Path $path)) { continue }
        # Bounded retry: a transient Defender/indexer hold on a
        # freshly written DB is not an orphan process. A real
        # leftover holder still fails after the window.
        $deadline = (Get-Date).AddSeconds(15)
        $lastError = $null
        $opened = $false
        while ((Get-Date) -lt $deadline) {
            $stream = $null
            try {
                $stream = [System.IO.File]::Open(
                    $path,
                    [System.IO.FileMode]::Open,
                    [System.IO.FileAccess]::ReadWrite,
                    [System.IO.FileShare]::None
                )
                $opened = $true
                break
            } catch {
                $lastError = $_
                Start-Sleep -Seconds 1
            } finally {
                if ($stream) { $stream.Dispose() }
            }
        }
        if (-not $opened) {
            throw "SQLite file still held after shutdown: $path ($($lastError.Exception.Message))"
        }
    }
    if ($script:AppProcess -and $script:AppProcess.Id -eq $Generation.App.Id) {
        $script:AppProcess = $null
    }
    Write-Step "Shutdown clean; no orphan backend and SQLite files unlocked ($($Generation.Phase))"
}

function Get-SecretsHash {
    $path = Join-Path $script:DataDir 'secrets.env'
    Assert-True (Test-Path $path) 'secrets.env missing'
    return (Get-FileHash $path -Algorithm SHA256).Hash
}

function Assert-PersistedRun($Generation, $Headers, $AutoMl) {
    $run = Invoke-RestMethod -Method Get `
        -Uri "http://127.0.0.1:$($Generation.Port)/api/runs/$($AutoMl.RunId)" `
        -Headers $Headers -TimeoutSec 30
    Assert-True ($run.status -eq 'succeeded') `
        "Persisted AutoML run status changed after restart/upgrade: $($run.status)"
    $session = Invoke-RestMethod -Method Get `
        -Uri "http://127.0.0.1:$($Generation.Port)/api/sessions/$($AutoMl.SessionId)" `
        -Headers $Headers -TimeoutSec 30
    Assert-True ($session.id -eq $AutoMl.SessionId) 'Persisted session missing after restart/upgrade'
}

function Uninstall-App {
    Write-Step 'Uninstalling and verifying install removal with user data preserved'
    $uninstaller = Join-Path $script:InstallDir 'uninstall.exe'
    Assert-True (Test-Path $uninstaller) "Uninstaller missing: $uninstaller"
    # Shortcuts must exist before uninstall so their removal below
    # is a real assertion, not a vacuous one.
    $shortcutPaths = @(
        (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Melyron.lnk'),
        (Join-Path ([Environment]::GetFolderPath('Programs')) 'Melyron.lnk'),
        (Join-Path ([Environment]::GetFolderPath('Programs')) 'Melyron\Melyron.lnk')
    )
    $shortcutsBefore = @($shortcutPaths | Where-Object { Test-Path $_ })
    Assert-True ($shortcutsBefore.Count -ge 1) `
        'No Melyron shortcut existed before uninstall; removal cannot be proven'
    Assert-True ($null -ne (Get-DisplayVersion)) `
        'Uninstall registry entry missing before uninstall'
    $process = Start-Process $uninstaller -ArgumentList '/S' -PassThru -Wait
    if ($process.ExitCode -ne 0) {
        throw "Uninstaller exited with code $($process.ExitCode)"
    }
    # NSIS uninstallers can relaunch a child copy; wait for the actual
    # install payload to disappear instead of trusting the parent exit.
    Wait-Until -TimeoutSeconds 120 -Description 'installed app removal' -Condition {
        return (-not (Test-Path $script:AppPath) -and -not (Get-BackendProcesses))
    } | Out-Null
    Assert-True (-not (Test-Path $script:SidecarPath)) `
        'Sidecar remained after uninstall'
    Assert-True (-not (Test-Path (Join-Path $script:InstallDir '_internal'))) `
        '_internal remained after uninstall'
    Assert-True (-not (Test-Path $uninstaller)) `
        'Uninstaller remained after uninstall (repeated uninstall must be impossible)'
    Assert-True (-not (Get-InstallDirProcesses)) `
        'Processes from the install dir survived uninstall'
    foreach ($shortcut in $shortcutPaths) {
        Assert-True (-not (Test-Path $shortcut)) `
            "Shortcut survived uninstall: $shortcut"
    }
    Assert-True ($null -eq (Get-DisplayVersion)) `
        'Uninstall registry entry survived uninstall'
    # The app creates no service or scheduled task; assert none
    # exists after uninstall so a future addition cannot silently
    # leave one orphaned.
    $services = @(Get-Service -Name 'Melyron*' -ErrorAction SilentlyContinue)
    Assert-True ($services.Count -eq 0) 'A Melyron service remained after uninstall'
    $tasks = @(Get-ScheduledTask -TaskName 'Melyron*' -ErrorAction SilentlyContinue)
    Assert-True ($tasks.Count -eq 0) 'A Melyron scheduled task remained after uninstall'
    # Data policy: silent uninstall never deletes user data. Only
    # the GUI delete-app-data checkbox may, and only when checked.
    Assert-True (Test-Path (Join-Path $script:DataDir 'melyron.db')) `
        'User database was deleted by uninstall'
    Assert-True (Test-Path (Join-Path $script:DataDir 'secrets.env')) `
        'User secrets were deleted by uninstall'
    Assert-True (Test-Path (Join-Path $script:DataDir 'smoke-user-data-marker.txt')) `
        'User data marker was deleted by uninstall'
    $script:Evidence['uninstall'] = [ordered]@{
        shortcuts_removed = $shortcutsBefore.Count
        registry_entry_removed = $true
        services_or_tasks_remaining = 0
        user_data_preserved = $true
    }
    Write-Step 'Uninstall proven; payload/shortcuts/registry removed, per-user data preserved by policy'
}

function Assert-WebView2Runtime {
    # Batch 08: the installer uses the WebView2 download
    # bootstrapper. After a successful install the runtime must be
    # registered (per-machine or per-user EdgeUpdate client, pv
    # other than 0.0.0.0); if it is not, the app cannot open a
    # window and the install must not be reported as proven.
    $guid = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
    $paths = @(
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\$guid",
        "HKLM:\SOFTWARE\Microsoft\EdgeUpdate\Clients\$guid",
        "HKCU:\SOFTWARE\Microsoft\EdgeUpdate\Clients\$guid"
    )
    foreach ($path in $paths) {
        $pv = $null
        try { $pv = (Get-ItemProperty -Path $path -Name pv -ErrorAction Stop).pv } catch { }
        if ($pv -and $pv -ne '0.0.0.0') {
            $script:Evidence['webview2_runtime'] = $pv
            Write-Step "WebView2 Runtime present: $pv"
            return
        }
    }
    throw 'WebView2 Runtime not registered after install (bootstrapper download failed?)'
}

function Invoke-SidecarSelfCheck {
    # Batch 08 frozen-bundle completeness: run the INSTALLED
    # sidecar's self-check (every subsystem imported + exercised)
    # with Python environment variables scrubbed, so it cannot
    # silently fall back to a developer Python on the runner.
    # A throwaway data dir keeps the probe out of the real one.
    $stdout = Join-Path $DiagnosticsDir 'sidecar-self-check.stdout.txt'
    $stderr = Join-Path $DiagnosticsDir 'sidecar-self-check.stderr.txt'
    # Outside DiagnosticsDir: the probe generates a secrets.env in
    # its data dir, which must never enter the diagnostics artifact.
    $checkDataDir = Join-Path $env:TEMP "melyron-selfcheck-$PID"
    $saved = @{}
    foreach ($name in @('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV')) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $null)
    }
    try {
        $process = Start-Process $script:SidecarPath -ArgumentList @(
            'self-check', '--data-dir', $checkDataDir
        ) -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        if (-not $process.WaitForExit(600000)) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            throw 'Sidecar self-check timed out'
        }
    } finally {
        foreach ($name in $saved.Keys) {
            [Environment]::SetEnvironmentVariable($name, $saved[$name])
        }
        Remove-Item $checkDataDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    $output = if (Test-Path $stdout) { Get-Content $stdout -Raw } else { '' }
    if ($process.ExitCode -ne 0) {
        $errorOutput = if (Test-Path $stderr) { Get-Content $stderr -Raw } else { '' }
        throw "Sidecar self-check failed, exit=$($process.ExitCode): $errorOutput $output"
    }
    $jsonLine = @($output -split "`r?`n" | Where-Object { $_.Trim().StartsWith('{') })[-1]
    $report = $jsonLine | ConvertFrom-Json
    Assert-True ($report.ok -eq $true) 'Sidecar self-check reported not ok'
    Assert-True ($report.frozen -eq $true) 'Sidecar self-check ran unfrozen'
    $failed = @($report.checks | Where-Object { -not $_.ok })
    Assert-True ($failed.Count -eq 0) "Sidecar self-check failed probes: $($failed.name -join ', ')"
    $script:Evidence['sidecar_self_check'] = [ordered]@{
        probes = @($report.checks).Count
        frozen = $report.frozen
        version = $report.version
    }
    Write-Step "Sidecar self-check proven on installed app: $(@($report.checks).Count) probes, frozen"
}

try {
    Assert-True (-not (Get-BackendProcesses)) 'Backend process already running before smoke test'
    Assert-True (-not (Get-Process Melyron -ErrorAction SilentlyContinue)) `
        'Melyron app already running before smoke test'

    if ($PreviousInstallerPath) {
        Install-App 'clean-previous-version' $PreviousInstallerPath
        $script:Evidence['upgrade_proof'] = 'two-version'
        $script:Evidence['previous_display_version'] = Get-DisplayVersion
    } else {
        Install-App 'clean'
        # Honest label: same-version reinstall with a simulated
        # payload change. It proves stale-file removal, payload
        # replacement and data preservation, NOT a schema
        # migration from an older release (that needs
        # -PreviousInstallerPath with a genuinely older build).
        $script:Evidence['upgrade_proof'] = 'simulated-payload-change'
    }

    Assert-WebView2Runtime
    Invoke-SidecarSelfCheck

    $first = Start-AppGeneration 'first'
    # Batch 06 single-instance proof: a second launch while the app
    # is running must exit promptly (focusing the running window)
    # and must not spawn a competing sidecar against the same data
    # dir. The backend process set must be unchanged afterwards.
    $backendsBefore = @((Get-BackendProcesses) | ForEach-Object { $_.ProcessId } | Sort-Object)
    $secondLaunch = Start-Process $script:AppPath -PassThru
    $exited = $secondLaunch.WaitForExit(60000)
    Assert-True $exited 'Second launch did not exit (single-instance broken)'
    Start-Sleep -Seconds 3
    $backendsAfter = @((Get-BackendProcesses) | ForEach-Object { $_.ProcessId } | Sort-Object)
    Assert-True (($backendsBefore -join ',') -eq ($backendsAfter -join ',')) `
        "Second launch changed the backend process set: $($backendsBefore -join ',') -> $($backendsAfter -join ',')"
    Assert-True (-not $first.App.HasExited) 'First instance died after second launch'
    Write-Step 'Single-instance proven: second launch exited, backend set unchanged'
    Wait-Workers $first
    $headers = Get-DesktopHeaders $first
    Invoke-LightTask $first 'first'
    $automl = Invoke-AutoMlRun $first $headers
    Assert-NoSupervisorFailures $first
    $secretsHash = Get-SecretsHash
    # User-data marker outside the database: must survive upgrade
    # and uninstall (data policy), like models/reports/settings do.
    'user data' | Set-Content (Join-Path $script:DataDir 'smoke-user-data-marker.txt') -Encoding ascii
    # First generation closes gracefully (Batch 03 policy); the
    # restart/upgrade generations keep the force-close crash path.
    Stop-AppGeneration $first -Graceful

    $second = Start-AppGeneration 'restart'
    Assert-True ($second.InstanceId -ne $first.InstanceId) `
        'Health instance_id did not rotate across app launches'
    Wait-Workers $second
    $headers = Get-DesktopHeaders $second
    Assert-PersistedRun $second $headers $automl
    Assert-True ((Get-SecretsHash) -eq $secretsHash) 'Secrets changed across restart'
    Invoke-LightTask $second 'restart'
    Assert-NoSupervisorFailures $second

    # Upgrade safety, with the app still RUNNING: stale files in
    # the old PyInstaller tree must be removed, a corrupted payload
    # file must be replaced, user data/secrets must survive, and a
    # same-named process from another directory must not be killed.
    # The installer may either close the app and succeed, or refuse
    # with a non-zero exit; what it must never do is report success
    # while the old backend is alive over a half-replaced payload.
    $staleMarker = Join-Path $script:InstallDir '_internal/stale-melyron-smoke.txt'
    'stale' | Set-Content $staleMarker -Encoding ascii
    $staleNestedDir = Join-Path $script:InstallDir '_internal/stale-melyron-smoke-dir'
    New-Item -ItemType Directory -Force -Path $staleNestedDir | Out-Null
    'stale' | Set-Content (Join-Path $staleNestedDir 'nested.txt') -Encoding ascii
    $payloadFile = Get-ChildItem (Join-Path $script:InstallDir '_internal') `
        -Recurse -File -Filter '*.txt' | Select-Object -First 1
    Assert-True ($null -ne $payloadFile) 'No _internal .txt payload file found to corrupt'
    $payloadHashBefore = (Get-FileHash $payloadFile.FullName -Algorithm SHA256).Hash
    Add-Content $payloadFile.FullName 'melyron-smoke-corruption' -Encoding ascii
    Start-OtherNameProcess
    $upgradeExit = Invoke-InstallerRaw 'upgrade-while-running'
    $script:Evidence['upgrade_while_running_exit'] = $upgradeExit
    Assert-OtherNameProcessAlive 'upgrade-while-running'
    if ($upgradeExit -eq 0) {
        Wait-Until -TimeoutSeconds 60 -Description 'old app processes to exit after upgrade' -Condition {
            return (-not (Get-InstallDirProcesses))
        } | Out-Null
        $script:AppProcess = $null
        Write-Step 'Upgrade while running succeeded; old processes are gone'
    } else {
        # Refusal is acceptable only with the payload intact.
        Assert-True (Test-Path $script:AppPath) `
            'Refused upgrade-while-running still removed the app payload'
        Assert-True (Test-Path $script:SidecarPath) `
            'Refused upgrade-while-running still removed the sidecar'
        Write-Step 'Upgrade while running was refused cleanly; closing app and retrying'
        Stop-AppGeneration $second
        Install-App 'upgrade'
    }
    Assert-OtherNameProcessAlive 'upgrade'
    Assert-True (-not (Test-Path $staleMarker)) `
        'Stale _internal marker survived upgrade reinstall'
    Assert-True (-not (Test-Path $staleNestedDir)) `
        'Stale nested _internal directory survived upgrade reinstall'
    if (-not $PreviousInstallerPath) {
        # Same-version reinstall: the corrupted file must be back
        # to its exact original bytes. Across two real versions
        # the file content may legitimately differ, so only its
        # existence is asserted there (Install-App already did).
        Assert-True ((Get-FileHash $payloadFile.FullName -Algorithm SHA256).Hash -eq $payloadHashBefore) `
            'Corrupted payload file was not replaced by upgrade'
    }
    Assert-True ((Get-SecretsHash) -eq $secretsHash) 'Secrets changed across upgrade'
    Assert-True (Test-Path (Join-Path $script:DataDir 'melyron.db')) `
        'User database missing after upgrade'
    Assert-True (Test-Path (Join-Path $script:DataDir 'smoke-user-data-marker.txt')) `
        'User data marker missing after upgrade'
    $displayVersion = Get-DisplayVersion
    Assert-True (-not [string]::IsNullOrWhiteSpace($displayVersion)) `
        'DisplayVersion missing after upgrade'
    if ($PreviousInstallerPath) {
        Assert-True ($displayVersion -ne $script:Evidence['previous_display_version']) `
            'DisplayVersion did not change across the two-version upgrade'
    }
    $script:Evidence['display_version_after_upgrade'] = $displayVersion

    $third = Start-AppGeneration 'upgrade'
    Wait-Workers $third
    $headers = Get-DesktopHeaders $third
    Assert-PersistedRun $third $headers $automl
    Invoke-LightTask $third 'upgrade'
    Assert-NoSupervisorFailures $third
    Stop-AppGeneration $third

    # Downgrade refusal: pretend a much newer version is installed.
    # The installer must refuse BEFORE deleting anything (the stale
    # marker planted here must survive the refused run).
    'stale' | Set-Content $staleMarker -Encoding ascii
    $uninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Melyron'
    Set-ItemProperty -Path $uninstallKey -Name 'DisplayVersion' -Value '99.0.0'
    try {
        $downgradeExit = Invoke-InstallerRaw 'downgrade-refusal'
    } finally {
        Set-ItemProperty -Path $uninstallKey -Name 'DisplayVersion' -Value $displayVersion
    }
    Assert-True ($downgradeExit -ne 0) `
        'Installer accepted a downgrade over a newer installed version'
    Assert-True (Test-Path $staleMarker) `
        'Refused downgrade still deleted payload files'
    Assert-True (Test-Path $script:AppPath) 'Refused downgrade removed the app'
    Assert-OtherNameProcessAlive 'downgrade-refusal'
    $script:Evidence['downgrade_refusal_exit'] = $downgradeExit

    # Locked payload refusal: hold a payload DLL open with no
    # sharing. The installer must refuse before deleting anything,
    # then succeed once the lock is released (repeated install).
    $lockedFile = Get-ChildItem (Join-Path $script:InstallDir '_internal') `
        -Recurse -File -Filter '*.dll' | Select-Object -First 1
    Assert-True ($null -ne $lockedFile) 'No _internal .dll payload file found to lock'
    $lockStream = [System.IO.File]::Open(
        $lockedFile.FullName,
        [System.IO.FileMode]::Open,
        [System.IO.FileAccess]::Read,
        [System.IO.FileShare]::None
    )
    try {
        $lockedExit = Invoke-InstallerRaw 'locked-payload-refusal'
    } finally {
        $lockStream.Dispose()
    }
    Assert-True ($lockedExit -ne 0) `
        'Installer reported success over a locked payload file'
    Assert-True (Test-Path $staleMarker) `
        'Refused locked-payload install still deleted payload files'
    Assert-True (Test-Path $script:AppPath) `
        'Refused locked-payload install removed the app'
    Assert-OtherNameProcessAlive 'locked-payload-refusal'
    $script:Evidence['locked_payload_refusal_exit'] = $lockedExit

    Install-App 'repair-after-refusals'
    Assert-True (-not (Test-Path $staleMarker)) `
        'Stale marker survived the repair install after refusals'
    Assert-True ((Get-SecretsHash) -eq $secretsHash) `
        'Secrets changed across refusal/repair installs'
    $fourth = Start-AppGeneration 'repair'
    $headers = Get-DesktopHeaders $fourth
    Assert-PersistedRun $fourth $headers $automl
    Assert-NoSupervisorFailures $fourth
    Stop-AppGeneration $fourth -Graceful
    Assert-OtherNameProcessAlive 'repair'

    Uninstall-App
    Assert-OtherNameProcessAlive 'uninstall'
    $script:Evidence['result'] = 'passed'
    Write-Step 'Windows runtime verification passed'
} catch {
    $script:Evidence['result'] = 'failed'
    $script:Evidence['error'] = $_.Exception.Message
    # Job logs need admin rights; annotations are readable without
    # them. Surface the failure plus log tails in one flattened
    # annotation so the root cause is diagnosable from the check
    # page alone (diagnostics artifact remains the full record).
    try {
        $tails = @()
        foreach ($logPath in @($script:ShellLog, $script:SupervisorLog)) {
            if (Test-Path $logPath) {
                $tails += "== $logPath =="
                $tails += @(Get-Content $logPath -Tail 25 -ErrorAction SilentlyContinue)
            }
        }
        $elapsed = [int]((Get-Date) - $script:StartedAt).TotalSeconds
        $head = "step=[$($script:CurrentStep)] elapsed=${elapsed}s error=$($_.Exception.Message)"
        $flat = ($head + ' | ' + ($tails -join ' ~ ')) `
            -replace '[\r\n]+', '~' -replace '\s+', ' '
        # Keep the head (step + error) AND the log tail: keeping
        # only the last 3500 chars deleted the failure itself.
        if ($flat.Length -gt 3500) {
            $flat = $flat.Substring(0, 1400) + ' ... ' +
                $flat.Substring($flat.Length - 2000)
        }
        # Workflow-command escaping: % first, then CR/LF (already
        # flattened above).
        $flat = $flat -replace '%', '%25'
        Write-Host "::error::Windows runtime verification failed: $flat"
    } catch {
        Write-Warning "Could not emit failure annotation: $_"
    }
    throw
} finally {
    if ($script:AppProcess -and -not $script:AppProcess.HasExited) {
        Stop-Process -Id $script:AppProcess.Id -Force -ErrorAction SilentlyContinue
    }
    # Runner hygiene after a failure (incl. orphan-timeout, where
    # the shell is already gone): never leave backend processes
    # behind. The failure itself was already thrown above; this
    # cleanup cannot mask it.
    try {
        $leftover = @(Get-BackendProcesses)
        if ($leftover) {
            Write-Warning "Cleaning up $($leftover.Count) leftover backend process(es) after smoke"
            foreach ($proc in $leftover) {
                Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
            }
            Wait-Until -TimeoutSeconds 60 -Description 'backend cleanup after smoke' -Condition {
                return (-not (Get-BackendProcesses))
            } | Out-Null
        }
    } catch {
        Write-Warning $_
    }
    if ($script:OtherNameProcess -and -not $script:OtherNameProcess.HasExited) {
        Stop-Process -Id $script:OtherNameProcess.Id -Force -ErrorAction SilentlyContinue
    }
    Copy-Diagnostics
}
