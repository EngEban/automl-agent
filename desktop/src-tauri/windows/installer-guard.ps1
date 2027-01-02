<#
.SYNOPSIS
  Fail-closed guard for the Melyron NSIS installer/uninstaller hooks.

.DESCRIPTION
  Embedded into the installer by hooks.nsh (extracted to $PLUGINSDIR,
  never installed) and run with Windows PowerShell 5.1 in three modes:

    precheck     Downgrade guard only. Runs before the shell is asked
                 to close, so a refused downgrade never kills a
                 running app. Aborts when the installed version is
                 newer than this installer: an older backend must
                 never start against a database schema written by a
                 newer version (the backend also refuses that at
                 startup; this stops it before files are replaced).
    preinstall   Stop this install's backend tree, then prove no
                 payload file is locked, before the hook deletes the
                 old _internal tree and the template copies files.
    preuninstall Same stop + lock proof before the template deletes
                 payload files one by one (its Delete/RMDir calls
                 ignore failures, so this is the gate that keeps a
                 locked uninstall from pretending success).

  Process targeting is by exact install directory, never by image
  name: only melyron-backend.exe processes whose executable path is
  under -InstallDir are roots, and only their descendants (worker /
  beat / renderer children) are stopped with them. A same-named
  process from another install, another user, or a dev build is
  never touched. A shell (Melyron.exe) from this install still
  running at guard time is a blocker, not a kill target: the
  template macro already asked the user to close it, and killing it
  here would bypass that choice (and the app's shutdown warning).

  Every failure exits non-zero and the hook aborts the install /
  uninstall with the code in the message. Nothing here deletes
  files, touches user data, or prints secrets (paths, pids, version
  strings and counts only).

  Exit codes: 0 ok, 10 downgrade refused, 11 process still running,
  12 payload files locked, 13 guard could not verify (fail closed),
  14 installed version unreadable (fail closed).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('precheck', 'preinstall', 'preuninstall')]
    [string]$Mode,
    [Parameter(Mandatory = $true)]
    [string]$InstallDir,
    [Parameter(Mandatory = $true)]
    [string]$ProductName,
    [Parameter(Mandatory = $true)]
    [string]$InstallerVersion
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-Guard([string]$Message) {
    Write-Host "MELYRON-GUARD [$Mode] $Message"
}

function Exit-Guard([int]$Code, [string]$Message) {
    Write-Guard $Message
    exit $Code
}

function ConvertTo-NormalizedDir([string]$Path) {
    $full = [System.IO.Path]::GetFullPath($Path)
    $root = [System.IO.Path]::GetPathRoot($full)
    if ($full.Length -gt $root.Length) {
        $full = $full.TrimEnd('\')
    }
    return $full
}

function Test-UnderDir([string]$Path, [string]$Dir) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    $prefix = $Dir.TrimEnd('\') + '\'
    return $Path.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
}

function ConvertTo-VersionParts([string]$Text) {
    # Returns @{ Core = [version]; Pre = <prerelease or ''> } or $null
    # when unparseable. Build metadata (+...) does not affect order.
    if ([string]::IsNullOrWhiteSpace($Text)) { return $null }
    $value = $Text.Trim()
    $plus = $value.IndexOf('+')
    if ($plus -ge 0) { $value = $value.Substring(0, $plus) }
    $pre = ''
    $dash = $value.IndexOf('-')
    if ($dash -ge 0) {
        $pre = $value.Substring($dash + 1)
        $value = $value.Substring(0, $dash)
    }
    $core = $null
    if (-not [version]::TryParse($value, [ref]$core)) { return $null }
    # [version] leaves missing components at -1, which compares below
    # an explicit 0; normalize "1.0" and "1.0.0" to the same value.
    $build = [Math]::Max($core.Build, 0)
    $revision = [Math]::Max($core.Revision, 0)
    $core = [version]::new($core.Major, $core.Minor, $build, $revision)
    return @{ Core = $core; Pre = $pre }
}

function Compare-VersionParts($Left, $Right) {
    # -1 / 0 / 1 as Left is older than / equal to / newer than Right.
    $coreCompare = $Left.Core.CompareTo($Right.Core)
    if ($coreCompare -ne 0) { return [Math]::Sign($coreCompare) }
    if ($Left.Pre -eq $Right.Pre) { return 0 }
    # A release is newer than any prerelease of the same core.
    if ($Left.Pre -eq '') { return 1 }
    if ($Right.Pre -eq '') { return -1 }
    return [Math]::Sign([string]::Compare($Left.Pre, $Right.Pre, $true))
}

function Get-InstalledVersion {
    # Registry first (what the template writes on every install),
    # then the installed shell's file version for installs whose
    # registry entry was removed by hand. $null = nothing installed
    # that this guard can see.
    $uninstallKeys = @(
        "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$ProductName",
        "HKCU:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\$ProductName"
    )
    foreach ($key in $uninstallKeys) {
        try {
            $displayVersion = (Get-ItemProperty -Path $key -ErrorAction Stop).DisplayVersion
        } catch {
            continue
        }
        if (-not [string]::IsNullOrWhiteSpace([string]$displayVersion)) {
            return [string]$displayVersion
        }
    }
    $shellPath = Join-Path $script:InstallDirFull 'Melyron.exe'
    if (Test-Path $shellPath) {
        $info = (Get-Item $shellPath).VersionInfo
        foreach ($candidate in @($info.ProductVersion, $info.FileVersion)) {
            if (-not [string]::IsNullOrWhiteSpace([string]$candidate)) {
                return [string]$candidate
            }
        }
        # Payload exists but carries no version: fail closed rather
        # than guess that replacing it is safe.
        Exit-Guard 14 "Installed Melyron.exe has no readable version; uninstall it first, then run this installer."
    }
    return $null
}

function Assert-NotDowngrade {
    $installer = ConvertTo-VersionParts $InstallerVersion
    if ($null -eq $installer) {
        Exit-Guard 13 "Installer version '$InstallerVersion' is unreadable; refusing to continue."
    }
    $installedText = Get-InstalledVersion
    if ($null -eq $installedText) {
        Write-Guard "No existing $ProductName install detected; version $InstallerVersion may proceed."
        return
    }
    $installed = ConvertTo-VersionParts $installedText
    if ($null -eq $installed) {
        Exit-Guard 14 "Installed $ProductName version '$installedText' is unreadable; uninstall it first, then run this installer."
    }
    if ((Compare-VersionParts $installer $installed) -lt 0) {
        Exit-Guard 10 ("Refusing to downgrade $ProductName from $installedText to " +
            "$InstallerVersion. The newer version may have upgraded your data, " +
            "and this older version cannot safely open it. Install version " +
            "$installedText or newer, or uninstall $ProductName first " +
            "(your data is kept) and then run this installer.")
    }
    Write-Guard "Version check ok: installed $installedText, installer $InstallerVersion."
}

function Get-AllProcesses {
    try {
        return @(Get-CimInstance Win32_Process -ErrorAction Stop)
    } catch {
        # Without a process list nothing can be proven stopped;
        # continuing could delete files under a live backend.
        Exit-Guard 13 "Could not list running processes ($($_.Exception.Message)); refusing to continue."
    }
}

function Get-InstallProcessSets($Processes) {
    $backendRoots = @()
    $shellBlockers = @()
    $unknownPathBackends = 0
    foreach ($process in $Processes) {
        $name = [string]$process.Name
        if ($name -ne 'melyron-backend.exe' -and $name -ne 'Melyron.exe') {
            continue
        }
        $path = [string]$process.ExecutablePath
        if ([string]::IsNullOrWhiteSpace($path)) {
            # Path unreadable means another user's process (a
            # same-user process always exposes its path). It cannot
            # belong to this per-user install or lock its files.
            if ($name -eq 'melyron-backend.exe') { $unknownPathBackends++ }
            continue
        }
        if (-not (Test-UnderDir $path $script:InstallDirFull)) { continue }
        if ($name -eq 'Melyron.exe') {
            $shellBlockers += $process
        } else {
            $backendRoots += $process
        }
    }
    # Descendants of backend roots (Celery worker/beat re-execute the
    # same image; PDF rendering may spawn a browser). Only processes
    # provably parented to a path-verified root are included.
    $byParent = @{}
    foreach ($process in $Processes) {
        $parentId = [int]$process.ParentProcessId
        if (-not $byParent.ContainsKey($parentId)) {
            $byParent[$parentId] = @()
        }
        $byParent[$parentId] += $process
    }
    $tree = @{}
    $queue = [System.Collections.Queue]::new()
    foreach ($root in $backendRoots) { $queue.Enqueue($root) }
    while ($queue.Count -gt 0) {
        $current = $queue.Dequeue()
        $pidKey = [int]$current.ProcessId
        if ($tree.ContainsKey($pidKey)) { continue }
        $tree[$pidKey] = $current
        if ($byParent.ContainsKey($pidKey)) {
            foreach ($child in $byParent[$pidKey]) {
                # Never stop the shell from here, even if some
                # future layout parents it under the backend.
                if ([string]$child.Name -eq 'Melyron.exe' -and
                    (Test-UnderDir ([string]$child.ExecutablePath) $script:InstallDirFull)) {
                    continue
                }
                $queue.Enqueue($child)
            }
        }
    }
    return @{
        Roots = $backendRoots
        Tree = @($tree.Values)
        ShellBlockers = $shellBlockers
        UnknownPathBackends = $unknownPathBackends
    }
}

function Stop-InstallBackend {
    $sets = Get-InstallProcessSets (Get-AllProcesses)
    if ($sets.UnknownPathBackends -gt 0) {
        Write-Guard "Ignoring $($sets.UnknownPathBackends) backend process(es) with unreadable paths (another user's install)."
    }
    if ($sets.ShellBlockers.Count -gt 0) {
        $pids = ($sets.ShellBlockers | ForEach-Object { $_.ProcessId }) -join ', '
        Exit-Guard 11 ("Melyron is still running from this install (pid $pids). " +
            "Close Melyron completely, then run this again. Nothing was changed.")
    }
    if ($sets.Tree.Count -eq 0) {
        Write-Guard 'No backend process from this install is running.'
        return
    }
    $pids = ($sets.Tree | ForEach-Object { $_.ProcessId }) -join ', '
    Write-Guard "Stopping $($sets.Tree.Count) backend process(es) from this install (pid $pids)..."
    # Deepest first is not required with -Force, but stopping
    # children before roots keeps a supervisor from respawning a
    # child between the kill and the exit proof below. The shell
    # (the only respawner of roots) is already proven closed.
    $ordered = @($sets.Tree | Sort-Object { [int]$_.ParentProcessId } -Descending)
    $killErrors = @()
    foreach ($process in $ordered) {
        try {
            Stop-Process -Id ([int]$process.ProcessId) -Force -ErrorAction Stop
        } catch {
            # Already exited between listing and stopping is fine;
            # access denied is not. The poll below is the proof
            # either way, so record and let it decide.
            $killErrors += "pid $($process.ProcessId): $($_.Exception.Message)"
        }
    }
    if ($killErrors.Count -gt 0) {
        Write-Guard "Stop requests reported: $($killErrors -join '; ')"
    }
    # Bounded poll for actual exit, re-scanning by install path so a
    # respawned backend is caught too. Never proceed on a timeout.
    $deadline = (Get-Date).AddSeconds(30)
    while ($true) {
        $sets = Get-InstallProcessSets (Get-AllProcesses)
        if ($sets.ShellBlockers.Count -gt 0) {
            Exit-Guard 11 'Melyron reopened during setup. Close it completely, then run this again. Nothing was changed.'
        }
        if ($sets.Tree.Count -eq 0) {
            Write-Guard 'Backend processes from this install have exited.'
            return
        }
        if ((Get-Date) -ge $deadline) {
            $pids = ($sets.Tree | ForEach-Object { $_.ProcessId }) -join ', '
            Exit-Guard 11 ("Backend process(es) from this install are still running " +
                "after 30 seconds (pid $pids). Close Melyron, check Task Manager " +
                "for melyron-backend.exe from $script:InstallDirFull, then run " +
                "this again. Nothing was changed.")
        }
        Start-Sleep -Milliseconds 500
    }
}

function Assert-PayloadUnlocked {
    if (-not (Test-Path $script:InstallDirFull)) {
        Write-Guard 'Install directory does not exist yet; no payload to check.'
        return
    }
    $candidates = @()
    foreach ($name in @('Melyron.exe', 'melyron-backend.exe')) {
        $path = Join-Path $script:InstallDirFull $name
        if (Test-Path $path) { $candidates += $path }
    }
    if ($Mode -eq 'preinstall') {
        # The template overwrites uninstall.exe; in preuninstall it
        # is the running uninstaller and legitimately locked.
        $uninstaller = Join-Path $script:InstallDirFull 'uninstall.exe'
        if (Test-Path $uninstaller) { $candidates += $uninstaller }
    }
    $internal = Join-Path $script:InstallDirFull '_internal'
    if (Test-Path $internal) {
        # Every payload file, not only binaries: the template
        # deletes resources one by one and ignores failures, so any
        # locked file would leave a half-removed install behind a
        # success exit code. Reparse points are skipped: deleting a
        # link itself cannot be blocked by its target's locks.
        try {
            $candidates += @(Get-ChildItem $internal -Recurse -File -Force -ErrorAction Stop |
                Where-Object { -not ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) } |
                ForEach-Object { $_.FullName })
        } catch {
            Exit-Guard 13 "Could not list payload files under $internal ($($_.Exception.Message)); refusing to continue."
        }
    }
    if ($candidates.Count -eq 0) {
        Write-Guard 'No existing payload files to check for locks.'
        return
    }
    Write-Guard "Checking $($candidates.Count) payload file(s) for locks..."
    $locked = $candidates
    # A transient antivirus/indexer hold must not fail setup, but a
    # real holder must. Retry only the still-locked subset.
    foreach ($attempt in 1..4) {
        $stillLocked = @()
        foreach ($path in $locked) {
            $stream = $null
            try {
                $stream = [System.IO.File]::Open(
                    $path,
                    [System.IO.FileMode]::Open,
                    [System.IO.FileAccess]::Read,
                    [System.IO.FileShare]::None
                )
            } catch [System.IO.IOException] {
                $stillLocked += $path
            } catch [System.UnauthorizedAccessException] {
                $stillLocked += $path
            } catch {
                $stillLocked += $path
            } finally {
                if ($null -ne $stream) { $stream.Dispose() }
            }
        }
        $locked = $stillLocked
        if ($locked.Count -eq 0) { break }
        if ($attempt -lt 4) { Start-Sleep -Seconds 3 }
    }
    if ($locked.Count -gt 0) {
        $shown = ($locked | Select-Object -First 5) -join '; '
        Exit-Guard 12 ("$($locked.Count) Melyron file(s) are locked or not " +
            "accessible, so setup cannot safely replace/remove them: $shown. " +
            "Close Melyron and any program using these files, then run this " +
            "again. Nothing was changed.")
    }
    Write-Guard 'No payload files are locked.'
}

$script:InstallDirFull = ConvertTo-NormalizedDir $InstallDir

switch ($Mode) {
    'precheck' {
        Assert-NotDowngrade
    }
    'preinstall' {
        # Re-check here too: precheck ran before the close prompt,
        # and the registry could have changed in between.
        Assert-NotDowngrade
        Stop-InstallBackend
        Assert-PayloadUnlocked
    }
    'preuninstall' {
        Stop-InstallBackend
        Assert-PayloadUnlocked
    }
}
Write-Guard 'All checks passed.'
exit 0
