; Melyron NSIS installer hooks (bundle.windows.nsis.installerHooks).
;
; Fail-closed contract (Batch 04): no install, upgrade or uninstall
; path may report success while the app is left in a broken state.
; The Tauri template's own Delete/RMDir/File steps ignore individual
; failures, so these hooks are the gates around them:
;
;   PREINSTALL   1. installer-guard.ps1 "precheck": refuse a
;                   downgrade over a newer install before anything
;                   is closed or touched (an older backend must
;                   never open a newer version's database; the
;                   backend refuses that too, this stops it before
;                   files are replaced).
;                2. CheckIfAppIsRunning (full path): the template
;                   macro prompts the user to close the shell and
;                   aborts if they refuse. Killing the backend
;                   first while the shell is up would let the
;                   shell restart it mid-install.
;                3. installer-guard.ps1 "preinstall": stop only
;                   backend processes whose executable is inside
;                   THIS install dir (plus their descendants) --
;                   never by image name, so another install, user
;                   or dev build is untouched -- verify they
;                   actually exited (bounded poll), then prove no
;                   payload file is locked. Any failure aborts
;                   before a single file is deleted.
;                4. Wipe the old PyInstaller _internal tree (stale
;                   modules must not mix with the new sidecar),
;                   aborting if removal fails or files remain.
;   POSTINSTALL  Verify the payload and the registered version are
;                really in place; abort with an error otherwise.
;   PREUNINSTALL Close prompt, then the same path-scoped stop +
;                lock proof before the template deletes files.
;   POSTUNINSTALL Verify the payload is really gone; if locked
;                files survived, report failure instead of success.
;                State the data policy: user data in the local
;                app-data dir is kept unless the user explicitly
;                checked the template's delete-app-data box.
;
; The guard script is embedded in the installer/uninstaller and
; extracted to $PLUGINSDIR only; it is never installed. Its exit
; code becomes the installer error level on abort.

; Captured at include time: inside a macro, ${__FILEDIR__} would
; resolve to the generated installer script's directory instead of
; this file's directory, and the guard script lives beside hooks.nsh.
!define MELYRON_HOOKS_DIR "${__FILEDIR__}"

!macro MelyronGuard labelPrefix mode
  DetailPrint "Checking Melyron setup safety (${mode})..."
  InitPluginsDir
  File "/oname=$PLUGINSDIR\melyron-installer-guard.ps1" "${MELYRON_HOOKS_DIR}\installer-guard.ps1"
  ; Prefer 64-bit PowerShell via Sysnative (this installer process
  ; is 32-bit, so $SYSDIR would resolve to SysWOW64).
  StrCpy $R8 "$SYSDIR\WindowsPowerShell\v1.0\powershell.exe"
  IfFileExists "$WINDIR\Sysnative\WindowsPowerShell\v1.0\powershell.exe" 0 ${labelPrefix}_guard_ps_ready
    StrCpy $R8 "$WINDIR\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
  ${labelPrefix}_guard_ps_ready:
  nsExec::ExecToLog '"$R8" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\melyron-installer-guard.ps1" -Mode ${mode} -InstallDir "$INSTDIR" -ProductName "${PRODUCTNAME}" -InstallerVersion "${VERSION}"'
  Pop $0
  StrCmp $0 "error" ${labelPrefix}_guard_failed
  StrCmp $0 "timeout" ${labelPrefix}_guard_failed
  IntCmp $0 0 ${labelPrefix}_guard_ok ${labelPrefix}_guard_failed ${labelPrefix}_guard_failed
  ${labelPrefix}_guard_failed:
    DetailPrint "Melyron setup safety check (${mode}) failed with code $0. Nothing was changed."
    MessageBox MB_ICONSTOP|MB_OK "Melyron setup cannot continue safely (check '${mode}' failed, code $0).$\r$\n$\r$\nSee the setup log above for the exact reason, fix it, and run setup again. Nothing was changed."
    ; nsExec failure strings are not numeric error levels.
    StrCmp $0 "error" 0 +2
      StrCpy $0 1
    StrCmp $0 "timeout" 0 +2
      StrCpy $0 1
    SetErrorLevel $0
    Abort
  ${labelPrefix}_guard_ok:
!macroend

; WebView2 runtime presence (Batch 08). The bundle uses Tauri's
; downloadBootstrapper: small installer, runtime fetched at install
; time. That means an offline first install on a machine without
; WebView2 cannot produce a working app -- the user must hear that
; from the installer, not discover a silent crash at first launch.
; Presence is the EdgeUpdate client registration (per-machine under
; WOW6432Node for this 32-bit installer, or per-user). $R9 = "1"
; when present. Offline/fixed-runtime bundling (+127-180 MB) stays
; a product decision, not a silent mode switch (see
; docs/desktop-architecture.md section 7).
!macro MelyronWebView2Present labelPrefix
  StrCpy $R9 ""
  ReadRegStr $R9 HKLM "SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" "pv"
  StrCmp $R9 "" 0 ${labelPrefix}_webview2_done
  ReadRegStr $R9 HKLM "SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" "pv"
  StrCmp $R9 "" 0 ${labelPrefix}_webview2_done
  ReadRegStr $R9 HKCU "SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" "pv"
  ${labelPrefix}_webview2_done:
  ; EdgeUpdate registers pv=0.0.0.0 for a client that is not
  ; actually installed; that is absence, not a version.
  StrCmp $R9 "0.0.0.0" 0 ${labelPrefix}_webview2_present
    StrCpy $R9 ""
  ${labelPrefix}_webview2_present:
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro MelyronWebView2Present preinstall
  StrCmp $R9 "" 0 melyron_preinstall_webview2_ok
    DetailPrint "Microsoft Edge WebView2 Runtime not detected; setup will download it (internet connection required)."
    IfSilent melyron_preinstall_webview2_ok
    MessageBox MB_ICONINFORMATION|MB_OK "Melyron needs the Microsoft Edge WebView2 Runtime, which was not detected on this computer.$\r$\n$\r$\nSetup will download it now, so an internet connection is required. If you are offline, install the WebView2 Runtime from Microsoft first, then run setup again."
  melyron_preinstall_webview2_ok:
  !insertmacro MelyronGuard preinstall_precheck precheck
  !insertmacro CheckIfAppIsRunning "$INSTDIR\${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  !insertmacro MelyronGuard preinstall_guard preinstall
  ; Upgrade over an existing install: wipe the old PyInstaller
  ; _internal tree so stale modules from the previous version cannot
  ; mix with the new sidecar. Guarded by the uninstall.exe sentinel
  ; so a first install into a non-empty directory (or a directory
  ; the user pointed at by mistake) never deletes a foreign
  ; _internal folder. Preinstall only: uninstall removes the whole
  ; install dir through the normal path.
  IfFileExists "$INSTDIR\uninstall.exe" 0 melyron_preinstall_done
    DetailPrint "Removing previous Melyron backend files..."
    ClearErrors
    RMDir /r "$INSTDIR\_internal"
    IfErrors melyron_preinstall_rmdir_failed
    IfFileExists "$INSTDIR\_internal\*.*" melyron_preinstall_rmdir_failed melyron_preinstall_done
    melyron_preinstall_rmdir_failed:
      DetailPrint "Could not fully remove the previous Melyron backend files."
      MessageBox MB_ICONSTOP|MB_OK "Melyron setup could not fully remove the previous version's files from $INSTDIR\_internal.$\r$\n$\r$\nClose Melyron and any program using those files, then run setup again. The previous install may be incomplete until setup succeeds."
      SetErrorLevel 1
      Abort
  melyron_preinstall_done:
!macroend

!macro NSIS_HOOK_POSTINSTALL
  ; The template ignores individual file-copy failures; prove the
  ; payload and the registered version before reporting success.
  IfFileExists "$INSTDIR\${MAINBINARYNAME}.exe" 0 melyron_postinstall_failed
  IfFileExists "$INSTDIR\melyron-backend.exe" 0 melyron_postinstall_failed
  IfFileExists "$INSTDIR\_internal\*.*" 0 melyron_postinstall_failed
  IfFileExists "$INSTDIR\uninstall.exe" 0 melyron_postinstall_failed
  ReadRegStr $0 SHCTX "${UNINSTKEY}" "DisplayVersion"
  StrCmp $0 "${VERSION}" melyron_postinstall_ok melyron_postinstall_failed
  melyron_postinstall_failed:
    DetailPrint "Melyron installation is incomplete (payload or version registration missing)."
    MessageBox MB_ICONSTOP|MB_OK "Melyron installation did not complete correctly: part of the program is missing from $INSTDIR.$\r$\n$\r$\nClose Melyron, then run setup again. Your data was not touched."
    SetErrorLevel 1
    Abort
  melyron_postinstall_ok:
  ; If the bootstrapper could not fetch WebView2 (offline, blocked
  ; download), the payload is installed but the app cannot open a
  ; window. Say exactly that instead of reporting plain success;
  ; re-running setup online (or installing the runtime) fixes it
  ; without touching user data.
  !insertmacro MelyronWebView2Present postinstall
  StrCmp $R9 "" 0 melyron_postinstall_webview2_ok
    DetailPrint "WARNING: Microsoft Edge WebView2 Runtime is still not detected; Melyron cannot start until it is installed."
    IfSilent melyron_postinstall_webview2_ok
    MessageBox MB_ICONEXCLAMATION|MB_OK "Melyron was installed, but the Microsoft Edge WebView2 Runtime could not be downloaded, so Melyron cannot start yet.$\r$\n$\r$\nConnect to the internet and run this setup again, or install the WebView2 Runtime from Microsoft, then start Melyron. Your data was not touched."
  melyron_postinstall_webview2_ok:
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro CheckIfAppIsRunning "$INSTDIR\${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  !insertmacro MelyronGuard preuninstall_guard preuninstall
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; The template deletes payload files one by one and ignores
  ; failures, then removes shortcuts and registry entries anyway.
  ; If payload survived (locked file, access denied), say so with
  ; a failure exit instead of pretending the uninstall succeeded.
  ; Foreign files the user placed in $INSTDIR are not payload and
  ; do not fail the uninstall.
  IfFileExists "$INSTDIR\${MAINBINARYNAME}.exe" melyron_postuninstall_failed 0
  IfFileExists "$INSTDIR\melyron-backend.exe" melyron_postuninstall_failed 0
  IfFileExists "$INSTDIR\_internal\*.*" melyron_postuninstall_failed 0
  Goto melyron_postuninstall_ok
  melyron_postuninstall_failed:
    DetailPrint "Some Melyron program files could not be removed from $INSTDIR."
    MessageBox MB_ICONSTOP|MB_OK "Melyron could not be fully removed: some program files are still in $INSTDIR (they may be locked or not accessible).$\r$\n$\r$\nClose Melyron and any program using those files, then either run the uninstaller again or delete that folder manually. Your data was not touched by this failure."
    SetErrorLevel 1
    Abort
  melyron_postuninstall_ok:
  ; Explicit data policy. Silent uninstalls keep data (the smoke
  ; asserts this); the template's delete-app-data checkbox is the
  ; only path that removes it, and only when the user checks it.
  ${IfNot} ${Silent}
  ${AndIf} $UpdateMode <> 1
    ${If} $DeleteAppDataCheckboxState = 1
      MessageBox MB_ICONINFORMATION|MB_OK "Melyron was removed, and its data folder was deleted as you requested."
    ${Else}
      MessageBox MB_ICONINFORMATION|MB_OK "Melyron was removed. Your data (database, models, reports and settings) was kept in %LOCALAPPDATA%\com.melyron.desktop so reinstalling restores your workspace. Delete that folder manually if you want it gone."
    ${EndIf}
  ${EndIf}
!macroend
