; Melyron NSIS installer hooks (bundle.windows.nsis.installerHooks).
;
; Order matters in both hooks:
;   1. CheckIfAppIsRunning first -- the Tauri template macro prompts
;      the user to close the running shell (Melyron.exe) and aborts
;      if they refuse, instead of the installer fighting a live app
;      for locked files. Killing the backend first while the shell
;      is still up would just let the shell restart it mid-install.
;   2. taskkill the backend tree -- the sidecar (serve + Celery
;      worker/beat children, all the same melyron-backend.exe image)
;      can outlive the shell if the shell was killed, and a running
;      backend locks the installed _internal files. /IM matches by
;      image name: melyron-backend.exe is our sidecar (single-instance
;      shell, per-user install), not a shared binary. taskkill exits
;      non-zero when nothing matches; that is fine and ignored.
;   3. Poll (bounded, ~10s) until no melyron-backend.exe remains:
;      taskkill /F is asynchronous enough that file copying/removal
;      can still race a dying process holding _internal open.
; User data in the local app-data dir is deliberately left untouched.

!macro MelyronStopBackend labelPrefix
  DetailPrint "Stopping Melyron backend..."
  nsExec::ExecToLog 'taskkill /F /T /IM melyron-backend.exe'
  Pop $0
  StrCpy $1 0
  ${labelPrefix}_poll:
    ; find exits 0 only while a backend process still exists.
    nsExec::ExecToLog 'cmd /C tasklist /FI "IMAGENAME eq melyron-backend.exe" /NH | find /I "melyron-backend.exe" >NUL'
    Pop $0
    IntCmp $0 0 ${labelPrefix}_still_running ${labelPrefix}_gone ${labelPrefix}_gone
    ${labelPrefix}_still_running:
    IntOp $1 $1 + 1
    ; Bounded: give up after 20 x 500ms rather than hang the
    ; installer forever on a process that will not die.
    IntCmp $1 20 ${labelPrefix}_gone ${labelPrefix}_wait ${labelPrefix}_gone
    ${labelPrefix}_wait:
    Sleep 500
    Goto ${labelPrefix}_poll
  ${labelPrefix}_gone:
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  !insertmacro MelyronStopBackend preinstall
  ; Upgrade over an existing install: wipe the old PyInstaller
  ; _internal tree so stale modules from the previous version cannot
  ; mix with the new sidecar. Guarded by the uninstall.exe sentinel
  ; so a first install into a non-empty directory (or a directory
  ; the user pointed at by mistake) never deletes a foreign
  ; _internal folder. Preinstall only: uninstall removes the whole
  ; install dir through the normal path.
  IfFileExists "$INSTDIR\uninstall.exe" 0 melyron_preinstall_done
    DetailPrint "Removing previous Melyron backend files..."
    RMDir /r "$INSTDIR\_internal"
  melyron_preinstall_done:
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  !insertmacro MelyronStopBackend preuninstall
!macroend
