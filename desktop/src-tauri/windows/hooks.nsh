; Melyron NSIS installer hooks (bundle.windows.nsis.installerHooks).
;
; The backend sidecar (serve + Celery worker/beat children, all the
; same melyron-backend.exe image) can outlive the shell if the shell
; was killed, and a running backend locks the installed _internal
; files. Kill the whole backend tree before copying/removing files
; so upgrades and uninstalls do not fail on locked files or leave an
; orphan holding the database. taskkill exits non-zero when nothing
; matches; that is fine and ignored. User data in the local app-data
; dir is deliberately left untouched.
;
; /IM matches by image name: melyron-backend.exe is our sidecar
; (single-instance shell, per-user install), not a shared binary.

!macro NSIS_HOOK_PREINSTALL
  DetailPrint "Stopping Melyron backend..."
  nsExec::ExecToLog 'taskkill /F /T /IM melyron-backend.exe'
  Pop $0
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  DetailPrint "Stopping Melyron backend..."
  nsExec::ExecToLog 'taskkill /F /T /IM melyron-backend.exe'
  Pop $0
!macroend
