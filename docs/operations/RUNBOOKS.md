# Operations runbooks

## Backup and restore (disposable verification required)
1. Stop writers or use PostgreSQL online backup (`pg_dump --format=custom`) with migration credentials.
2. Snapshot artifact storage including `.sig.json` sidecars; record checksums.
3. Restore into an isolated database/storage directory, never over production.
4. Run `alembic upgrade head`, start backend/worker against restored copies, verify `/ready`, login, dataset list, model registry, and one signed artifact prediction.
5. Record restore duration and integrity results. Retention and off-site copies are operator policy.

Disposable drill (SQLite + storage tree, checksums + row counts, refuses to
overwrite a target): `python backend/scripts/backup_restore_drill.py drill`.
The same script's `backup`/`restore`/`verify` subcommands operate only on
explicit disposable paths; they are a verification tool, not a replacement
for scheduled PostgreSQL `pg_dump` + off-site storage backups.

## Fernet rotation
Set new `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`; put the old key in comma-separated `PROVIDER_CREDENTIAL_PREVIOUS_KEYS`. New credentials encrypt with the new key, old decrypt via MultiFernet. Re-save/re-encrypt credentials, verify provider tests, then remove previous keys. Partial failure: keep previous keys until every credential decrypts.

## Incidents
- DB outage: `/ready` fails, `/health` stays live; stop accepting runs, restore DB, check migrations.
- Redis outage: leases/rate limits degraded; auth rate limiting fails closed remotely; restore Redis before resuming workers.
- Stuck worker: check lease heartbeat and Celery soft/hard limits; do not mark active leased runs failed manually.
- Full disk: stop uploads/training, expand volume, clean only confirmed temporary files.
- Provider outage: disable assignment/test, surface provider error, do not retry credentials blindly.
- Artifact verification failure: quarantine artifact+sidecar, do not deserialize or bulk re-sign unknown files; retrain/re-export.
- Secret compromise: rotate JWT, artifact signing, Fernet (above), provider credentials; revoke refresh sessions.
- Failed deployment: roll back image/config, keep DB migrations additive; restore backup only into isolated target first.
