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

## Scheduled encrypted backup (H-05)
In docker compose `BACKUP_DIR` is pinned to `/backups` (the `backups`
volume mounted on the worker/beat services) by
`docker/docker-compose.yml`, overriding any empty value in `.env`;
outside compose, set `BACKUP_DIR` explicitly (empty disables). Set a
strong `BACKUP_PASSPHRASE` either way, and optionally
`BACKUP_OFFSITE_DIR` (mounted object storage / synced directory).

Volume ownership (INF-4): the backend image creates `/backups` owned
by uid 10001 (`melyron`), so a fresh `backups` volume inherits that
ownership. A volume created by an older image is root-owned and the
read-only, non-root workers cannot write to it; fix it once with:

```bash
# --cap-add CHOWN: the service drops ALL capabilities by default.
docker compose -f docker/docker-compose.yml run --rm --user root \
  --cap-add CHOWN --entrypoint chown \
  autodata-worker-light -R melyron:melyron /backups
```

The `../backend/storage` bind mount has the same requirement on
Linux hosts: the directory must be writable by uid 10001 before
`docker compose --env-file .env -f docker/docker-compose.yml up`, e.g. `sudo chown -R 10001:10001 backend/storage`
from the repository root. Without it the API/workers start but
uploads, reports, and model writes fail with permission errors.

Celery beat runs `maintenance.backup` every `BACKUP_INTERVAL_HOURS` (default 24h =
RPO). Each archive is `pg_dump` custom format (or the SQLite file)
+ storage tar with a SHA-256 manifest, Fernet-encrypted with a
PBKDF2-derived key; retention is `BACKUP_RETENTION_DAYS` (newest
archive always kept). Backups refuse to run unencrypted.
Consistency (INF-H3): storage is inventoried before the DB dump and
staging verifies the tree unchanged across the whole
inventory->dump->staging window; any file added, deleted, or
modified in that window aborts the backup loudly (no archive is
written) rather than pairing the DB snapshot with a storage tree
that never coexisted with it. There is no writer quiesce, so under
active writes a scheduled backup may abort — check the maintenance
log and let the next run retry, or run it in a quiet window.

Keys are NOT in the archive: vault `SECRET_KEY`, the JWT_* keys,
`ARTIFACT_SIGNING_KEY`, `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`,
`NOTEBOOK_HANDOFF_ENCRYPTION_KEY` (+ previous keys) and
`BACKUP_PASSPHRASE` separately. A restore without them cannot
decrypt credentials or verify artifacts.

Restore drill (measure RTO, record it) — official path (INF-H1):
`verify_backup` only decrypts and hash-checks; it writes nothing.
Use the restore CLI, passphrase via environment only:

```bash
BACKUP_PASSPHRASE=... python backend/scripts/backup_restore.py verify /backups/melyron-backup-<stamp>.tar.enc
BACKUP_PASSPHRASE=... python backend/scripts/backup_restore.py restore /backups/melyron-backup-<stamp>.tar.enc /isolated/restore-dir
```

The target must be an empty isolated directory; extraction verifies
every manifest hash before anything is moved into place, and the
manifest records the Alembic head at backup time. Then: for
PostgreSQL archives load `/isolated/restore-dir/database.dump` with
`pg_restore` into an isolated database (for SQLite it is the
database file), point storage at `/isolated/restore-dir/storage`,
run migrations, verify `/ready`, login and one signed-artifact
prediction. Never restore over production paths.

## Deploy / migration gate (M-11)
1. Confirm the latest scheduled backup succeeded (or run one).
2. `docker compose --env-file .env -f docker/docker-compose.yml --profile migrate run --rm autodata-migrate`
   (explicit step; compose no longer migrates on every `up`).
3. `docker compose --env-file .env -f docker/docker-compose.yml up -d` and check `/ready`.
Migrations must stay additive/expand-contract so the previous
image can run against the new schema during rollback. Create
indexes on large tables with `CREATE INDEX CONCURRENTLY` in a
dedicated migration (autocommit block), never inside a data
migration.

## Redis (H-07)
In-stack Redis requires `REDIS_PASSWORD`, persists with AOF, and
uses separate DBs (0 broker, 1 results, 2 leases/rate-limit).
Production: remove the published port entirely; an external Redis
must be `rediss://` with a password — startup validation enforces
both remotely. Rate limiting fails closed remotely when Redis is
down (auth and expensive paths), so a Redis outage pauses
expensive work instead of opening it.

## Key rotation
- Provider credentials: see Fernet rotation above.
- Notebook handoff: set the new `NOTEBOOK_HANDOFF_ENCRYPTION_KEY`,
  put the old key in `NOTEBOOK_HANDOFF_PREVIOUS_KEYS`; stored
  tokens re-encrypt on next write. The handoff key must differ
  from the provider key (startup-enforced remotely).
- JWT: `JWT_ACCESS_KEY` / `JWT_REFRESH_KEY` / `JWT_EMAIL_KEY` are
  per-purpose and must all differ remotely. Rotating one
  invalidates only that token type (users re-login / re-request
  email links).

## Account deletion & export (M-09)
`POST /api/auth/account/delete` (confirmation `DELETE`) deactivates
immediately and hard-deletes rows+files after
`ACCOUNT_DELETION_RETENTION_DAYS` via maintenance.
`GET /api/auth/account/export/archive` returns metadata + the
user's dataset/artifact files (credentials excluded).

## Migration recovery: concurrent indexes (BE-43/BE-42)
`CREATE INDEX CONCURRENTLY` can fail or be interrupted, leaving an
**invalid** index behind; a plain rerun with `IF NOT EXISTS` would
skip it and the table would silently lack the index. The concurrent
index migrations (`f9a2c7d41b03`, `b7e1c9a04d52`) now detect invalid
indexes (`pg_index.indisvalid = false`), drop them concurrently, and
rebuild — so the recovery procedure is simply: fix the cause (disk,
lock timeout, duplicate data for the unique email index), then rerun
the migrate step. To inspect manually:
`SELECT indexrelid::regclass, indisvalid FROM pg_index WHERE NOT indisvalid;`
Never drop a *valid* index by hand to "retry" a migration; downgrade
instead. The `ux_users_email_lower` upgrade refuses to run while
case-insensitive duplicate emails exist and reports only the number
of duplicate groups — resolve those accounts first, then rerun.
