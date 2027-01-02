"""
Application configuration.
Values are read from environment variables (or a .env file).
"""
from pathlib import Path
import logging
import os
import re
from urllib.parse import quote, urlsplit
from cryptography.fernet import Fernet
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Tests opt out of developer dotenv files before importing application modules.
# Normal application startup keeps the existing dotenv search order.
_ENV_FILE = (
    None
    if os.environ.get("MELYRON_TEST_CONFIG") == "1"
    else ("../.env", ".env")
)

class Settings(BaseSettings):
    # extra="ignore" is deliberate (INF-14): the shared root .env also
    # carries non-Settings keys for compose/tooling (POSTGRES_*,
    # REDIS_PASSWORD, API_WORKERS, ...), and extra="forbid" makes
    # pydantic-settings reject the whole file over those keys
    # (verified: ValidationError extra_forbidden on POSTGRES_USER).
    # Unknown-variable typos are instead caught by the documented
    # .env.example subset; revisit if Settings ever gets its own file.
    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------- Paths ----------
    BASE_DIR: Path = Path(__file__).resolve().parents[2]
    STORAGE_DIR: Path = BASE_DIR / "storage"
    UPLOAD_DIR: Path = STORAGE_DIR / "uploads"
    REPORT_DIR: Path = STORAGE_DIR / "reports"
    FIGURE_DIR: Path = STORAGE_DIR / "figures"
    MODEL_DIR: Path = STORAGE_DIR / "models"
    # Storage backend seam (P-05): only "local" exists today; any
    # other value fails loudly at first use instead of silently
    # writing to a local path an operator believed was remote.
    STORAGE_BACKEND: str = "local"

    # ---------- API ----------
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8100
    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # ---------- Celery ----------
    CELERY_BROKER_URL: str = "redis://localhost:6479/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6479/1"
    # Leases/rate-limit live on their own Redis DB so a broker flush or
    # result-backend eviction cannot erase abuse controls (H-07).
    REDIS_STATE_URL: str = "redis://localhost:6479/2"
    # Hostnames of Redis instances on a trusted internal-only network
    # (the compose `data` network: no published route, password still
    # required). Plain redis:// is accepted for these hosts in remote
    # posture; every other non-loopback host still requires TLS.
    REDIS_INTERNAL_HOSTS: str = "redis"
    # Only peers in this comma-separated CIDR/IP list may assert the
    # client IP via X-Forwarded-For (H-03). Empty = never trust it.
    TRUSTED_PROXY_IPS: str = ""
    # Number of trusted proxies that append to X-Forwarded-For (BE-8).
    # The client IP is read that many entries from the RIGHT of the
    # header, so client-supplied (spoofed) prefix entries are ignored.
    # 1 = one reverse proxy in front of the API (the usual deployment);
    # 0 = never trust the header even from a listed peer.
    TRUSTED_PROXY_HOPS: int = Field(default=1, ge=0, le=10)
    # Celery child recycling (BE-27): long-lived training children leak
    # fragmentation/native memory across jobs; recycle by task count
    # and RSS. CELERY_WORKER_PROFILE selects the queue family this
    # process serves (compose sets it per worker service); memory is
    # KiB per child (Celery's unit), sized under each service's
    # mem_limit / concurrency in docker-compose.yml.
    CELERY_WORKER_PROFILE: str = Field(
        default="light", pattern="^(training|light)$"
    )
    CELERY_TRAINING_WORKER_MAX_TASKS_PER_CHILD: int = Field(
        default=20, gt=0, le=100_000
    )
    CELERY_TRAINING_WORKER_MAX_MEMORY_PER_CHILD_KB: int = Field(
        default=1_500_000, gt=0
    )
    CELERY_LIGHT_WORKER_MAX_TASKS_PER_CHILD: int = Field(
        default=200, gt=0, le=100_000
    )
    CELERY_LIGHT_WORKER_MAX_MEMORY_PER_CHILD_KB: int = Field(
        default=750_000, gt=0
    )
    RUN_WORKER_HEARTBEAT_SECONDS: float = Field(default=10, gt=0, le=120)
    RUN_WORKER_LEASE_SECONDS: int = Field(default=45, gt=0, le=600)

    # ---------- Database ----------
    DATABASE_URL: str = (
        "postgresql+psycopg2://postgres:postgres@localhost:5433/automl"
    )

    # ---------- Agent Logic Limits ----------
    AGENT_MAX_ITERATIONS: int = Field(default=8, gt=0, le=32)
    AGENT_MAX_TOOL_CALLS: int = Field(default=12, gt=0, le=64)
    # ML-13: per-turn LLM token budget.  Usage is accounted after every
    # provider response (estimated from message size when the provider
    # reports none) and the turn stops before further LLM/tool work
    # once the budget is crossed.
    AGENT_TURN_TOKEN_BUDGET: int = Field(default=200_000, gt=0, le=2_000_000)
    
    # Timeouts (Adjusted for large datasets)
    AGENT_LLM_TIMEOUT_SECONDS: int = 300       
    AGENT_TOOL_TIMEOUT_SECONDS: int = 7200     
    REPORT_LLM_TIMEOUT_SECONDS: int = 300
    CELERY_TASK_SOFT_TIME_LIMIT_SECONDS: int = Field(default=7_210, gt=0, le=86_400)
    CELERY_TASK_TIME_LIMIT_SECONDS: int = Field(default=7_220, gt=0, le=86_400)

    # ---------- Report Agent Config ----------
    # Note: LLM providers and API keys are managed entirely via the UI and DB.
    REPORT_AGENT_ENABLED: bool = True          
    REPORT_LLM_MAX_TOKENS: int = Field(default=4096, gt=0, le=16_000)

    # ---------- User-managed AI providers ----------
    PROVIDER_CREDENTIAL_ENCRYPTION_KEY: str | None = None
    PROVIDER_CREDENTIAL_PREVIOUS_KEYS: str | None = None
    PROVIDER_TEST_TIMEOUT_SECONDS: int = Field(default=30, gt=0, le=60)

    # ---------- Registration / Beta gate (PUX-08) ----------
    # open: anyone may register. invite: a code from
    # REGISTRATION_INVITE_CODES is required. closed: no new accounts
    # (existing users, including Google-linked, still sign in).
    REGISTRATION_MODE: str = "closed"  # secure default; set open explicitly for local dev
    ALLOW_PUBLIC_REGISTRATION: bool = False  # extra opt-in required for open mode remotely
    REGISTRATION_INVITE_CODES: list[str] = []
    # BE-36: per-code use quota. Each code is one invite by default;
    # raise it only for a deliberately shared code. Uses are counted
    # from the audit log (hashed code id only, never the code itself).
    # Google sign-up cannot present an invite code, so in invite mode
    # new Google accounts stay closed (existing linked users sign in);
    # binding invites into the OAuth state is future work.
    REGISTRATION_INVITE_MAX_USES: int = Field(default=1, gt=0, le=100_000)
    # BE-37: active refresh-session ceiling per user; issuing beyond
    # it revokes the oldest sessions first.
    MAX_ACTIVE_REFRESH_SESSIONS_PER_USER: int = Field(
        default=10, gt=0, le=1_000
    )

    # ---------- Data limits ----------
    MAX_FILE_SIZE_MB: int = 200
    UPLOAD_RECONCILIATION_GRACE_SECONDS: int = Field(
        default=86_400, gt=0, le=2_592_000
    )
    MAX_ROWS_SAMPLE: int = Field(default=100_000, gt=0)
    MAX_DATASET_COLUMNS: int = Field(default=2_000, gt=0, le=20_000)
    MAX_DATASET_CELLS: int = Field(default=20_000_000, gt=0, le=200_000_000)
    RATE_LIMIT_AUTH_PER_MINUTE: int = Field(default=20, gt=0, le=10_000)
    RATE_LIMIT_EXPENSIVE_PER_MINUTE: int = Field(default=60, gt=0, le=10_000)
    # Default ceiling for every other authenticated mutation (BE-10):
    # generous, but no mutating route is unbounded.
    RATE_LIMIT_MUTATION_PER_MINUTE: int = Field(default=300, gt=0, le=100_000)
    # Per-account login failures (BE-7): keyed by email hash, so IP
    # rotation does not reset the budget. A successful login clears it.
    RATE_LIMIT_LOGIN_FAILURE_LIMIT: int = Field(default=15, gt=0, le=10_000)
    RATE_LIMIT_LOGIN_FAILURE_WINDOW_SECONDS: int = Field(
        default=900, gt=0, le=86_400
    )
    # Bound on the in-process fallback buckets when Redis is absent
    # locally (BE-28); expired buckets are pruned, oldest evicted.
    RATE_LIMIT_LOCAL_MAX_BUCKETS: int = Field(default=10_000, gt=0, le=1_000_000)
    # URL dataset download bounds (BE-12): a total monotonic deadline
    # across redirects plus a minimum average throughput after a grace
    # period, so a trickling source cannot hold a worker indefinitely
    # under the per-read timeout.
    URL_DOWNLOAD_TOTAL_TIMEOUT_SECONDS: int = Field(
        default=900, gt=0, le=86_400
    )
    URL_DOWNLOAD_MIN_THROUGHPUT_BPS: int = Field(default=32_768, ge=0)
    URL_DOWNLOAD_THROUGHPUT_GRACE_SECONDS: int = Field(
        default=30, ge=0, le=3_600
    )
    # SQLite (local/desktop) lock wait (BE-24).
    SQLITE_BUSY_TIMEOUT_MS: int = Field(default=5_000, ge=0, le=120_000)
    # Request-body ceilings enforced before multipart/JSON parsing (H-02).
    MAX_REQUEST_BODY_MB: int = Field(default=16, gt=0, le=1_024)
    MAX_UPLOAD_REQUEST_BODY_MB: int = Field(default=560, gt=0, le=4_096)
    # Global body-spool budget (BE-1): the body-limit middleware runs
    # before auth/rate-limiting, so per-request ceilings alone let many
    # concurrent unauthenticated bodies fill RAM/disk. These bound the
    # total spooled bytes and concurrent spools per API process
    # (multiply by API_WORKERS for the host-wide worst case), and cap
    # requests carrying no credentials at the small JSON ceiling even
    # on upload routes. Excess is rejected 429/413, never queued.
    MAX_BODY_SPOOL_TOTAL_MB: int = Field(default=1_120, gt=0, le=65_536)
    MAX_CONCURRENT_BODY_SPOOLS: int = Field(default=32, gt=0, le=1_024)
    MAX_UNAUTHENTICATED_BODY_MB: int = Field(default=16, gt=0, le=1_024)
    # Parse preflight caps (BE-3): Excel/JSON materialization is bounded
    # before pandas sees the payload. XLSX is a zip: entry count and
    # total uncompressed size are checked from the central directory.
    # JSON/JSONL rows are counted/capped before the full frame is built;
    # non-array JSON (column/split orientations) cannot be streamed, so
    # it gets a byte ceiling instead.
    MAX_XLSX_ZIP_ENTRIES: int = Field(default=1_000, gt=0, le=100_000)
    MAX_XLSX_UNCOMPRESSED_BYTES: int = Field(
        default=512 * 1024 * 1024, gt=0, le=16 * 1024 * 1024 * 1024
    )
    MAX_JSON_ROWS: int = Field(default=1_000_000, gt=0, le=100_000_000)
    MAX_JSON_NONARRAY_BYTES: int = Field(
        default=64 * 1024 * 1024, gt=0, le=4 * 1024 * 1024 * 1024
    )
    # Per-run artifact ceiling + post-run quota enforcement (H-04).
    MAX_RUN_ARTIFACT_BYTES: int = Field(
        default=2 * 1024 * 1024 * 1024, gt=0, le=64 * 1024 * 1024 * 1024)
    # DB pool / SSE bounds (M-05).
    DB_POOL_SIZE: int = Field(default=10, gt=0, le=200)
    DB_MAX_OVERFLOW: int = Field(default=10, ge=0, le=200)
    DB_POOL_TIMEOUT_SECONDS: int = Field(default=10, gt=0, le=300)
    DB_POOL_RECYCLE_SECONDS: int = Field(default=1800, gt=0, le=86_400)
    DB_STATEMENT_TIMEOUT_MS: int = Field(default=60_000, gt=0, le=3_600_000)
    # BE-23: a statement timeout alone does not bound lock waits or
    # idle-in-transaction sessions holding locks/snapshots open.
    DB_LOCK_TIMEOUT_MS: int = Field(default=5_000, gt=0, le=600_000)
    DB_IDLE_IN_TRANSACTION_TIMEOUT_MS: int = Field(
        default=60_000, gt=0, le=3_600_000
    )
    SSE_MAX_STREAMS_PER_USER: int = Field(default=4, gt=0, le=100)
    SSE_MAX_DURATION_SECONDS: int = Field(default=3600, gt=0, le=86_400)
    SSE_REVALIDATE_SECONDS: int = Field(default=60, gt=0, le=3600)
    # SSE idle backoff (P-08): poll starts fast after activity and
    # doubles up to the ceiling while no events arrive, so idle
    # viewers cost a fraction of the old fixed 0.75s reconcile loop.
    SSE_POLL_INITIAL_SECONDS: float = Field(default=0.75, gt=0, le=30)
    SSE_POLL_MAX_SECONDS: float = Field(default=4.0, gt=0, le=60)
    # Sync route handlers run in AnyIO's threadpool (P-01/P-07). Size
    # it against the DB pool: API_WORKERS * (DB_POOL_SIZE +
    # DB_MAX_OVERFLOW) + Celery concurrency must stay below the
    # PostgreSQL max_connections budget (see docs/operations/SCALING.md).
    API_THREADPOOL_TOKENS: int = Field(default=32, gt=0, le=256)
    # PDF rendering bounds (M-12).
    PDF_RENDER_TIMEOUT_MS: int = Field(default=60_000, gt=0, le=600_000)
    PDF_MAX_HTML_MB: int = Field(default=32, gt=0, le=256)
    # BE-22: Chromium renders are the heaviest per-request work in
    # the process; bound how many run at once per process.
    PDF_MAX_CONCURRENT_RENDERS: int = Field(default=2, gt=0, le=16)
    # PDF rendering location (D-06): "local" renders in-process
    # (needs Chromium in this image); "worker" dispatches rendering
    # to the light Celery queue so the API image ships without
    # Playwright/Chromium. Compose sets worker for the API service.
    REPORT_RENDER_MODE: str = Field(default="local", pattern="^(local|worker)$")
    # Scheduled encrypted backup (H-05). Empty dir disables scheduling;
    # the passphrase is read from the environment only, never stored.
    BACKUP_DIR: str = ""
    BACKUP_OFFSITE_DIR: str = ""
    BACKUP_PASSPHRASE: str = ""
    BACKUP_RETENTION_DAYS: int = Field(default=30, gt=0, le=3650)
    BACKUP_INTERVAL_HOURS: int = Field(default=24, gt=0, le=720)
    # Shared operator Kaggle account guardrails (M-09).
    KAGGLE_SHARED_MAX_PER_USER_PER_DAY: int = Field(default=10, gt=0, le=10_000)
    ACCOUNT_DELETION_RETENTION_DAYS: int = Field(default=30, ge=0, le=365)
    AUDIT_LOG_RETENTION_DAYS: int = Field(default=365, gt=0, le=3650)
    MAX_ACTIVE_RUNS_PER_USER: int = Field(default=3, gt=0, le=100)
    MAX_DATASETS_PER_USER: int = Field(default=100, gt=0, le=10_000)
    # Per-user stored-bytes ceiling enforced at dataset import time (see
    # session_service.user_storage_usage_bytes for exactly what is counted).
    MAX_STORAGE_BYTES_PER_USER: int = Field(
        default=5 * 1024 * 1024 * 1024, gt=0, le=1024 * 1024 * 1024 * 1024
    )
    STALE_QUEUED_RUN_SECONDS: int = Field(default=3600, gt=0, le=604_800)
    # A run waiting for user input holds the session and one active-run
    # slot; after this window without a reply it expires (CR2-03) so the
    # quota is never held forever. Replies use POST /runs/{id}/input.
    AWAITING_INPUT_TIMEOUT_SECONDS: int = Field(
        default=7 * 24 * 3600, gt=0, le=30 * 24 * 3600
    )
    # Async dataset import jobs: per-user concurrency/rate ceilings are
    # enforced at enqueue time (before any download or staging write),
    # and stale jobs are recovered by a bounded sweeper.  The running
    # lease exceeds the Celery hard time limit so a live worker is
    # never declared dead.
    DATASET_IMPORT_MAX_ACTIVE_PER_USER: int = Field(default=3, gt=0, le=100)
    DATASET_IMPORT_MAX_PER_MINUTE: int = Field(default=20, gt=0, le=10_000)
    DATASET_IMPORT_MAX_STAGED_UPLOADS_PER_USER: int = Field(default=3, gt=0, le=100)
    DATASET_IMPORT_STALE_QUEUED_SECONDS: int = Field(default=900, gt=0, le=604_800)
    DATASET_IMPORT_STALE_RUNNING_SECONDS: int = Field(default=7_560, gt=0, le=604_800)
    # Terminal import jobs: encrypted secrets and staged files are
    # cleared after this window; the row itself is deleted later
    # (CR2-13). Maintenance runs on a schedule, not inside GETs.
    DATASET_IMPORT_TERMINAL_SECRET_RETENTION_DAYS: int = Field(default=7, gt=0, le=365)
    DATASET_IMPORT_TERMINAL_RETENTION_DAYS: int = Field(default=90, gt=0, le=3650)
    MAINTENANCE_INTERVAL_SECONDS: int = Field(default=900, gt=0, le=86_400)
    # Per-user creation caps / retention (CR2-15/16).
    DATASET_VERSION_MAX_PER_SESSION: int = Field(default=100, gt=0, le=100_000)
    PREDICTION_HISTORY_MAX_PER_USER: int = Field(default=1000, gt=0, le=1_000_000)
    PREDICTION_HISTORY_RETENTION_DAYS: int = Field(default=180, gt=0, le=3650)
    PROVIDER_PROFILE_MAX_PER_USER: int = Field(default=50, gt=0, le=10_000)
    FS_RECOMMENDATION_RETENTION_DAYS: int = Field(default=90, gt=0, le=3650)
    # Storage-usage walk cache (CR2-12).
    STORAGE_USAGE_CACHE_SECONDS: int = Field(default=60, ge=0, le=3600)
    # Hard ceiling for a Kaggle archive download, checked before the
    # transfer starts (declared sizes / Content-Length) and again on
    # the downloaded file.  Image imports use the tighter archive cap.
    KAGGLE_MAX_DOWNLOAD_MB: int = Field(default=1_024, gt=0, le=8_192)
    CSV_CHUNK_SIZE: int = Field(default=10_000, gt=0, le=1_000_000)
    # ---------- Image classification dataset limits (V1) ----------
    # Server-only ceilings for image ZIP ingestion.  The request schema
    # does not accept overrides; an archive that would exceed a ceiling
    # is rejected before/without partial extraction (full rollback).
    IMAGE_MAX_ARCHIVE_SIZE_MB: int = Field(default=500, gt=0, le=2_048)
    IMAGE_MAX_UNCOMPRESSED_SIZE_MB: int = Field(default=1_024, gt=0, le=8_192)
    IMAGE_MAX_IMAGES: int = Field(default=20_000, gt=0, le=200_000)
    IMAGE_MAX_CLASSES: int = Field(default=200, gt=1, le=2_000)
    IMAGE_MIN_IMAGES_PER_CLASS: int = Field(default=3, gt=0, le=1_000)
    IMAGE_MAX_IMAGE_SIZE_MB: int = Field(default=20, gt=0, le=200)
    IMAGE_MAX_PIXELS: int = Field(default=25_000_000, gt=0, le=200_000_000)
    IMAGE_MAX_DIMENSION: int = Field(default=8_192, gt=0, le=65_535)
    # Per-entry and whole-archive uncompressed/compressed ceilings
    # (zip-bomb guard); tiny entries are exempt via a size floor in code.
    IMAGE_MAX_COMPRESSION_RATIO: int = Field(default=100, gt=1, le=10_000)
    IMAGE_PREVIEW_PER_CLASS: int = Field(default=4, ge=0, le=50)
    # Whole-archive decode budget (CR3-12): per-image caps alone allow
    # 20k x 25MP of decode work in one import.
    IMAGE_MAX_TOTAL_PIXELS: int = Field(
        default=5_000_000_000, gt=0, le=100_000_000_000)
    # Conservative server-only training ceilings (Phase 4).  A run config
    # above any ceiling is rejected at queue time, before any compute.
    IMAGE_TRAIN_MAX_EPOCHS: int = Field(default=50, gt=0, le=200)
    IMAGE_TRAIN_MAX_BATCH_SIZE: int = Field(default=64, gt=0, le=512)
    IMAGE_TRAIN_MAX_IMAGE_SIZE: int = Field(default=384, ge=32, le=512)
    IMAGE_TRAIN_MAX_RUNTIME_SECONDS: int = Field(default=3_600, gt=0, le=7_200)
    IMAGE_TRAIN_MAX_DATALOADER_WORKERS: int = Field(default=2, ge=0, le=8)
    IMAGE_TRAIN_MAX_CHECKPOINT_MB: int = Field(default=256, gt=0, le=2_048)
    IMAGE_TRAIN_MAX_ACTIVE_PER_USER: int = Field(default=1, gt=0, le=100)
    # CPU/GPU resource policy (Phase 5).  CUDA is used only when present
    # and allowed; otherwise training falls back to CPU and records why.
    IMAGE_TRAIN_ALLOW_CUDA: bool = True
    IMAGE_TRAIN_MAX_CPU_THREADS: int = Field(default=4, gt=0, le=64)
    IMAGE_TRAIN_MEMORY_BUDGET_MB: int = Field(default=2_048, gt=0, le=65_536)
    IMAGE_TRAIN_CUDA_MEMORY_FRACTION: float = Field(default=0.8, gt=0.0, le=1.0)
    # Playground inference ceilings (Phase 8).  Uploads are decoded in
    # memory only and never stored; per-image pixel/dimension limits
    # reuse IMAGE_MAX_PIXELS / IMAGE_MAX_DIMENSION above.
    IMAGE_PREDICT_MAX_IMAGES: int = Field(default=32, gt=0, le=256)
    IMAGE_PREDICT_MAX_IMAGE_SIZE_MB: int = Field(default=10, gt=0, le=100)
    IMAGE_PREDICT_MAX_TOTAL_SIZE_MB: int = Field(default=50, gt=0, le=500)
    IMAGE_PREDICT_BATCH_SIZE: int = Field(default=16, gt=0, le=128)
    DATASET_MEMORY_WARNING_MB: int = Field(default=512, gt=0)

    # ---------- ML ----------
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    VALIDATION_SIZE: float = 0.1
    # Bounds the automatic shortlist only; explicit choices use a resource budget.
    MAX_CANDIDATE_MODELS: int = 5
    MAX_MANUAL_MODEL_RESOURCE_UNITS: int = Field(default=20, gt=0)
    MAX_DENSE_CONVERSION_MB: int = Field(default=512, gt=0)
    PREDICTION_BATCH_SIZE: int = Field(default=256, gt=0)
    # Bounded in-process cache of deserialized inference artifacts,
    # keyed by (path, mtime, size); signature verification still runs
    # on every request (CR2-10).
    INFERENCE_MODEL_CACHE_ENTRIES: int = Field(default=4, ge=0, le=64)
    # Byte ceiling for that cache (P-04): entries alone do not bound
    # memory when one artifact can be hundreds of MB. 0 disables the
    # byte bound (entry bound still applies).
    INFERENCE_MODEL_CACHE_MAX_MB: int = Field(default=512, ge=0, le=65_536)
    # BE-16: API-process inference loads the whole artifact into RAM
    # (verified bytes + deserialized pipeline). Cap it well below the
    # 2 GiB storage artifact ceiling and bound concurrent loads;
    # larger models must be served by a worker, not the API process.
    INFERENCE_MAX_ARTIFACT_MB: int = Field(default=512, gt=0, le=16_384)
    INFERENCE_MAX_CONCURRENT_LOADS: int = Field(default=2, gt=0, le=32)
    # Bounded visualization frame cache (P-04), keyed by
    # (session, mtime, size); 0 entries disables it.
    VISUALIZATION_FRAME_CACHE_ENTRIES: int = Field(default=2, ge=0, le=32)
    VISUALIZATION_FRAME_CACHE_MAX_MB: int = Field(default=256, ge=0, le=65_536)
    # Estimator parallelism ceiling (P-09): catalog n_jobs=-1 is
    # rewritten to this value at execution time so concurrent Celery
    # training tasks cannot oversubscribe every core. Notebook
    # exports keep their recorded parameters.
    ESTIMATOR_MAX_JOBS: int = Field(default=2, ge=1, le=64)
    # Server-only ceilings for the future targetless execution path. The
    # request schema does not accept overrides for any of these values.
    TARGETLESS_MAX_ROWS: int = Field(default=100_000, gt=0, le=1_000_000)
    TARGETLESS_MAX_FEATURES: int = Field(default=500, gt=0, le=10_000)
    TARGETLESS_MAX_MEMORY_MB: int = Field(default=512, gt=0, le=16_384)
    TARGETLESS_MAX_EXECUTION_SECONDS: int = Field(default=1_800, gt=0, le=7_200)
    TARGETLESS_MAX_ESTIMATOR_JOBS: int = Field(default=2, ge=1, le=8)
    # ---------- Feature Selection benchmark (P3) ----------
    # Server-only conservative ceilings for one benchmark run. The request
    # schema does not accept overrides for any of these values; a request
    # that would exceed a ceiling is rejected explicitly before queueing
    # instead of starting work that can explode in cost. The baseline
    # candidate is always added by the server on top of MAX_CANDIDATES.
    FS_BENCHMARK_MAX_CANDIDATES: int = Field(default=6, gt=0, le=9)
    FS_BENCHMARK_MAX_FOLDS: int = Field(default=5, ge=2, le=5)
    FS_BENCHMARK_MAX_ROWS: int = Field(default=50_000, gt=0, le=1_000_000)
    FS_BENCHMARK_MAX_FEATURE_COLUMNS: int = Field(default=300, gt=0, le=2_000)
    FS_BENCHMARK_MAX_RUNTIME_SECONDS: int = Field(default=1_800, gt=0, le=7_200)
    FS_BENCHMARK_MAX_MEMORY_MB: int = Field(default=512, gt=0, le=16_384)
    # Total estimated SFS estimator fits across every outer fold of one
    # benchmark (the per-selector-fit cap in core.feature_selection still
    # applies inside each fold). RFE is bounded by total elimination
    # cycles across folds, on top of its per-fit cycle cap.
    FS_BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS: int = Field(
        default=20_000, gt=0, le=200_000
    )
    FS_BENCHMARK_RFE_MAX_TOTAL_CYCLES: int = Field(default=250, gt=0, le=5_000)
    FS_BENCHMARK_MAX_ACTIVE_PER_USER: int = Field(default=1, gt=0, le=100)
    FS_BENCHMARK_MAX_PER_USER_PER_DAY: int = Field(default=20, gt=0, le=10_000)
    # Retention: terminal, unadopted benchmarks beyond these bounds are
    # pruned opportunistically at creation; active/adopted rows are never
    # deleted by retention.
    FS_BENCHMARK_RETENTION_MAX_PER_USER: int = Field(default=50, gt=0, le=100_000)
    FS_BENCHMARK_RETENTION_DAYS: int = Field(default=90, gt=0, le=3_650)
    FS_BENCHMARK_RETENTION_BATCH: int = Field(default=100, gt=0, le=10_000)
    # ---------- Agent LLM Defaults ----------

    # These are fallback defaults. Each user can override temperature/max_tokens
    # per provider profile via the UI (stored in AIProviderProfile.configuration_json).
    LLM_TEMPERATURE: float = Field(default=0.2, ge=0, le=2)
    LLM_MAX_TOKENS: int = Field(default=4096, gt=0, le=131_072)

    # ---------- App Settings ----------
    APP_NAME: str = "Melyron"
    ENVIRONMENT: str = "development"
    # Deployment posture (BE-2). "auto" (default) keeps the historical
    # inference from ENVIRONMENT + public URLs, so local dev is
    # unchanged. "remote" forces the hardened posture regardless of
    # URLs. "local" forces the local posture even with public URLs and
    # therefore requires DEPLOYMENT_LOCAL_ACKNOWLEDGED=true, so it can
    # never be enabled by a stray copy-pasted env line.
    DEPLOYMENT_MODE: str = "auto"
    DEPLOYMENT_LOCAL_ACKNOWLEDGED: bool = False
    APP_BASE_URL: str = "http://localhost:8100"
    FRONTEND_URL: str = "http://localhost:3000"
    # Per-launch desktop credentials, generated by the Tauri shell
    # for every app launch and passed to the sidecar via its
    # environment (app.services.desktop_launch). Empty on web; the
    # desktop-local profile refuses to boot without them, and the
    # desktop-session endpoint fails closed if they are absent.
    # Never set these by hand or commit a value.
    MELYRON_DESKTOP_LAUNCH_SECRET: str = ""
    MELYRON_DESKTOP_INSTANCE_ID: str = ""

    # ---------- Auth (JWT) ----------
    SECRET_KEY: str = "CHANGE_ME"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=15, gt=0)
    REFRESH_TOKEN_EXPIRE_MINUTES: int = Field(default=10080, gt=0, le=525600)
    # Email-link tokens have their own lifetimes (CR2-04): a verification
    # or email-change link must survive a slow inbox, and a password-reset
    # link is short-lived but independent of the 15-minute access token.
    EMAIL_VERIFICATION_TOKEN_EXPIRE_MINUTES: int = Field(default=1440, gt=0, le=10080)
    PASSWORD_RESET_TOKEN_EXPIRE_MINUTES: int = Field(default=60, gt=0, le=1440)
    EMAIL_CHANGE_TOKEN_EXPIRE_MINUTES: int = Field(default=1440, gt=0, le=10080)
    AUTH_COOKIE_SECURE: bool | None = None
    AUTH_COOKIE_SAMESITE: str | None = None
    AUTH_COOKIE_DOMAIN: str | None = None
    REFRESH_RESPONSE_ENCRYPTION_KEY: str | None = None
    # How long the encrypted refresh response may be replayed for an
    # idempotent retry (BE-19). After this window the ciphertext (which
    # contains a live refresh token) is cleared, not retained.
    REFRESH_IDEMPOTENCY_WINDOW_SECONDS: int = Field(default=120, gt=0, le=3_600)
    ARTIFACT_SIGNING_KEY: str | None = None
    REQUIRE_SIGNED_ARTIFACTS: bool = False
    # BE-17: unsigned legacy artifacts are rejected by default even
    # locally. Loading them (pickle = code execution) requires this
    # explicit acknowledgement AND REQUIRE_SIGNED_ARTIFACTS=false,
    # and is refused at startup on remotely accessible deployments.
    ALLOW_UNSIGNED_LEGACY_ARTIFACTS: bool = False
    ALLOW_LOCAL_PROVIDER_ENDPOINTS: bool = False
    ENABLE_API_DOCS: bool = False
    # /metrics follows the API-docs pattern: on for local deployments,
    # off for remote/hosted ones unless explicitly enabled (then keep it
    # behind network controls; it is not authenticated).
    ENABLE_METRICS: bool = False
    MAX_ARTIFACT_SIZE_MB: int = Field(default=2048, gt=0, le=16384)

    # ---------- Google OAuth ----------
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_REDIRECT_URI: str = "http://localhost:8100/api/auth/google/callback"

    # ---------- Notebook handoff (Colab via Drive / Kaggle) ----------
    # Optional direct notebook transfer. When unset, the Google Drive client
    # falls back to GOOGLE_CLIENT_ID/SECRET above; when neither pair (or no
    # encryption key) is configured the feature disables itself safely and
    # reports configured=false instead of failing at startup.
    GOOGLE_DRIVE_CLIENT_ID: str = ""
    GOOGLE_DRIVE_CLIENT_SECRET: str = ""
    # Empty means APP_BASE_URL + /api/notebook-handoff/google/callback.
    GOOGLE_DRIVE_REDIRECT_URI: str = ""
    # Fernet key encrypting stored provider tokens at rest. Falls back to
    # PROVIDER_CREDENTIAL_ENCRYPTION_KEY when unset.
    NOTEBOOK_HANDOFF_ENCRYPTION_KEY: str | None = None
    # Comma-separated older handoff keys, decrypt-only (M-04 rotation).
    NOTEBOOK_HANDOFF_PREVIOUS_KEYS: str | None = None
    # Per-purpose JWT keys (L-03); empty falls back to SECRET_KEY locally,
    # remote deployments must set distinct values (validated at startup).
    JWT_ACCESS_KEY: str | None = None
    JWT_REFRESH_KEY: str | None = None
    JWT_EMAIL_KEY: str | None = None
    JWT_ISSUER: str = "melyron"
    JWT_AUDIENCE: str = "melyron-api"

    # ---------- Email (Resend) ----------
    RESEND_API_KEY: str = ""
    EMAIL_FROM: str = "onboarding@resend.dev"
    EMAIL_FROM_NAME: str = "Melyron Support"
    EMAIL_VERIFY_SUBJECT: str = "Verify your Melyron Account"

    @field_validator("REGISTRATION_MODE")
    @classmethod
    def validate_registration_mode(cls, value: str) -> str:
        # Fail at startup (BE-25): an unknown mode previously fell
        # through route checks unpredictably instead of refusing to boot.
        mode = str(value).strip().lower()
        if mode not in {"open", "invite", "closed"}:
            raise ValueError(
                "REGISTRATION_MODE must be one of: open, invite, closed."
            )
        return mode

    @field_validator("AUTH_COOKIE_SAMESITE")
    @classmethod
    def validate_cookie_samesite(cls, value: str | None) -> str | None:
        if value is None:
            return None
        same_site = str(value).strip().lower()
        if not same_site:
            return None
        if same_site not in {"lax", "strict", "none"}:
            raise ValueError("AUTH_COOKIE_SAMESITE must be lax, strict, or none.")
        return same_site

    @model_validator(mode="after")
    def derive_storage_subdirs(self) -> "Settings":
        # BE-25: setting STORAGE_DIR alone must move the subdirs with
        # it. Only dirs the operator did not set explicitly (init or
        # env) are derived; explicit UPLOAD_DIR etc. always win.
        for field, name in (
            ("UPLOAD_DIR", "uploads"),
            ("REPORT_DIR", "reports"),
            ("FIGURE_DIR", "figures"),
            ("MODEL_DIR", "models"),
        ):
            if field not in self.model_fields_set:
                object.__setattr__(self, field, self.STORAGE_DIR / name)
        return self

    @field_validator("DEPLOYMENT_MODE")
    @classmethod
    def validate_deployment_mode(cls, value: str) -> str:
        mode = str(value).strip().lower()
        if mode not in {"auto", "local", "remote"}:
            raise ValueError(
                "DEPLOYMENT_MODE must be one of: auto, local, remote."
            )
        return mode

    @field_validator("ACCESS_TOKEN_EXPIRE_MINUTES")
    @classmethod
    def cap_legacy_access_lifetime(cls, value: int) -> int:
        # Existing deployments may contain the old 10080-minute setting.
        # Cap it at one day during P0.3 migration; update .env to the 15-minute
        # default to restore a short-lived access-token policy.
        return min(value, 1440)

    @field_validator("AUTH_COOKIE_DOMAIN")
    @classmethod
    def validate_cookie_domain(cls, value: str | None) -> str | None:
        if value is None:
            return None
        domain = value.strip().lower()
        if not domain:
            return None
        if any(char.isspace() for char in domain):
            raise ValueError("AUTH_COOKIE_DOMAIN must not contain whitespace.")
        if "://" in domain or "/" in domain or "?" in domain or "#" in domain:
            raise ValueError("AUTH_COOKIE_DOMAIN must be a domain name, not a URL.")
        if "@" in domain:
            raise ValueError("AUTH_COOKIE_DOMAIN must not contain user information.")
        return domain

    @model_validator(mode="after")
    def validate_worker_lease_intervals(self) -> "Settings":
        if self.RUN_WORKER_LEASE_SECONDS < self.RUN_WORKER_HEARTBEAT_SECONDS * 3:
            raise ValueError(
                "RUN_WORKER_LEASE_SECONDS must be at least three heartbeat intervals."
            )
        return self

    def ensure_dirs(self) -> None:
        for directory in (self.UPLOAD_DIR, self.REPORT_DIR, self.FIGURE_DIR, self.MODEL_DIR):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()

# "desktop" is the Tauri sidecar profile: loopback-only, single user,
# SQLite instead of Postgres/Redis (see desktop_profile_defaults).
_LOCAL_ENVIRONMENTS = {"development", "dev", "local", "test", "testing", "e2e", "desktop"}
# tauri.localhost is the Tauri webview origin (not routable); treating
# it as a public host would misclassify every desktop install as remote.
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "tauri.localhost"}
_PLACEHOLDER_SECRET = re.compile(
    r"(change[_-]?me|your[_-].*here|placeholder|example|replace[_-]?me|"
    r"strong[_-]?32[_-]?char|secret[_-]?here|todo|xxx+)",
    re.IGNORECASE,
)
_ALLOWED_JWT_ALGORITHMS = {"HS256", "HS384", "HS512"}


def _is_local_url(value: str) -> bool:
    try:
        host = urlsplit(value).hostname
    except ValueError:
        return False
    return host is None or host.lower() in _LOCAL_HOSTS


def is_desktop_environment(config: Settings) -> bool:
    """True for the Tauri desktop sidecar profile (ENVIRONMENT=desktop)."""
    return config.ENVIRONMENT.strip().lower() == "desktop"


def is_desktop_local(config: Settings) -> bool:
    """Desktop profile that is not exposed as a remote deployment.

    Every desktop-only behaviour keys off this, never off the
    ENVIRONMENT string alone: a desktop profile accidentally exposed
    with public URLs is remote again and keeps the web posture.
    Defined after is_remote_deployment below at runtime; the name is
    resolved when called, not when defined.
    """
    return is_desktop_environment(config) and not is_remote_deployment(config)


def _sqlite_url(prefix: str, path: Path) -> str:
    # SQLite URI filename form with a percent-encoded path. The plain
    # sqlite:////abs/path form cannot represent '?', '#', or '%' in a
    # real app-data path (SQLAlchemy passes the path through literally
    # and does not unquote %20-style escapes); the file:...?uri=true
    # form is unquoted by SQLite itself and works through SQLAlchemy,
    # the kombu sqla broker, and the Celery db result backend.
    posix = Path(path).as_posix()
    return f"{prefix}:///file:{quote(posix, safe='/:')}?uri=true"


def desktop_profile_defaults(data_dir: Path, port: int = 8100) -> dict[str, object]:
    """Settings values for the desktop profile, derived from the data dir.

    The sidecar entrypoint applies these (explicit environment values
    still win there); web defaults are untouched. Queue/state URLs use
    the SQLite profile of the unified state/queue interface
    (app.services.state_store): sqla broker, db result backend, sqlite
    lease/rate-limit state — no Redis or Postgres process on desktop.
    Secrets are deliberately absent: they are generated on first run
    into the data dir, never baked into an installer or this profile.
    """
    # Absolute, so API/worker/beat children can never resolve the
    # SQLite files against different working directories.
    data_dir = Path(data_dir).expanduser().resolve()
    return {
        "ENVIRONMENT": "desktop",
        "DEPLOYMENT_MODE": "auto",
        "STORAGE_BACKEND": "local",
        "API_HOST": "127.0.0.1",
        "API_PORT": port,
        "DATABASE_URL": _sqlite_url("sqlite", data_dir / "melyron.db"),
        "STORAGE_DIR": data_dir / "storage",
        # Explicit (not just derived from STORAGE_DIR): an inherited
        # UPLOAD_DIR etc. must not redirect desktop user data.
        "UPLOAD_DIR": data_dir / "storage" / "uploads",
        "REPORT_DIR": data_dir / "storage" / "reports",
        "FIGURE_DIR": data_dir / "storage" / "figures",
        "MODEL_DIR": data_dir / "storage" / "models",
        "CELERY_BROKER_URL": _sqlite_url("sqla+sqlite", data_dir / "broker.db"),
        "CELERY_RESULT_BACKEND": _sqlite_url("db+sqlite", data_dir / "results.db"),
        "REDIS_STATE_URL": _sqlite_url("sqlite", data_dir / "state.db"),
        "APP_BASE_URL": f"http://127.0.0.1:{port}",
        "FRONTEND_URL": "http://tauri.localhost",
        "CORS_ORIGINS": [
            "http://tauri.localhost",
            "https://tauri.localhost",
            "tauri://localhost",
            f"http://127.0.0.1:{port}",
        ],
        # Single local user, no login/registration at all: the
        # desktop-session endpoint provisions/adopts the local user
        # and credential auth endpoints are disabled in this profile.
        # PDF rendering stays in-process (Chromium bundling is a
        # packaging decision, see docs/desktop-architecture.md).
        "REGISTRATION_MODE": "closed",
        "ALLOW_PUBLIC_REGISTRATION": False,
        "REGISTRATION_INVITE_CODES": [],
        "REPORT_RENDER_MODE": "local",
        # No account/mail/OAuth surface and no operator endpoints on
        # the loopback sidecar; the entrypoint forces these values
        # over any stray inherited environment.
        "ENABLE_API_DOCS": False,
        "ENABLE_METRICS": False,
        "GOOGLE_CLIENT_ID": "",
        "GOOGLE_CLIENT_SECRET": "",
        "GOOGLE_DRIVE_CLIENT_ID": "",
        "GOOGLE_DRIVE_CLIENT_SECRET": "",
        "RESEND_API_KEY": "",
        "BACKUP_DIR": "",
        "BACKUP_OFFSITE_DIR": "",
        "BACKUP_PASSPHRASE": "",
        "ALLOW_UNSIGNED_LEGACY_ARTIFACTS": False,
        "AUTH_COOKIE_DOMAIN": "",
        "TRUSTED_PROXY_IPS": "",
        "TRUSTED_PROXY_HOPS": 0,
        # DataLoader workers spawn via multiprocessing; in the frozen
        # Windows sidecar (solo/thread Celery pools) that re-executes
        # the sidecar binary and hangs/fails. In-process loading only.
        "IMAGE_TRAIN_MAX_DATALOADER_WORKERS": 0,
        # Estimator joblib/loky parallelism re-executes the frozen
        # sidecar binary on Windows; keep estimators single-job on
        # desktop (mirrored in desktop_entry.desktop_env).
        "ESTIMATOR_MAX_JOBS": 1,
        "TARGETLESS_MAX_ESTIMATOR_JOBS": 1,
        # The webview origin (tauri.localhost) is cross-site to the
        # loopback API; Lax cookies would not be sent on refresh/logout
        # POSTs. None+Secure is the cross-site cookie mode; loopback is
        # a trustworthy origin for Secure in Chromium/WebView2 (verify
        # in the packaged Windows pass).
        "AUTH_COOKIE_SAMESITE": "none",
        "AUTH_COOKIE_SECURE": True,
    }


def is_remote_deployment(config: Settings) -> bool:
    """True unless this is explicitly local/test with only local origins.

    DEPLOYMENT_MODE (BE-2) overrides inference: "remote" always uses
    the hardened posture, "local" always uses the local posture
    (validate_security_settings requires an explicit acknowledgement
    for it). "auto" keeps inference: security validation must not
    depend on one exact ENVIRONMENT string — staging/prod/unknown
    names, or any non-local public URL/CORS origin, are treated as
    remotely accessible.
    """
    mode = (config.DEPLOYMENT_MODE or "auto").strip().lower()
    if mode == "remote":
        return True
    if mode == "local":
        return False
    if config.ENVIRONMENT.strip().lower() not in _LOCAL_ENVIRONMENTS:
        return True
    urls = [config.APP_BASE_URL, config.FRONTEND_URL, *config.CORS_ORIGINS]
    return any(url and not _is_local_url(url) for url in urls)


def _validate_fernet_key(value: str, name: str) -> None:
    try:
        Fernet(value.encode("ascii"))
    except (TypeError, ValueError, UnicodeEncodeError):
        raise RuntimeError(
            f"{name} must be a valid Fernet key "
            "(URL-safe Base64 encoding of 32 bytes)."
        ) from None


logger = logging.getLogger(__name__)


def validate_security_settings(config: Settings) -> None:
    remote = is_remote_deployment(config)
    mode = (config.DEPLOYMENT_MODE or "auto").strip().lower()
    if mode == "local":
        # Forcing local posture disables remote hardening (secure
        # cookies, key requirements, docs/metrics gating); require a
        # deliberate acknowledgement and leave an audit trail (BE-2).
        if not config.DEPLOYMENT_LOCAL_ACKNOWLEDGED:
            raise RuntimeError(
                "DEPLOYMENT_MODE=local forces the local security posture "
                "and requires DEPLOYMENT_LOCAL_ACKNOWLEDGED=true. Set "
                "DEPLOYMENT_MODE=remote (or auto) for any remotely "
                "accessible deployment."
            )
        logger.warning(
            "DEPLOYMENT_MODE=local acknowledged: remote-deployment "
            "hardening is disabled by explicit operator choice."
        )
    if is_desktop_environment(config) and not remote:
        # The sidecar entrypoint forces the desktop profile and
        # generates per-install secrets before Settings is imported.
        # Refuse to boot a hand-assembled "desktop" config that drifts
        # from it (stray inherited env, copied web .env): loopback
        # only, SQLite queue/state, no registration/docs/metrics/mail,
        # and strong, purpose-separated generated secrets.
        if config.API_HOST.strip().lower() not in _LOCAL_HOSTS:
            raise RuntimeError(
                "Desktop profile must bind a loopback API_HOST."
            )
        for name, url, schemes in (
            ("DATABASE_URL", config.DATABASE_URL, {"sqlite"}),
            ("CELERY_BROKER_URL", config.CELERY_BROKER_URL, {"sqla+sqlite", "sqlite"}),
            ("CELERY_RESULT_BACKEND", config.CELERY_RESULT_BACKEND, {"db+sqlite", "sqlite"}),
            ("REDIS_STATE_URL", config.REDIS_STATE_URL, {"sqlite"}),
        ):
            if urlsplit(url or "").scheme.lower() not in schemes:
                raise RuntimeError(
                    f"Desktop profile requires a SQLite {name}."
                )
        if config.REGISTRATION_MODE.strip().lower() != "closed":
            raise RuntimeError("Desktop profile requires REGISTRATION_MODE=closed.")
        if config.ENABLE_API_DOCS or config.ENABLE_METRICS:
            raise RuntimeError(
                "Desktop profile requires ENABLE_API_DOCS and "
                "ENABLE_METRICS to be false."
            )
        if config.REPORT_RENDER_MODE.strip().lower() != "local":
            raise RuntimeError("Desktop profile requires REPORT_RENDER_MODE=local.")
        if config.IMAGE_TRAIN_MAX_DATALOADER_WORKERS != 0:
            raise RuntimeError(
                "Desktop profile requires IMAGE_TRAIN_MAX_DATALOADER_WORKERS=0."
            )
        desktop_secrets = {
            "SECRET_KEY": config.SECRET_KEY.strip(),
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": (
                config.PROVIDER_CREDENTIAL_ENCRYPTION_KEY or ""
            ).strip(),
            "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": (
                config.NOTEBOOK_HANDOFF_ENCRYPTION_KEY or ""
            ).strip(),
            "ARTIFACT_SIGNING_KEY": (config.ARTIFACT_SIGNING_KEY or "").strip(),
            "REFRESH_RESPONSE_ENCRYPTION_KEY": (
                config.REFRESH_RESPONSE_ENCRYPTION_KEY or ""
            ).strip(),
        }
        for name, value in desktop_secrets.items():
            if len(value) < 32 or _PLACEHOLDER_SECRET.search(value):
                raise RuntimeError(
                    f"Desktop profile requires a generated {name} of at "
                    "least 32 characters (the sidecar creates it in the "
                    "app data directory on first run)."
                )
        if len(set(desktop_secrets.values())) != len(desktop_secrets):
            raise RuntimeError(
                "Desktop profile secrets must differ per purpose."
            )
        _validate_fernet_key(
            desktop_secrets["PROVIDER_CREDENTIAL_ENCRYPTION_KEY"],
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
        )
        _validate_fernet_key(
            desktop_secrets["NOTEBOOK_HANDOFF_ENCRYPTION_KEY"],
            "NOTEBOOK_HANDOFF_ENCRYPTION_KEY",
        )
        # Per-launch credentials (shell-generated, environment only):
        # without them any local user could forge the loopback
        # desktop-session headers, and the shell could not tell its
        # own sidecar from a foreign process on the port. The
        # sidecar entrypoint generates ephemeral values when run
        # without the shell, so a missing pair here means a
        # hand-assembled desktop config: refuse to boot.
        launch_secret = (config.MELYRON_DESKTOP_LAUNCH_SECRET or "").strip()
        if (
            len(launch_secret) < 32
            or any(char.isspace() for char in launch_secret)
            or _PLACEHOLDER_SECRET.search(launch_secret)
            or launch_secret in set(desktop_secrets.values())
        ):
            raise RuntimeError(
                "Desktop profile requires a per-launch "
                "MELYRON_DESKTOP_LAUNCH_SECRET of at least 32 "
                "characters, generated by the desktop shell for "
                "this launch and distinct from the per-install "
                "secrets."
            )
        instance_id = (config.MELYRON_DESKTOP_INSTANCE_ID or "").strip()
        if len(instance_id) < 16 or any(
            char.isspace() for char in instance_id
        ):
            raise RuntimeError(
                "Desktop profile requires a per-launch "
                "MELYRON_DESKTOP_INSTANCE_ID generated by the "
                "desktop shell for this launch."
            )
    if remote and config.ALLOW_LOCAL_PROVIDER_ENDPOINTS:
        # Loopback provider endpoints are an SSRF surface on a hosted
        # deployment; the flag must never silently re-enable them
        # (BE-5). Isolated single-tenant installs use
        # DEPLOYMENT_MODE=local with its acknowledgement instead.
        raise RuntimeError(
            "ALLOW_LOCAL_PROVIDER_ENDPOINTS must not be true for any "
            "remotely accessible deployment. For an isolated "
            "single-tenant install, use DEPLOYMENT_MODE=local with "
            "DEPLOYMENT_LOCAL_ACKNOWLEDGED=true instead."
        )
    if remote and config.ALLOW_UNSIGNED_LEGACY_ARTIFACTS:
        # BE-17: same posture as ALLOW_LOCAL_PROVIDER_ENDPOINTS; an
        # unsigned pickle must never become loadable on a hosted
        # deployment by copying a local .env line.
        raise RuntimeError(
            "ALLOW_UNSIGNED_LEGACY_ARTIFACTS must not be true for any "
            "remotely accessible deployment. Retrain or re-export "
            "unsigned artifacts with a supported Melyron release."
        )
    algorithm = config.ALGORITHM.strip().upper()
    if algorithm not in _ALLOWED_JWT_ALGORITHMS:
        raise RuntimeError("ALGORITHM must be one of HS256, HS384, or HS512.")

    if remote and config.REGISTRATION_MODE.strip().lower() == "open" and not config.ALLOW_PUBLIC_REGISTRATION:
        raise RuntimeError("Open registration remotely requires ALLOW_PUBLIC_REGISTRATION=true as an explicit opt-in.")
    # SameSite=None cookies are rejected by browsers without Secure
    # and would otherwise silently break (or weaken) auth (BE-25).
    # Effective Secure mirrors _cookie_options: explicit value wins,
    # otherwise remote deployments default to Secure.
    same_site_value = (config.AUTH_COOKIE_SAMESITE or "").strip().lower()
    effective_secure = (
        config.AUTH_COOKIE_SECURE
        if config.AUTH_COOKIE_SECURE is not None
        else remote
    )
    if same_site_value == "none" and not effective_secure:
        raise RuntimeError(
            "AUTH_COOKIE_SAMESITE=none (SameSite=None) requires "
            "AUTH_COOKIE_SECURE=true."
        )
    if remote:
        secret_key = config.SECRET_KEY.strip()
        if len(secret_key) < 32 or _PLACEHOLDER_SECRET.search(secret_key):
            raise RuntimeError(
                "SECRET_KEY must be a unique random value of at least 32 "
                "characters for any remotely accessible deployment."
            )
        if "postgres:postgres@" in config.DATABASE_URL:
            raise RuntimeError(
                "Default DB password detected. Set a real password for any "
                "remotely accessible deployment."
            )
        for origin in config.CORS_ORIGINS:
            parsed = urlsplit(origin)
            if origin == "*" or parsed.scheme != "https" or not parsed.hostname:
                raise RuntimeError(
                    "CORS_ORIGINS must contain exact HTTPS origins for any "
                    "remotely accessible deployment."
                )
        if config.AUTH_COOKIE_SECURE is False:
            raise RuntimeError(
                "AUTH_COOKIE_SECURE must not be false for any remotely "
                "accessible deployment."
            )
        same_site = (config.AUTH_COOKIE_SAMESITE or "").strip().lower()
        if same_site and same_site not in {"lax", "strict", "none"}:
            raise RuntimeError("AUTH_COOKIE_SAMESITE must be lax, strict, or none.")

    if remote and not (config.RESEND_API_KEY or "").strip():
        # Registration is open and verification/password-reset are
        # email-only; a remote deployment without mail silently locks
        # every new account (CR2-20). Fail at startup instead.
        raise RuntimeError(
            "RESEND_API_KEY is required for any remotely accessible "
            "deployment (email verification and password reset)."
        )

    if remote:
        # Public URLs are baked into email links, OAuth redirects and
        # cookie decisions; plain HTTP remotely leaks tokens (BE-25).
        for name, value in (
            ("APP_BASE_URL", config.APP_BASE_URL),
            ("FRONTEND_URL", config.FRONTEND_URL),
        ):
            parsed_url = urlsplit(value or "")
            if parsed_url.scheme != "https" or not parsed_url.hostname:
                raise RuntimeError(
                    f"{name} must be an https:// URL for any remotely "
                    "accessible deployment."
                )

    enc_key = (config.PROVIDER_CREDENTIAL_ENCRYPTION_KEY or "").strip()
    if not enc_key:
        if remote:
            raise RuntimeError(
                "PROVIDER_CREDENTIAL_ENCRYPTION_KEY is required for any "
                "remotely accessible deployment."
            )
    else:
        if _PLACEHOLDER_SECRET.search(enc_key):
            raise RuntimeError(
                "PROVIDER_CREDENTIAL_ENCRYPTION_KEY must be a valid Fernet key "
                "(URL-safe Base64 encoding of 32 bytes)."
            )
        _validate_fernet_key(enc_key, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY")
    # Rotation keys decrypt old credentials via MultiFernet; a malformed
    # entry must fail at startup, not when a credential is first used.
    for prev in (config.PROVIDER_CREDENTIAL_PREVIOUS_KEYS or "").split(","):
        if prev.strip():
            _validate_fernet_key(prev.strip(), "PROVIDER_CREDENTIAL_PREVIOUS_KEYS")

    artifact_key = (config.ARTIFACT_SIGNING_KEY or "").strip()
    if remote:
        if len(artifact_key) < 32 or _PLACEHOLDER_SECRET.search(artifact_key):
            raise RuntimeError(
                "ARTIFACT_SIGNING_KEY must be a unique random value of at "
                "least 32 characters for any remotely accessible deployment."
            )
        if artifact_key in {
            config.SECRET_KEY.strip(),
            enc_key,
            (config.REFRESH_RESPONSE_ENCRYPTION_KEY or "").strip(),
        }:
            raise RuntimeError(
                "ARTIFACT_SIGNING_KEY must differ from JWT and encryption keys."
            )
    elif artifact_key and (
        len(artifact_key) < 32 or _PLACEHOLDER_SECRET.search(artifact_key)
    ):
        raise RuntimeError(
            "ARTIFACT_SIGNING_KEY must be at least 32 characters when configured."
        )

    # Handoff key must be independent of provider credentials (M-04):
    # rotating the provider key must not orphan stored Google/Kaggle
    # tokens, and vice versa.
    handoff_key = (config.NOTEBOOK_HANDOFF_ENCRYPTION_KEY or "").strip()
    if remote and not handoff_key:
        raise RuntimeError(
            "NOTEBOOK_HANDOFF_ENCRYPTION_KEY is required for any remotely "
            "accessible deployment (it must not fall back to the provider "
            "credential key)."
        )
    if handoff_key:
        # Comma-separated rotation list: active key first, older keys
        # decrypt-only. Every entry must be a valid Fernet key.
        entries = [entry.strip() for entry in handoff_key.split(",") if entry.strip()]
        if entries and entries[0] == enc_key:
            raise RuntimeError(
                "NOTEBOOK_HANDOFF_ENCRYPTION_KEY must differ from "
                "PROVIDER_CREDENTIAL_ENCRYPTION_KEY."
            )
        for entry in entries:
            _validate_fernet_key(entry, "NOTEBOOK_HANDOFF_ENCRYPTION_KEY")
    for prev in (config.NOTEBOOK_HANDOFF_PREVIOUS_KEYS or "").split(","):
        if prev.strip():
            _validate_fernet_key(prev.strip(), "NOTEBOOK_HANDOFF_PREVIOUS_KEYS")
    # Redis must be authenticated (and TLS when not loopback) remotely (H-07).
    if remote:
        for name, url in (
            ("CELERY_BROKER_URL", config.CELERY_BROKER_URL),
            ("CELERY_RESULT_BACKEND", config.CELERY_RESULT_BACKEND),
            ("REDIS_STATE_URL", config.REDIS_STATE_URL),
        ):
            parsed = urlsplit(url)
            if parsed.scheme not in {"redis", "rediss"}:
                raise RuntimeError(f"{name} must be a redis:// or rediss:// URL.")
            if not parsed.password:
                raise RuntimeError(
                    f"{name} must include a Redis password for any remotely "
                    "accessible deployment."
                )
            host = (parsed.hostname or "").lower()
            internal_hosts = {
                h.strip().lower()
                for h in (config.REDIS_INTERNAL_HOSTS or "").split(",")
                if h.strip()
            }
            if (
                host not in _LOCAL_HOSTS
                and host not in internal_hosts
                and parsed.scheme != "rediss"
            ):
                raise RuntimeError(
                    f"{name} must use rediss:// (TLS) when Redis is not on "
                    "loopback."
                )
        # Per-purpose JWT keys (L-03).
        jwt_keys = {
            "JWT_ACCESS_KEY": (config.JWT_ACCESS_KEY or "").strip(),
            "JWT_REFRESH_KEY": (config.JWT_REFRESH_KEY or "").strip(),
            "JWT_EMAIL_KEY": (config.JWT_EMAIL_KEY or "").strip(),
        }
        for name, value in jwt_keys.items():
            if len(value) < 32 or _PLACEHOLDER_SECRET.search(value):
                raise RuntimeError(
                    f"{name} must be a unique random value of at least 32 "
                    "characters for any remotely accessible deployment."
                )
        if len(set(jwt_keys.values())) != 3 or config.SECRET_KEY.strip() in set(
            jwt_keys.values()
        ):
            raise RuntimeError(
                "JWT_ACCESS_KEY, JWT_REFRESH_KEY and JWT_EMAIL_KEY must all "
                "differ from each other and from SECRET_KEY."
            )

    refresh_key = (config.REFRESH_RESPONSE_ENCRYPTION_KEY or "").strip()
    if refresh_key:
        if len(refresh_key) < 32 or _PLACEHOLDER_SECRET.search(refresh_key):
            raise RuntimeError(
                "REFRESH_RESPONSE_ENCRYPTION_KEY must be a unique random "
                "value of at least 32 characters when configured."
            )
        if refresh_key in {config.SECRET_KEY.strip(), enc_key}:
            raise RuntimeError(
                "REFRESH_RESPONSE_ENCRYPTION_KEY must differ from SECRET_KEY "
                "and PROVIDER_CREDENTIAL_ENCRYPTION_KEY."
            )

    if remote:
        # Purpose separation, complete (audit Low): the pairwise checks
        # above covered only some pairs — ARTIFACT_SIGNING_KEY could
        # equal a JWT or handoff key, and the handoff/refresh keys were
        # never compared with the JWT keys. Every configured key must
        # differ from every key serving a different purpose, including
        # rotation (previous) keys, so one leaked/rotated value never
        # silently serves two purposes. Remote deployments only: local
        # dev/test fallbacks (e.g. JWT keys falling back to SECRET_KEY)
        # stay usable.
        def _split_keys(value: str | None) -> list[str]:
            return [entry.strip() for entry in (value or "").split(",") if entry.strip()]

        purpose_keys: dict[str, list[str]] = {
            "SECRET_KEY": [config.SECRET_KEY.strip()],
            "JWT_ACCESS_KEY": _split_keys(config.JWT_ACCESS_KEY),
            "JWT_REFRESH_KEY": _split_keys(config.JWT_REFRESH_KEY),
            "JWT_EMAIL_KEY": _split_keys(config.JWT_EMAIL_KEY),
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": [enc_key] if enc_key else [],
            "PROVIDER_CREDENTIAL_PREVIOUS_KEYS": _split_keys(
                config.PROVIDER_CREDENTIAL_PREVIOUS_KEYS
            ),
            "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": _split_keys(handoff_key),
            "NOTEBOOK_HANDOFF_PREVIOUS_KEYS": _split_keys(
                config.NOTEBOOK_HANDOFF_PREVIOUS_KEYS
            ),
            "ARTIFACT_SIGNING_KEY": [artifact_key] if artifact_key else [],
            "REFRESH_RESPONSE_ENCRYPTION_KEY": [refresh_key] if refresh_key else [],
        }
        # Previous keys belong to their purpose's family: a provider
        # previous key may not equal a handoff key, etc. Families that
        # share a purpose may repeat a value only within themselves
        # (rotation lists), never across purposes.
        families = {
            "PROVIDER_CREDENTIAL_PREVIOUS_KEYS": "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
            "NOTEBOOK_HANDOFF_PREVIOUS_KEYS": "NOTEBOOK_HANDOFF_ENCRYPTION_KEY",
        }
        seen: dict[str, str] = {}
        for name, values in purpose_keys.items():
            family = families.get(name, name)
            for value in values:
                owner = seen.setdefault(value, family)
                if owner != family:
                    raise RuntimeError(
                        f"{name} must differ from {owner}: every "
                        "encryption/signing key must be unique to its "
                        "purpose for any remotely accessible deployment."
                    )
