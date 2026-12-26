"""
Application configuration.
Values are read from environment variables (or a .env file).
"""
from pathlib import Path
import os
import re
from urllib.parse import urlsplit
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
    CELERY_RESULT_BACKEND: str = "redis://localhost:6479/0"
    RUN_WORKER_HEARTBEAT_SECONDS: float = Field(default=10, gt=0, le=120)
    RUN_WORKER_LEASE_SECONDS: int = Field(default=45, gt=0, le=600)

    # ---------- Database ----------
    DATABASE_URL: str = (
        "postgresql+psycopg2://postgres:postgres@localhost:5433/automl"
    )

    # ---------- Agent Logic Limits ----------
    AGENT_MAX_ITERATIONS: int = Field(default=8, gt=0, le=32)
    AGENT_MAX_TOOL_CALLS: int = Field(default=12, gt=0, le=64)
    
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
    MAX_ACTIVE_RUNS_PER_USER: int = Field(default=3, gt=0, le=100)
    MAX_DATASETS_PER_USER: int = Field(default=100, gt=0, le=10_000)
    # Per-user stored-bytes ceiling enforced at dataset import time (see
    # session_service.user_storage_usage_bytes for exactly what is counted).
    MAX_STORAGE_BYTES_PER_USER: int = Field(
        default=5 * 1024 * 1024 * 1024, gt=0, le=1024 * 1024 * 1024 * 1024
    )
    STALE_QUEUED_RUN_SECONDS: int = Field(default=3600, gt=0, le=604_800)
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
    APP_NAME: str = "AutoML Agent"
    ENVIRONMENT: str = "development"
    APP_BASE_URL: str = "http://localhost:8100"
    FRONTEND_URL: str = "http://localhost:3000"

    # ---------- Auth (JWT) ----------
    SECRET_KEY: str = "CHANGE_ME"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=15, gt=0)
    REFRESH_TOKEN_EXPIRE_MINUTES: int = Field(default=10080, gt=0, le=525600)
    AUTH_COOKIE_SECURE: bool | None = None
    AUTH_COOKIE_SAMESITE: str | None = None
    AUTH_COOKIE_DOMAIN: str | None = None
    REFRESH_RESPONSE_ENCRYPTION_KEY: str | None = None
    ARTIFACT_SIGNING_KEY: str | None = None
    REQUIRE_SIGNED_ARTIFACTS: bool = False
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

    # ---------- Email (Resend) ----------
    RESEND_API_KEY: str = ""
    EMAIL_FROM: str = "onboarding@resend.dev"
    EMAIL_FROM_NAME: str = "AutoML Support"
    EMAIL_VERIFY_SUBJECT: str = "Verify your Account"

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

_LOCAL_ENVIRONMENTS = {"development", "dev", "local", "test", "testing", "e2e"}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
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


def is_remote_deployment(config: Settings) -> bool:
    """True unless this is explicitly local/test with only local origins.

    Security validation must not depend on one exact ENVIRONMENT string:
    staging/prod/unknown names, or any non-local public URL/CORS origin,
    are treated as remotely accessible.
    """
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


def validate_security_settings(config: Settings) -> None:
    remote = is_remote_deployment(config)
    algorithm = config.ALGORITHM.strip().upper()
    if algorithm not in _ALLOWED_JWT_ALGORITHMS:
        raise RuntimeError("ALGORITHM must be one of HS256, HS384, or HS512.")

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
