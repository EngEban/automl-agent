"""
Application configuration.
Values are read from environment variables (or a .env file).
"""
from pathlib import Path
import os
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

    # ---------- Report Agent Config ----------
    # Note: LLM providers and API keys are managed entirely via the UI and DB.
    REPORT_AGENT_ENABLED: bool = True          
    REPORT_LLM_MAX_TOKENS: int = Field(default=4096, gt=0, le=16_000)

    # ---------- User-managed AI providers ----------
    PROVIDER_CREDENTIAL_ENCRYPTION_KEY: str | None = None
    PROVIDER_TEST_TIMEOUT_SECONDS: int = Field(default=30, gt=0, le=60)

    # ---------- Data limits ----------
    MAX_FILE_SIZE_MB: int = 200
    UPLOAD_RECONCILIATION_GRACE_SECONDS: int = Field(
        default=86_400, gt=0, le=2_592_000
    )
    MAX_ROWS_SAMPLE: int = Field(default=100_000, gt=0)
    CSV_CHUNK_SIZE: int = Field(default=10_000, gt=0, le=1_000_000)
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

    # ---------- Google OAuth ----------
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_REDIRECT_URI: str = "http://localhost:8100/api/auth/google/callback"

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

def validate_security_settings(config: Settings) -> None:
    is_production = config.ENVIRONMENT.strip().lower() == "production"
    if is_production:
        secret_key = config.SECRET_KEY.strip()
        if secret_key == "CHANGE_ME" or len(secret_key) < 32:
            raise RuntimeError("SECRET_KEY must be at least 32 characters and must not be 'CHANGE_ME' when ENVIRONMENT=production.")

    enc_key = (config.PROVIDER_CREDENTIAL_ENCRYPTION_KEY or "").strip()
    if not enc_key:
        if not is_production:
            return
        raise RuntimeError(
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY is required in production."
        )

    try:
        Fernet(enc_key.encode("ascii"))
    except (TypeError, ValueError, UnicodeEncodeError):
        raise RuntimeError(
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY must be a valid Fernet key "
            "(URL-safe Base64 encoding of 32 bytes)."
        ) from None

    if is_production and "postgres:postgres@" in config.DATABASE_URL:
        raise RuntimeError(
            "Default DB password detected. Set a real password in production."
        )
