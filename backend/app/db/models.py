"""SQLAlchemy ORM models."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    BigInteger,
    Integer,
    Index,
    PrimaryKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    and_,
    column,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, foreign, mapped_column, relationship

from app.db.base import Base


def _uuid() -> str:
    return str(uuid.uuid4())


# JSONB on PostgreSQL (indexable, CR2-24), plain JSON elsewhere.
JsonType = JSON().with_variant(JSONB(), "postgresql")
JsonTypeNoneAsNull = JSON(none_as_null=True).with_variant(
    JSONB(none_as_null=True), "postgresql"
)


class User(Base):
    __tablename__ = "users"
    # BE-42: case-insensitive email uniqueness at the DB level
    # (migration b7e1c9a04d52); application normalization alone was
    # not a guarantee against direct/future writes.
    __table_args__ = (
        Index("ux_users_email_lower", func.lower(column("email")), unique=True),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    display_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    hashed_password: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    google_id: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True)
    # Email change stays pending until the new address confirms via link;
    # the current email remains the login/recovery address until then.
    pending_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    deactivated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    push_subscription: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)
    # Cumulative stored-bytes counter (H-04), reconciled against the
    # filesystem walk by maintenance; checked before runs start.
    storage_bytes_used: Mapped[int] = mapped_column(
        BigInteger, default=0, server_default="0", nullable=False
    )
    # Full account deletion is scheduled, then executed after the
    # retention window by maintenance (M-09).
    deletion_scheduled_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    sessions: Mapped[list["Session"]] = relationship(
        "Session", back_populates="user", cascade="all, delete-orphan"
    )
    analysis_runs: Mapped[list["AnalysisRun"]] = relationship(
        "AnalysisRun", back_populates="user", cascade="all, delete-orphan"
    )
    prediction_history: Mapped[list["PredictionHistoryOperation"]] = relationship(
        "PredictionHistoryOperation", back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User email={self.email!r}>"


class RefreshSession(Base):
    __tablename__ = "refresh_sessions"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=_uuid
    )
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    current_jti_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    refresh_request_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True
    )
    refresh_response_ciphertext: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )
    # BE-19: replay window for the ciphertext above (it contains a
    # live refresh token); cleared by maintenance once past.
    refresh_response_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    reused_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class GoogleOAuthState(Base):
    """One-time, short-lived state records used to reject OAuth callback replays."""

    __tablename__ = "google_oauth_states"

    state_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consumed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_google_oauth_states_expires_at", "expires_at"),
    )


class Session(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        # Required as the target of AnalysisRun's composite ownership FK.
        UniqueConstraint("id", "user_id", name="uq_sessions_id_user_id"),
        CheckConstraint(
            "(upload_idempotency_key IS NULL AND upload_request_hash IS NULL) "
            "OR (upload_idempotency_key IS NOT NULL AND upload_request_hash IS NOT NULL)",
            name="ck_sessions_upload_idempotency_pair",
        ),
        Index(
            "uq_sessions_user_upload_idempotency",
            "user_id",
            "upload_idempotency_key",
            unique=True,
        ),
        CheckConstraint(
            "modality IN ('tabular', 'image')", name="ck_sessions_modality"
        ),
        Index("ix_sessions_user_modality", "user_id", "modality"),
        # Candidate-scoped deletion cross-reference lookup (P-03).
        Index("ix_sessions_source_path", "source_path"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Explicit dataset modality so filtering never scans dataset_meta JSON.
    # Image datasets reuse this table (source_type='image_zip'); their
    # detail lives in dataset_meta["image"] (see schemas.image_classification).
    modality: Mapped[str] = mapped_column(
        String(20), default="tabular", server_default=text("'tabular'"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    target_column: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    task_type: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    dataset_meta: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    upload_idempotency_key: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    upload_request_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    archived_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    current_dataset_version_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("dataset_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    user: Mapped["User"] = relationship("User", back_populates="sessions")
    dataset_versions: Mapped[list["DatasetVersion"]] = relationship(
        "DatasetVersion",
        back_populates="session",
        cascade="all, delete-orphan",
        foreign_keys=lambda: [DatasetVersion.session_id],
    )
    messages: Mapped[list["Message"]] = relationship(
        "Message", back_populates="session", cascade="all, delete-orphan"
    )
    operations: Mapped[list["Operation"]] = relationship(
        "Operation", back_populates="session", cascade="all, delete-orphan"
    )
    artifacts: Mapped[list["Artifact"]] = relationship(
        "Artifact", back_populates="session", cascade="all, delete-orphan"
    )
    analysis_runs: Mapped[list["AnalysisRun"]] = relationship(
        "AnalysisRun",
        back_populates="session",
        cascade="all, delete-orphan",
        primaryjoin=lambda: and_(
            Session.id == foreign(AnalysisRun.session_id),
            Session.user_id == AnalysisRun.requested_by,
        ),
        foreign_keys=lambda: [AnalysisRun.session_id],
    )

    def __repr__(self) -> str:
        return f"<Session id={self.id} name={self.name!r} status={self.status}>"


class DatasetVersion(Base):
    """Immutable snapshot identity for a tabular or image dataset session."""

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint(
            "session_id", "version_number", name="uq_dataset_versions_session_number"
        ),
        UniqueConstraint(
            "id", "session_id", "user_id", name="uq_dataset_versions_id_session_user"
        ),
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name="fk_dataset_versions_owned_session",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "modality IN ('tabular', 'image')", name="ck_dataset_versions_modality"
        ),
        CheckConstraint(
            "version_number > 0", name="ck_dataset_versions_number_positive"
        ),
        Index("ix_dataset_versions_session_created", "session_id", "created_at"),
        Index("ix_dataset_versions_parent", "parent_version_id"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    parent_version_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("dataset_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    modality: Mapped[str] = mapped_column(String(20), nullable=False)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    metadata_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    session: Mapped["Session"] = relationship(
        "Session", back_populates="dataset_versions", foreign_keys=[session_id]
    )
    parent: Mapped[Optional["DatasetVersion"]] = relationship(
        "DatasetVersion", remote_side=[id]
    )


class DatasetImportJob(Base):
    """Durable asynchronous dataset import lifecycle (both modalities)."""

    __tablename__ = "dataset_import_jobs"
    __table_args__ = (
        UniqueConstraint("user_id", "idempotency_key", name="uq_dataset_import_jobs_user_key"),
        CheckConstraint("modality IN ('tabular', 'image')", name="ck_dataset_import_jobs_modality"),
        CheckConstraint(
            "status IN ('queued', 'running', 'cancelling', 'cancelled', 'failed', 'succeeded')",
            name="ck_dataset_import_jobs_status",
        ),
        CheckConstraint("progress_percent >= 0 AND progress_percent <= 100", name="ck_dataset_import_jobs_progress"),
        Index("ix_dataset_import_jobs_user_created", "user_id", "created_at"),
        Index("ix_dataset_import_jobs_status", "status"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    modality: Mapped[str] = mapped_column(String(20), nullable=False)
    source_kind: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="queued", nullable=False)
    progress_percent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    request_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    secret_ciphertext: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    secret_key_version: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    staged_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    session_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True
    )
    task_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    request_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_code: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class SessionRecentUsage(Base):
    """Owner-scoped usage and dismissal state for recent dataset suggestions."""

    __tablename__ = "session_recent_usage"
    __table_args__ = (
        PrimaryKeyConstraint(
            "user_id",
            "session_id",
            name="pk_session_recent_usage",
        ),
        ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
            name="fk_session_recent_usage_user",
        ),
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            ondelete="CASCADE",
            name="fk_session_recent_usage_owned_session",
        ),
        Index(
            "ix_session_recent_usage_owner_last_used",
            "user_id",
            "last_used_at",
            "session_id",
        ),
    )

    user_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    session_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    dismissed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class FeatureSelectionRecommendation(Base):
    """Durable, owner-scoped proposal and explicit approval lifecycle."""

    __tablename__ = "feature_selection_recommendations"
    __table_args__ = (
        # Target of the benchmark candidate composite adoption FK, so a
        # candidate can only link a recommendation of the same owner/session.
        UniqueConstraint(
            "id",
            "session_id",
            "user_id",
            name="uq_feature_selection_recommendations_id_session_user",
        ),
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name="fk_feature_selection_recommendations_owned_session",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "status IN ('pending', 'approved', 'reserved', 'rejected', 'expired', "
            "'stale', 'consumed')",
            name="ck_feature_selection_recommendations_status",
        ),
        # A reservation always names its run; only reserved/consumed rows may
        # hold the run link, so a released approval is free to be reserved
        # again. Consumed rows may lose the link if the run row is deleted.
        CheckConstraint(
            "(status = 'reserved' AND training_run_id IS NOT NULL) "
            "OR (status = 'consumed') "
            "OR (status NOT IN ('reserved', 'consumed') AND training_run_id IS NULL)",
            name="ck_feature_selection_recommendations_run_link",
        ),
        CheckConstraint(
            "(dataset_fingerprint_status = 'available' AND dataset_fingerprint_sha256 IS NOT NULL) "
            "OR (dataset_fingerprint_status = 'unavailable' AND dataset_fingerprint_sha256 IS NULL)",
            name="ck_feature_selection_recommendations_fingerprint",
        ),
        CheckConstraint(
            "dataset_fingerprint_status IN ('available', 'unavailable')",
            name="ck_feature_selection_recommendations_fingerprint_status",
        ),
        Index(
            "ix_feature_selection_recommendations_owner_session_status",
            "user_id",
            "session_id",
            "status",
        ),
        Index(
            "uq_feature_selection_recommendations_owner_idempotency",
            "user_id",
            "idempotency_key_hash",
            unique=True,
        ),
        Index("ix_feature_selection_recommendations_expires_at", "expires_at"),
        # One run can hold at most one recommendation reservation/consumption.
        Index(
            "uq_feature_selection_recommendations_training_run",
            "training_run_id",
            unique=True,
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    schema_version: Mapped[str] = mapped_column(
        String(100), default="melyron.feature_selection.recommendation.v2", nullable=False
    )
    request_mode: Mapped[str] = mapped_column(String(20), nullable=False)
    request_json: Mapped[dict] = mapped_column(JsonType, nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    context_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    proposed_configuration_json: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)
    policy_version: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    policy_rule_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    applicability_status: Mapped[str] = mapped_column(String(20), nullable=False)
    applicability_reason: Mapped[str] = mapped_column(Text, nullable=False)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False)
    decision_inputs_json: Mapped[dict] = mapped_column(JsonType, nullable=False)
    planned_fallback_chain_json: Mapped[list] = mapped_column(JsonType, nullable=False)
    estimated_transformed_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    dataset_fingerprint_algorithm: Mapped[str] = mapped_column(String(100), nullable=False)
    dataset_fingerprint_status: Mapped[str] = mapped_column(String(20), nullable=False)
    dataset_fingerprint_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    dataset_fingerprint_reason: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    dataset_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    idempotency_key_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    approved_by: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    rejected_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    rejected_by: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    expired_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    stale_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    stale_reason: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    consumed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # Reserved for a run before training; finally consumed only after the
    # training succeeds, or released back to approved on failure/cancel.
    reserved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    released_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    release_reason: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    reservation_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    training_run_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey(
            "analysis_runs.id",
            ondelete="SET NULL",
            name="fk_feature_selection_recommendations_training_run",
        ),
        nullable=True,
    )
    # Audit trail of the most recent reservation, kept after release.
    last_training_run_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey(
            "analysis_runs.id",
            ondelete="SET NULL",
            name="fk_feature_selection_recommendations_last_training_run",
        ),
        nullable=True,
    )


class FeatureSelectionBenchmark(Base):
    """Durable, owner-scoped Feature Selection benchmark run (P3).

    One row is one fair comparison: a server-added baseline candidate plus
    the requested selector configurations, all evaluated with the same
    model, preprocessing blueprint, CV folds (recorded seed), and scoring
    on the training partition only. The holdout partition is reserved and
    counted, never read by the benchmark engine. Results stay readable
    after the dataset changes, but the run then becomes ``stale`` and its
    candidates can no longer be adopted.
    """

    __tablename__ = "feature_selection_benchmarks"
    __table_args__ = (
        # Target of the candidate composite FK (benchmark + owner + session).
        UniqueConstraint(
            "id",
            "session_id",
            "user_id",
            name="uq_feature_selection_benchmarks_id_session_user",
        ),
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name="fk_feature_selection_benchmarks_owned_session",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "status IN ('queued', 'running', 'cancelling', 'completed', "
            "'partial_success', 'failed', 'cancelled', 'stale')",
            name="ck_feature_selection_benchmarks_status",
        ),
        CheckConstraint(
            "task_type IN ('classification', 'regression')",
            name="ck_feature_selection_benchmarks_task_type",
        ),
        CheckConstraint(
            "cv_folds BETWEEN 2 AND 5",
            name="ck_feature_selection_benchmarks_cv_folds",
        ),
        CheckConstraint(
            "(dataset_fingerprint_status = 'available' "
            "AND dataset_fingerprint_sha256 IS NOT NULL) "
            "OR (dataset_fingerprint_status = 'unavailable' "
            "AND dataset_fingerprint_sha256 IS NULL)",
            name="ck_feature_selection_benchmarks_fingerprint",
        ),
        CheckConstraint(
            "dataset_fingerprint_status IN ('available', 'unavailable')",
            name="ck_feature_selection_benchmarks_fingerprint_status",
        ),
        CheckConstraint(
            "progress_percent BETWEEN 0 AND 100",
            name="ck_feature_selection_benchmarks_progress",
        ),
        CheckConstraint(
            "total_units >= 0 AND completed_units >= 0 "
            "AND completed_units <= total_units",
            name="ck_feature_selection_benchmarks_units",
        ),
        CheckConstraint(
            "attempt_count >= 0",
            name="ck_feature_selection_benchmarks_attempt_count",
        ),
        Index(
            "ix_feature_selection_benchmarks_owner_session_status",
            "user_id",
            "session_id",
            "status",
        ),
        Index(
            "ix_feature_selection_benchmarks_owner_created",
            "user_id",
            "created_at",
        ),
        Index(
            "uq_feature_selection_benchmarks_owner_idempotency",
            "user_id",
            "idempotency_key_hash",
            unique=True,
        ),
        Index(
            "ix_feature_selection_benchmarks_status_heartbeat",
            "status",
            "heartbeat_at",
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="queued", nullable=False)
    schema_version: Mapped[str] = mapped_column(
        String(100), default="melyron.feature_selection.benchmark.v1", nullable=False
    )
    # The exact client request and the server-resolved comparison contract.
    request_json: Mapped[dict] = mapped_column(JsonType, nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    config_json: Mapped[dict] = mapped_column(JsonType, nullable=False)
    config_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    # SHA-256 over dataset fingerprint + config fingerprint + schema version.
    benchmark_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    target_column: Mapped[str] = mapped_column(String(255), nullable=False)
    task_type: Mapped[str] = mapped_column(String(20), nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    cv_folds: Mapped[int] = mapped_column(Integer, nullable=False)
    cv_scoring: Mapped[str] = mapped_column(String(50), nullable=False)
    random_state: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_fingerprint_algorithm: Mapped[str] = mapped_column(String(100), nullable=False)
    dataset_fingerprint_status: Mapped[str] = mapped_column(String(20), nullable=False)
    dataset_fingerprint_sha256: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True
    )
    dataset_fingerprint_reason: Mapped[Optional[str]] = mapped_column(
        String(200), nullable=True
    )
    dataset_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    training_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    holdout_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    feature_column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    estimated_transformed_width: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )
    idempotency_key_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    task_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    # DB execution lease: the attempt token fences every worker write, and
    # heartbeat_at lets a redelivered task reclaim a dead worker's run.
    lease_attempt_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    progress_percent: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    current_step: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    total_units: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    completed_units: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    error_code: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    cancel_requested_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    cancelled_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    stale_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    stale_reason: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    candidates: Mapped[list["FeatureSelectionBenchmarkCandidate"]] = relationship(
        "FeatureSelectionBenchmarkCandidate",
        back_populates="benchmark",
        cascade="all, delete-orphan",
        order_by="FeatureSelectionBenchmarkCandidate.position",
    )


class FeatureSelectionBenchmarkCandidate(Base):
    """One compared configuration: the baseline or one of the nine methods."""

    __tablename__ = "feature_selection_benchmark_candidates"
    __table_args__ = (
        UniqueConstraint(
            "id",
            "benchmark_id",
            name="uq_feature_selection_benchmark_candidates_id_benchmark",
        ),
        UniqueConstraint(
            "benchmark_id",
            "position",
            name="uq_feature_selection_benchmark_candidates_position",
        ),
        UniqueConstraint(
            "benchmark_id",
            "configuration_fingerprint",
            name="uq_feature_selection_benchmark_candidates_configuration",
        ),
        ForeignKeyConstraint(
            ["benchmark_id", "session_id", "user_id"],
            [
                "feature_selection_benchmarks.id",
                "feature_selection_benchmarks.session_id",
                "feature_selection_benchmarks.user_id",
            ],
            name="fk_feature_selection_benchmark_candidates_benchmark",
            ondelete="CASCADE",
        ),
        # Adoption link: only a recommendation of the same owner/session.
        ForeignKeyConstraint(
            ["recommendation_id", "session_id", "user_id"],
            [
                "feature_selection_recommendations.id",
                "feature_selection_recommendations.session_id",
                "feature_selection_recommendations.user_id",
            ],
            name="fk_feature_selection_benchmark_candidates_recommendation",
            # No SET NULL: it would null session_id/user_id too. A linked
            # recommendation is an audit record and is never deleted while
            # the candidate exists; session deletion cascades to both.
        ),
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_feature_selection_benchmark_candidates_status",
        ),
        CheckConstraint(
            "method IN ('baseline', 'variance_filter', 'correlation_filter', "
            "'mutual_information', 'univariate_test', 'chi2', 'extra_trees', "
            "'l1_model', 'rfe', 'sfs')",
            name="ck_feature_selection_benchmark_candidates_method",
        ),
        CheckConstraint(
            "(method = 'baseline' AND configuration_json IS NULL) "
            "OR (method <> 'baseline' AND configuration_json IS NOT NULL)",
            name="ck_feature_selection_benchmark_candidates_configuration",
        ),
        CheckConstraint(
            "position >= 0 AND adoption_attempts >= 0",
            name="ck_feature_selection_benchmark_candidates_counts",
        ),
        CheckConstraint(
            "rank IS NULL OR rank >= 1",
            name="ck_feature_selection_benchmark_candidates_rank",
        ),
        Index(
            "ix_feature_selection_benchmark_candidates_benchmark_status",
            "benchmark_id",
            "status",
        ),
        Index(
            "uq_feature_selection_benchmark_candidates_recommendation",
            "recommendation_id",
            unique=True,
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    benchmark_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    user_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    session_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    method: Mapped[str] = mapped_column(String(50), nullable=False)
    # none_as_null: the baseline check constraint tests SQL NULL, and a
    # JSON 'null' literal would not satisfy it.
    configuration_json: Mapped[Optional[dict]] = mapped_column(
        JsonTypeNoneAsNull, nullable=True
    )
    configuration_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="queued", nullable=False)
    # {"metric": {"mean": ..., "std": ..., "fold_values": [...]}} per metric.
    metrics_json: Mapped[Optional[dict]] = mapped_column(
        JsonTypeNoneAsNull, nullable=True
    )
    primary_metric_mean: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    primary_metric_std: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rank: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_best: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), nullable=False
    )
    selected_feature_count_mean: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    selected_feature_count_min: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )
    selected_feature_count_max: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )
    # Mean pairwise Jaccard + per-feature selection frequency across folds.
    stability_json: Mapped[Optional[dict]] = mapped_column(
        JsonTypeNoneAsNull, nullable=True
    )
    runtime_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recommendation_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), nullable=True
    )
    adoption_attempts: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    adopted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    benchmark: Mapped["FeatureSelectionBenchmark"] = relationship(
        "FeatureSelectionBenchmark", back_populates="candidates"
    )
    fold_results: Mapped[list["FeatureSelectionBenchmarkFoldResult"]] = relationship(
        "FeatureSelectionBenchmarkFoldResult",
        back_populates="candidate",
        cascade="all, delete-orphan",
        order_by="FeatureSelectionBenchmarkFoldResult.fold_index",
    )


class FeatureSelectionBenchmarkFoldResult(Base):
    """One candidate's result on one CV fold, with the fold's signature.

    ``fold_signature`` hashes the fold's train/validation row positions in
    the training partition, so identical signatures across candidates prove
    every candidate was scored on exactly the same folds.
    """

    __tablename__ = "feature_selection_benchmark_fold_results"
    __table_args__ = (
        UniqueConstraint(
            "candidate_id",
            "fold_index",
            name="uq_feature_selection_benchmark_fold_results_candidate_fold",
        ),
        ForeignKeyConstraint(
            ["candidate_id", "benchmark_id"],
            [
                "feature_selection_benchmark_candidates.id",
                "feature_selection_benchmark_candidates.benchmark_id",
            ],
            name="fk_feature_selection_benchmark_fold_results_candidate",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "status IN ('completed', 'failed', 'cancelled')",
            name="ck_feature_selection_benchmark_fold_results_status",
        ),
        CheckConstraint(
            "fold_index >= 1 AND train_row_count >= 0 "
            "AND validation_row_count >= 0 AND selected_feature_count >= 0",
            name="ck_feature_selection_benchmark_fold_results_counts",
        ),
        Index(
            "ix_feature_selection_benchmark_fold_results_benchmark",
            "benchmark_id",
            "fold_index",
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    candidate_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    benchmark_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    fold_index: Mapped[int] = mapped_column(Integer, nullable=False)
    fold_signature: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    train_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    validation_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    metrics_json: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)
    # Bounded list of selected feature names for this fold (transformed
    # names, or original source columns for SFS); the full count is kept
    # in selected_feature_count even when the list is truncated.
    selected_features_json: Mapped[list] = mapped_column(
        JSON, default=list, nullable=False
    )
    selected_feature_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    runtime_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    candidate: Mapped["FeatureSelectionBenchmarkCandidate"] = relationship(
        "FeatureSelectionBenchmarkCandidate", back_populates="fold_results"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tool_calls: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)
    tool_results: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    session: Mapped["Session"] = relationship("Session", back_populates="messages")


class Operation(Base):
    __tablename__ = "operations"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    op_type: Mapped[str] = mapped_column(String(50), nullable=False)
    details: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="applied", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    session: Mapped["Session"] = relationship("Session", back_populates="operations")


class Artifact(Base):
    __tablename__ = "artifacts"
    __table_args__ = (
        Index(
            "ix_artifacts_session_type_created",
            "session_id", "artifact_type", "created_at",
        ),
        Index("ix_artifacts_file_path", "file_path"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    artifact_type: Mapped[str] = mapped_column(String(50), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    meta: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    session: Mapped["Session"] = relationship("Session", back_populates="artifacts")


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    __table_args__ = (
        Index(
            "uq_analysis_runs_owner_idempotency",
            "requested_by",
            "idempotency_key",
            unique=True,
        ),
        # Supports the composite Experiment FK and enforces run/session pairing.
        UniqueConstraint("id", "session_id", name="uq_analysis_runs_id_session"),
        # A run can only target a session owned by the same user.
        ForeignKeyConstraint(
            ["session_id", "requested_by"],
            ["sessions.id", "sessions.user_id"],
            name="fk_analysis_runs_session_owner",
            ondelete="CASCADE",
        ),
        Index("ix_analysis_runs_requested_by_status", "requested_by", "status"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    # Ownership is enforced by the composite FK in __table_args__.
    session_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False, index=True)
    requested_by: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )

    # Runtime states are validated by the lifecycle service, not a narrow DB enum.
    status: Mapped[str] = mapped_column(String(50), default="queued", nullable=False, index=True)
    current_step: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    progress_percent: Mapped[int] = mapped_column(default=0, nullable=False)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user_response_json: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)

    task_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    dataset_version_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("dataset_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    config_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)

    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    session: Mapped["Session"] = relationship(
        "Session",
        back_populates="analysis_runs",
        primaryjoin=lambda: and_(
            Session.id == foreign(AnalysisRun.session_id),
            Session.user_id == AnalysisRun.requested_by,
        ),
        foreign_keys=lambda: [AnalysisRun.session_id],
    )
    user: Mapped["User"] = relationship(
        "User", back_populates="analysis_runs", foreign_keys=lambda: [AnalysisRun.requested_by]
    )
    events: Mapped[list["RunEvent"]] = relationship(
        "RunEvent", back_populates="run", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<AnalysisRun id={self.id} status={self.status}>"


class RunEvent(Base):
    __tablename__ = "run_events"
    __table_args__ = (
        Index("uq_run_events_run_sequence", "run_id", "sequence", unique=True),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # Sequence is assigned transactionally while holding the AnalysisRun row lock.
    sequence: Mapped[int] = mapped_column(default=0, server_default=text("0"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    step: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    progress_percent: Mapped[int] = mapped_column(default=0, nullable=False)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    payload: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    run: Mapped["AnalysisRun"] = relationship("AnalysisRun", back_populates="events")

    def __repr__(self) -> str:
        return f"<RunEvent id={self.id} type={self.event_type}>"


class Experiment(Base):
    __tablename__ = "experiments"
    __table_args__ = (
        Index("ix_experiments_run_id", "run_id"),
        Index("ix_experiments_session_id", "session_id"),
        Index(
            "ix_experiments_session_family",
            "session_id", "task_type", "target_column",
        ),
        # A model experiment cannot claim a session different from its run's session.
        ForeignKeyConstraint(
            ["run_id", "session_id"],
            ["analysis_runs.id", "analysis_runs.session_id"],
            name="fk_experiments_run_session_analysis_runs",
            ondelete="CASCADE",
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    dataset_version_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("dataset_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Explicit model-family identity (CR2-24); config_json keeps the
    # full recorded configuration. Backfilled by migration and set at
    # creation from config_json.
    task_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    target_column: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    config_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    run: Mapped["AnalysisRun"] = relationship(
        "AnalysisRun",
        primaryjoin=lambda: and_(
            AnalysisRun.id == foreign(Experiment.run_id),
            AnalysisRun.session_id == Experiment.session_id,
        ),
        foreign_keys=lambda: [Experiment.run_id],
    )
    session: Mapped["Session"] = relationship("Session")
    model_versions: Mapped[list["ModelVersion"]] = relationship(
        "ModelVersion", back_populates="experiment", cascade="all, delete-orphan"
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        Index("ix_model_versions_experiment_id", "experiment_id"),
        UniqueConstraint(
            "experiment_id", "version", name="uq_model_versions_experiment_version"
        ),
        CheckConstraint("version > 0", name="ck_model_versions_version_positive"),
        CheckConstraint(
            "lifecycle_status IN ('candidate', 'production', 'archived')",
            name="ck_model_versions_lifecycle_status",
        ),
        CheckConstraint(
            "modality IN ('tabular', 'image')", name="ck_model_versions_modality"
        ),
        Index("ix_model_versions_modality", "modality"),
        Index("ix_model_versions_artifact_uri", "artifact_uri"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    experiment_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False
    )
    version: Mapped[int] = mapped_column(default=1, nullable=False)
    # Explicit model modality; image detail lives in schema_json["image"].
    modality: Mapped[str] = mapped_column(
        String(20), default="tabular", server_default=text("'tabular'"), nullable=False
    )
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    artifact_uri: Mapped[str] = mapped_column(Text, nullable=False)
    schema_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    parameters_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    lifecycle_status: Mapped[str] = mapped_column(
        String(20), default="candidate", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    experiment: Mapped["Experiment"] = relationship("Experiment", back_populates="model_versions")


class PredictionHistoryOperation(Base):
    """A privacy-safe, user-owned Playground prediction operation snapshot."""

    __tablename__ = "prediction_history_operations"
    __table_args__ = (
        CheckConstraint(
            "operation_type IN ('single', 'comparison', 'batch')",
            name="ck_prediction_history_operation_type",
        ),
        CheckConstraint(
            "status IN ('success', 'partial', 'failed')",
            name="ck_prediction_history_status",
        ),
        CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name="ck_prediction_history_duration_nonnegative",
        ),
        Index(
            "ix_prediction_history_owner_created",
            "user_id",
            "created_at",
            "id",
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    operation_type: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    summary_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    user: Mapped["User"] = relationship("User", back_populates="prediction_history")
    models: Mapped[list["PredictionHistoryModelResult"]] = relationship(
        "PredictionHistoryModelResult",
        back_populates="operation",
        cascade="all, delete-orphan",
        order_by="PredictionHistoryModelResult.position",
    )


class PredictionHistoryModelResult(Base):
    """Model identity and result snapshot; deliberately independent of ModelVersion FK."""

    __tablename__ = "prediction_history_model_results"
    __table_args__ = (
        CheckConstraint(
            "status IN ('success', 'failed', 'cancelled')",
            name="ck_prediction_history_model_status",
        ),
        CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name="ck_prediction_history_model_duration_nonnegative",
        ),
        UniqueConstraint(
            "operation_id",
            "position",
            name="uq_prediction_history_model_position",
        ),
        Index(
            "ix_prediction_history_model_ref_operation",
            "model_version_ref",
            "operation_id",
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    operation_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("prediction_history_operations.id", ondelete="CASCADE"),
        nullable=False,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    # Keep the identifier as a historical snapshot. Deleting or archiving a model
    # must not delete its prediction history.
    model_version_ref: Mapped[str] = mapped_column(String(36), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    result_json: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    operation: Mapped["PredictionHistoryOperation"] = relationship(
        "PredictionHistoryOperation", back_populates="models"
    )


class AnalysisPlan(Base):
    __tablename__ = "analysis_plans"
    __table_args__ = (
        Index("ix_analysis_plans_run_id", "run_id"),
        UniqueConstraint("run_id", "version", name="uq_analysis_plans_run_version"),
        CheckConstraint("version > 0", name="ck_analysis_plans_version_positive"),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_analysis_plans_confidence_range",
        ),
        CheckConstraint(
            "approval_status IN ('pending', 'approved', 'rejected')",
            name="ck_analysis_plans_approval_status",
        ),
        Index("ix_analysis_plans_approved_by", "approved_by"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False
    )
    version: Mapped[int] = mapped_column(default=1, nullable=False)
    plan_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    confidence: Mapped[float] = mapped_column(default=1.0, nullable=False)
    approval_status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    approved_by: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    run: Mapped["AnalysisRun"] = relationship("AnalysisRun")


class DatasetSource(Base):
    __tablename__ = "dataset_sources"
    __table_args__ = (Index("ix_dataset_sources_session_id", "session_id"),)

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    source_id: Mapped[str] = mapped_column(String(255), nullable=False)
    revision: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    license: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    checksum: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    download_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    session: Mapped["Session"] = relationship("Session")


def _unknown_provider_capabilities() -> dict[str, str]:
    return {
        "chat_completion": "unknown",
        "tool_calling": "unknown",
        "structured_output": "unknown",
        "json_schema": "unknown",
        "streaming": "unknown",
    }


class AIProviderProfile(Base):
    __tablename__ = "ai_provider_profiles"
    __table_args__ = (
        UniqueConstraint("id", "user_id", name="uq_ai_provider_profiles_id_user"),
        Index("ix_ai_provider_profiles_user_updated", "user_id", "updated_at"),
        CheckConstraint(
            "(credential_ciphertext IS NULL AND credential_key_version IS NULL) OR "
            "(credential_ciphertext IS NOT NULL AND credential_key_version IS NOT NULL)",
            name="ck_ai_provider_profiles_credential_key_pair",
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    provider_id: Mapped[str] = mapped_column(String(50), nullable=False)
    model_identifier: Mapped[str] = mapped_column(String(255), nullable=False)
    endpoint_url: Mapped[Optional[str]] = mapped_column(String(2048), nullable=True)
    configuration_json: Mapped[dict] = mapped_column(JsonType, default=dict, nullable=False)
    credential_ciphertext: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    credential_key_version: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    capability_status_json: Mapped[dict] = mapped_column(
        JSON, default=_unknown_provider_capabilities, nullable=False
    )
    connection_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    connection_error_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    last_connection_checked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    @property
    def credential_configured(self) -> bool:
        return bool(self.credential_ciphertext and self.credential_key_version)

    def __repr__(self) -> str:
        return f"<AIProviderProfile id={self.id!r} provider={self.provider_id!r}>"


class UserAgentProviderAssignment(Base):
    __tablename__ = "user_agent_provider_assignments"
    __table_args__ = (
        CheckConstraint(
            "agent_role IN ('pipeline_agent', 'report_agent')",
            name="ck_user_agent_provider_assignments_role",
        ),
        UniqueConstraint(
            "user_id", "agent_role", name="uq_user_agent_provider_assignments_user_role"
        ),
        ForeignKeyConstraint(
            ["profile_id", "user_id"],
            ["ai_provider_profiles.id", "ai_provider_profiles.user_id"],
            name="fk_user_agent_provider_assignments_owned_profile",
            ondelete="CASCADE",
        ),
        Index("ix_user_agent_provider_assignments_profile", "profile_id"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    profile_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    agent_role: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class NotebookProviderConnection(Base):
    """One user's linked notebook provider account (Google Drive or Kaggle).

    The provider secret (Google refresh token or Kaggle API token) is only
    ever stored Fernet-encrypted; ``account_hint`` is a display-safe label
    (Google account email/name or Kaggle username), never a credential.
    """

    __tablename__ = "notebook_provider_connections"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "provider",
            name="uq_notebook_provider_connections_user_provider",
        ),
        CheckConstraint(
            "provider IN ('google_drive', 'kaggle')",
            name="ck_notebook_provider_connections_provider",
        ),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    provider: Mapped[str] = mapped_column(String(20), nullable=False)
    secret_ciphertext: Mapped[str] = mapped_column(Text, nullable=False)
    secret_key_version: Mapped[str] = mapped_column(String(16), nullable=False)
    account_hint: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    scopes: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<NotebookProviderConnection provider={self.provider!r}>"


class NotebookHandoffRecord(Base):
    """External notebook created for one run, for idempotent re-opening.

    Re-opening the same run updates/reuses this external file or kernel
    instead of creating duplicates in the user's provider account.
    """

    __tablename__ = "notebook_handoff_records"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "run_id",
            "provider",
            name="uq_notebook_handoff_records_user_run_provider",
        ),
        CheckConstraint(
            "provider IN ('colab', 'kaggle')",
            name="ck_notebook_handoff_records_provider",
        ),
        Index("ix_notebook_handoff_records_run_id", "run_id"),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    provider: Mapped[str] = mapped_column(String(20), nullable=False)
    external_id: Mapped[str] = mapped_column(String(512), nullable=False)
    external_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<NotebookHandoffRecord provider={self.provider!r}>"


class NotebookOAuthState(Base):
    """One-time, expiring Google Drive OAuth state bound to one user.

    Only the SHA-256 hash of the state value is stored; the PKCE code
    verifier is Fernet-encrypted at rest like provider secrets.
    """

    __tablename__ = "notebook_oauth_states"
    __table_args__ = (
        Index("ix_notebook_oauth_states_expires_at", "expires_at"),
        Index("ix_notebook_oauth_states_user_id", "user_id"),
    )

    state_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    code_verifier_ciphertext: Mapped[str] = mapped_column(Text, nullable=False)
    code_verifier_key_version: Mapped[str] = mapped_column(String(16), nullable=False)
    # Validated relative frontend path to return to after the callback.
    return_to: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consumed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class OneTimeToken(Base):
    """Consumed email-token jtis; a link works exactly once (M-01)."""

    __tablename__ = "one_time_tokens"
    __table_args__ = (Index("ix_one_time_tokens_expires_at", "expires_at"),)

    jti_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    consumed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class EmailOutbox(Base):
    """Transactional email outbox (M-01).

    The request handler only inserts a row (payload encrypted at
    rest); a Celery task / maintenance pass delivers with retries,
    so a slow mail provider never blocks a request thread and a
    failed send is retried instead of silently swallowed.
    """

    __tablename__ = "email_outbox"
    __table_args__ = (
        Index("ix_email_outbox_status_next", "status", "next_attempt_at"),
    )

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=_uuid
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    recipient: Mapped[str] = mapped_column(String(255), nullable=False)
    payload_ciphertext: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), default="pending", server_default="pending", nullable=False
    )
    attempts: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    next_attempt_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    sent_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class AuditLog(Base):
    """Security audit trail (M-06): auth, deletion, credential events.

    Stores ids and event names only — never emails, tokens or secrets.
    """

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_created_at", "created_at"),
        Index("ix_audit_logs_actor", "actor_user_id"),
    )

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=_uuid
    )
    actor_user_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), nullable=True
    )
    event: Mapped[str] = mapped_column(String(64), nullable=False)
    target: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    detail_json: Mapped[Optional[dict]] = mapped_column(JsonType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
