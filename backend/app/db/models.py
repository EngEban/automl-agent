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
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    Index,
    PrimaryKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    and_,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, foreign, mapped_column, relationship

from app.db.base import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    google_id: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    deactivated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    push_subscription: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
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
        Index("uq_sessions_upload_idempotency_key", "upload_idempotency_key", unique=True),
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    target_column: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    task_type: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    dataset_meta: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    upload_idempotency_key: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    upload_request_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    archived_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    user: Mapped["User"] = relationship("User", back_populates="sessions")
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
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name="fk_feature_selection_recommendations_owned_session",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'expired', 'stale', 'consumed')",
            name="ck_feature_selection_recommendations_status",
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
    request_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    context_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    proposed_configuration_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    policy_version: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    policy_rule_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    applicability_status: Mapped[str] = mapped_column(String(20), nullable=False)
    applicability_reason: Mapped[str] = mapped_column(Text, nullable=False)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False)
    decision_inputs_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    planned_fallback_chain_json: Mapped[list] = mapped_column(JSON, nullable=False)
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
    training_run_id: Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), nullable=True
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tool_calls: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    tool_results: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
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
    details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="applied", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    session: Mapped["Session"] = relationship("Session", back_populates="operations")


class Artifact(Base):
    __tablename__ = "artifacts"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    artifact_type: Mapped[str] = mapped_column(String(50), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    meta: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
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
    user_response_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    task_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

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
    payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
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
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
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
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    experiment_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False
    )
    version: Mapped[int] = mapped_column(default=1, nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    artifact_uri: Mapped[str] = mapped_column(Text, nullable=False)
    schema_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    parameters_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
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
    summary_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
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
    result_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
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
    plan_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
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
    configuration_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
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
