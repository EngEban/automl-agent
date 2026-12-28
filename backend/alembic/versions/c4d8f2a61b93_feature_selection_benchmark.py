"""Feature Selection benchmark backend tables (P3).

Adds ``feature_selection_benchmarks`` (one fair comparison run),
``feature_selection_benchmark_candidates`` (baseline + requested selector
configurations), and ``feature_selection_benchmark_fold_results`` (per-fold
metrics/selection/runtime with a fold signature proving identical folds).

Ownership is enforced structurally: a benchmark references its session via
the composite ``(session_id, user_id)`` FK, a candidate references its
benchmark via ``(benchmark_id, session_id, user_id)``, a fold result
references its candidate via ``(candidate_id, benchmark_id)``, and an
adopted candidate references its P2 recommendation via
``(recommendation_id, session_id, user_id)`` — which needs the new unique
constraint on ``feature_selection_recommendations`` as its target.

Downgrade drops the three new tables (benchmark history is removed; no
other table references them) and the recommendation unique constraint.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c4d8f2a61b93"
down_revision: Union[str, None] = "b7c2e91a4f08"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("feature_selection_recommendations") as batch:
        batch.create_unique_constraint(
            "uq_feature_selection_recommendations_id_session_user",
            ["id", "session_id", "user_id"],
        )

    op.create_table(
        "feature_selection_benchmarks",
        sa.Column("id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="queued", nullable=False),
        sa.Column(
            "schema_version",
            sa.String(length=100),
            server_default="melyron.feature_selection.benchmark.v1",
            nullable=False,
        ),
        sa.Column("request_json", sa.JSON(), nullable=False),
        sa.Column("request_digest", sa.String(length=64), nullable=False),
        sa.Column("config_json", sa.JSON(), nullable=False),
        sa.Column("config_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("benchmark_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("target_column", sa.String(length=255), nullable=False),
        sa.Column("task_type", sa.String(length=20), nullable=False),
        sa.Column("model_name", sa.String(length=255), nullable=False),
        sa.Column("cv_folds", sa.Integer(), nullable=False),
        sa.Column("cv_scoring", sa.String(length=50), nullable=False),
        sa.Column("random_state", sa.Integer(), nullable=False),
        sa.Column("dataset_fingerprint_algorithm", sa.String(length=100), nullable=False),
        sa.Column("dataset_fingerprint_status", sa.String(length=20), nullable=False),
        sa.Column("dataset_fingerprint_sha256", sa.String(length=64), nullable=True),
        sa.Column("dataset_fingerprint_reason", sa.String(length=200), nullable=True),
        sa.Column("dataset_row_count", sa.Integer(), nullable=False),
        sa.Column("dataset_column_count", sa.Integer(), nullable=False),
        sa.Column("training_row_count", sa.Integer(), nullable=False),
        sa.Column("holdout_row_count", sa.Integer(), nullable=False),
        sa.Column("feature_column_count", sa.Integer(), nullable=False),
        sa.Column("estimated_transformed_width", sa.Integer(), nullable=True),
        sa.Column("idempotency_key_hash", sa.String(length=64), nullable=True),
        sa.Column("task_id", sa.String(length=255), nullable=True),
        sa.Column("lease_attempt_id", sa.String(length=64), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("progress_percent", sa.Integer(), server_default="0", nullable=False),
        sa.Column("current_step", sa.String(length=100), nullable=True),
        sa.Column("total_units", sa.Integer(), server_default="0", nullable=False),
        sa.Column("completed_units", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stale_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stale_reason", sa.String(length=100), nullable=True),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'cancelling', 'completed', "
            "'partial_success', 'failed', 'cancelled', 'stale')",
            name="ck_feature_selection_benchmarks_status",
        ),
        sa.CheckConstraint(
            "task_type IN ('classification', 'regression')",
            name="ck_feature_selection_benchmarks_task_type",
        ),
        sa.CheckConstraint(
            "cv_folds BETWEEN 2 AND 5",
            name="ck_feature_selection_benchmarks_cv_folds",
        ),
        sa.CheckConstraint(
            "(dataset_fingerprint_status = 'available' "
            "AND dataset_fingerprint_sha256 IS NOT NULL) "
            "OR (dataset_fingerprint_status = 'unavailable' "
            "AND dataset_fingerprint_sha256 IS NULL)",
            name="ck_feature_selection_benchmarks_fingerprint",
        ),
        sa.CheckConstraint(
            "dataset_fingerprint_status IN ('available', 'unavailable')",
            name="ck_feature_selection_benchmarks_fingerprint_status",
        ),
        sa.CheckConstraint(
            "progress_percent BETWEEN 0 AND 100",
            name="ck_feature_selection_benchmarks_progress",
        ),
        sa.CheckConstraint(
            "total_units >= 0 AND completed_units >= 0 "
            "AND completed_units <= total_units",
            name="ck_feature_selection_benchmarks_units",
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name="ck_feature_selection_benchmarks_attempt_count",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name="fk_feature_selection_benchmarks_owned_session",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "id", "session_id", "user_id",
            name="uq_feature_selection_benchmarks_id_session_user",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_feature_selection_benchmarks_owner_session_status",
        "feature_selection_benchmarks",
        ["user_id", "session_id", "status"],
    )
    op.create_index(
        "ix_feature_selection_benchmarks_owner_created",
        "feature_selection_benchmarks",
        ["user_id", "created_at"],
    )
    op.create_index(
        "uq_feature_selection_benchmarks_owner_idempotency",
        "feature_selection_benchmarks",
        ["user_id", "idempotency_key_hash"],
        unique=True,
    )
    op.create_index(
        "ix_feature_selection_benchmarks_status_heartbeat",
        "feature_selection_benchmarks",
        ["status", "heartbeat_at"],
    )

    op.create_table(
        "feature_selection_benchmark_candidates",
        sa.Column("id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("benchmark_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("method", sa.String(length=50), nullable=False),
        sa.Column("configuration_json", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("configuration_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="queued", nullable=False),
        sa.Column("metrics_json", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("primary_metric_mean", sa.Float(), nullable=True),
        sa.Column("primary_metric_std", sa.Float(), nullable=True),
        sa.Column("rank", sa.Integer(), nullable=True),
        sa.Column(
            "is_best", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("selected_feature_count_mean", sa.Float(), nullable=True),
        sa.Column("selected_feature_count_min", sa.Integer(), nullable=True),
        sa.Column("selected_feature_count_max", sa.Integer(), nullable=True),
        sa.Column("stability_json", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("runtime_seconds", sa.Float(), nullable=True),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("recommendation_id", sa.Uuid(as_uuid=False), nullable=True),
        sa.Column("adoption_attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("adopted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_feature_selection_benchmark_candidates_status",
        ),
        sa.CheckConstraint(
            "method IN ('baseline', 'variance_filter', 'correlation_filter', "
            "'mutual_information', 'univariate_test', 'chi2', 'extra_trees', "
            "'l1_model', 'rfe', 'sfs')",
            name="ck_feature_selection_benchmark_candidates_method",
        ),
        sa.CheckConstraint(
            "(method = 'baseline' AND configuration_json IS NULL) "
            "OR (method <> 'baseline' AND configuration_json IS NOT NULL)",
            name="ck_feature_selection_benchmark_candidates_configuration",
        ),
        sa.CheckConstraint(
            "position >= 0 AND adoption_attempts >= 0",
            name="ck_feature_selection_benchmark_candidates_counts",
        ),
        sa.CheckConstraint(
            "rank IS NULL OR rank >= 1",
            name="ck_feature_selection_benchmark_candidates_rank",
        ),
        sa.ForeignKeyConstraint(
            ["benchmark_id", "session_id", "user_id"],
            [
                "feature_selection_benchmarks.id",
                "feature_selection_benchmarks.session_id",
                "feature_selection_benchmarks.user_id",
            ],
            name="fk_feature_selection_benchmark_candidates_benchmark",
            ondelete="CASCADE",
        ),
        # No SET NULL: it would null session_id/user_id too. A linked
        # recommendation is an audit record; session deletion cascades
        # to both tables.
        sa.ForeignKeyConstraint(
            ["recommendation_id", "session_id", "user_id"],
            [
                "feature_selection_recommendations.id",
                "feature_selection_recommendations.session_id",
                "feature_selection_recommendations.user_id",
            ],
            name="fk_feature_selection_benchmark_candidates_recommendation",
        ),
        sa.UniqueConstraint(
            "id", "benchmark_id",
            name="uq_feature_selection_benchmark_candidates_id_benchmark",
        ),
        sa.UniqueConstraint(
            "benchmark_id", "position",
            name="uq_feature_selection_benchmark_candidates_position",
        ),
        sa.UniqueConstraint(
            "benchmark_id", "configuration_fingerprint",
            name="uq_feature_selection_benchmark_candidates_configuration",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_feature_selection_benchmark_candidates_benchmark_status",
        "feature_selection_benchmark_candidates",
        ["benchmark_id", "status"],
    )
    op.create_index(
        "uq_feature_selection_benchmark_candidates_recommendation",
        "feature_selection_benchmark_candidates",
        ["recommendation_id"],
        unique=True,
    )

    op.create_table(
        "feature_selection_benchmark_fold_results",
        sa.Column("id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("candidate_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("benchmark_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("fold_index", sa.Integer(), nullable=False),
        sa.Column("fold_signature", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("train_row_count", sa.Integer(), nullable=False),
        sa.Column("validation_row_count", sa.Integer(), nullable=False),
        sa.Column("metrics_json", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("selected_features_json", sa.JSON(), nullable=False),
        sa.Column(
            "selected_feature_count", sa.Integer(), server_default="0", nullable=False
        ),
        sa.Column("runtime_seconds", sa.Float(), nullable=True),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('completed', 'failed', 'cancelled')",
            name="ck_feature_selection_benchmark_fold_results_status",
        ),
        sa.CheckConstraint(
            "fold_index >= 1 AND train_row_count >= 0 "
            "AND validation_row_count >= 0 AND selected_feature_count >= 0",
            name="ck_feature_selection_benchmark_fold_results_counts",
        ),
        sa.ForeignKeyConstraint(
            ["candidate_id", "benchmark_id"],
            [
                "feature_selection_benchmark_candidates.id",
                "feature_selection_benchmark_candidates.benchmark_id",
            ],
            name="fk_feature_selection_benchmark_fold_results_candidate",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "candidate_id", "fold_index",
            name="uq_feature_selection_benchmark_fold_results_candidate_fold",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_feature_selection_benchmark_fold_results_benchmark",
        "feature_selection_benchmark_fold_results",
        ["benchmark_id", "fold_index"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_feature_selection_benchmark_fold_results_benchmark",
        table_name="feature_selection_benchmark_fold_results",
    )
    op.drop_table("feature_selection_benchmark_fold_results")
    op.drop_index(
        "uq_feature_selection_benchmark_candidates_recommendation",
        table_name="feature_selection_benchmark_candidates",
    )
    op.drop_index(
        "ix_feature_selection_benchmark_candidates_benchmark_status",
        table_name="feature_selection_benchmark_candidates",
    )
    op.drop_table("feature_selection_benchmark_candidates")
    op.drop_index(
        "ix_feature_selection_benchmarks_status_heartbeat",
        table_name="feature_selection_benchmarks",
    )
    op.drop_index(
        "uq_feature_selection_benchmarks_owner_idempotency",
        table_name="feature_selection_benchmarks",
    )
    op.drop_index(
        "ix_feature_selection_benchmarks_owner_created",
        table_name="feature_selection_benchmarks",
    )
    op.drop_index(
        "ix_feature_selection_benchmarks_owner_session_status",
        table_name="feature_selection_benchmarks",
    )
    op.drop_table("feature_selection_benchmarks")
    with op.batch_alter_table("feature_selection_recommendations") as batch:
        batch.drop_constraint(
            "uq_feature_selection_recommendations_id_session_user",
            type_="unique",
        )
