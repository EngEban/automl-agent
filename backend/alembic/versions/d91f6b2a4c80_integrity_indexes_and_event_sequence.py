"""Add relational integrity and registry constraints.

RunEvent sequencing remains transactional in the application: callers lock
the AnalysisRun row and allocate MAX(sequence) + 1 inside that transaction.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d91f6b2a4c80"
down_revision: Union[str, None] = "2faf244c409a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()

    def stop_if_rows(query: str, label: str) -> None:
        rows = bind.execute(sa.text(query)).fetchall()
        if rows:
            rendered = ", ".join(str(dict(row._mapping)) for row in rows[:50])
            suffix = " (showing first 50)" if len(rows) > 50 else ""
            raise RuntimeError(
                f"Migration d91f6b2a4c80 blocked: {label}{suffix}: {rendered}"
            )

    stop_if_rows(
        """
        SELECT runs.id, runs.session_id, runs.requested_by, sessions.user_id
        FROM analysis_runs runs
        JOIN sessions ON sessions.id = runs.session_id
        WHERE runs.requested_by <> sessions.user_id
        """,
        "AnalysisRun rows owned by a user different from their Session",
    )
    stop_if_rows(
        """
        SELECT experiments.id, experiments.run_id,
               experiments.session_id AS experiment_session_id,
               runs.session_id AS run_session_id
        FROM experiments
        JOIN analysis_runs runs ON runs.id = experiments.run_id
        WHERE experiments.session_id <> runs.session_id
        """,
        "Experiment rows assigned to a different Session than their AnalysisRun",
    )
    stop_if_rows(
        """
        SELECT run_id, version, COUNT(*) AS duplicate_count
        FROM analysis_plans
        GROUP BY run_id, version
        HAVING COUNT(*) > 1
        """,
        "duplicate AnalysisPlan (run_id, version) rows",
    )
    stop_if_rows(
        """
        SELECT experiment_id, version, COUNT(*) AS duplicate_count
        FROM model_versions
        GROUP BY experiment_id, version
        HAVING COUNT(*) > 1
        """,
        "duplicate ModelVersion (experiment_id, version) rows",
    )
    stop_if_rows(
        """
        SELECT id, run_id, confidence
        FROM analysis_plans
        WHERE confidence < 0 OR confidence > 1
        """,
        "AnalysisPlan confidence values outside [0, 1]",
    )
    stop_if_rows(
        """
        SELECT id, run_id, version
        FROM analysis_plans
        WHERE version <= 0
        """,
        "non-positive AnalysisPlan version numbers",
    )
    stop_if_rows(
        """
        SELECT id, run_id, approval_status
        FROM analysis_plans
        WHERE approval_status NOT IN ('pending', 'approved', 'rejected')
        """,
        "unsupported AnalysisPlan approval_status values",
    )
    stop_if_rows(
        """
        SELECT id, experiment_id, lifecycle_status
        FROM model_versions
        WHERE lifecycle_status NOT IN ('candidate', 'production', 'archived')
        """,
        "unsupported ModelVersion lifecycle_status values",
    )
    stop_if_rows(
        """
        SELECT id, experiment_id, version
        FROM model_versions
        WHERE version <= 0
        """,
        "non-positive ModelVersion numbers",
    )
    stop_if_rows(
        """
        SELECT id, provider_id
        FROM ai_provider_profiles
        WHERE (credential_ciphertext IS NULL) <> (credential_key_version IS NULL)
        """,
        "AIProviderProfile credential/key pairs that are incomplete",
    )
    stop_if_rows(
        """
        SELECT plans.id, plans.approved_by
        FROM analysis_plans plans
        LEFT JOIN users ON users.id = plans.approved_by
        WHERE plans.approved_by IS NOT NULL AND users.id IS NULL
        """,
        "AnalysisPlan approved_by references missing users",
    )

    op.create_unique_constraint(
        "uq_sessions_id_user_id",
        "sessions",
        ["id", "user_id"],
    )
    op.drop_constraint(
        "fk_analysis_runs_session_id_sessions",
        "analysis_runs",
        type_="foreignkey",
    )
    op.create_foreign_key(
        "fk_analysis_runs_session_owner",
        "analysis_runs",
        "sessions",
        ["session_id", "requested_by"],
        ["id", "user_id"],
        ondelete="CASCADE",
    )

    op.create_unique_constraint(
        "uq_analysis_runs_id_session",
        "analysis_runs",
        ["id", "session_id"],
    )
    op.drop_constraint(
        "experiments_run_id_fkey",
        "experiments",
        type_="foreignkey",
    )
    op.create_foreign_key(
        "fk_experiments_run_session_analysis_runs",
        "experiments",
        "analysis_runs",
        ["run_id", "session_id"],
        ["id", "session_id"],
        ondelete="CASCADE",
    )
    op.create_index("ix_experiments_run_id", "experiments", ["run_id"], unique=False)
    op.create_index("ix_experiments_session_id", "experiments", ["session_id"], unique=False)
    op.create_index(
        "ix_model_versions_experiment_id",
        "model_versions",
        ["experiment_id"],
        unique=False,
    )

    op.create_unique_constraint(
        "uq_analysis_plans_run_version",
        "analysis_plans",
        ["run_id", "version"],
    )
    op.create_index(
        "ix_analysis_plans_run_id",
        "analysis_plans",
        ["run_id"],
        unique=False,
    )
    op.create_check_constraint(
        "ck_analysis_plans_version_positive",
        "analysis_plans",
        "version > 0",
    )
    op.create_check_constraint(
        "ck_analysis_plans_confidence_range",
        "analysis_plans",
        "confidence >= 0 AND confidence <= 1",
    )
    op.create_check_constraint(
        "ck_analysis_plans_approval_status",
        "analysis_plans",
        "approval_status IN ('pending', 'approved', 'rejected')",
    )
    op.create_foreign_key(
        "fk_analysis_plans_approved_by_users",
        "analysis_plans",
        "users",
        ["approved_by"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_analysis_plans_approved_by",
        "analysis_plans",
        ["approved_by"],
        unique=False,
    )

    op.create_unique_constraint(
        "uq_model_versions_experiment_version",
        "model_versions",
        ["experiment_id", "version"],
    )
    op.create_check_constraint(
        "ck_model_versions_version_positive",
        "model_versions",
        "version > 0",
    )
    op.create_check_constraint(
        "ck_model_versions_lifecycle_status",
        "model_versions",
        "lifecycle_status IN ('candidate', 'production', 'archived')",
    )
    op.create_index(
        "ix_dataset_sources_session_id",
        "dataset_sources",
        ["session_id"],
        unique=False,
    )

    op.create_check_constraint(
        "ck_ai_provider_profiles_credential_key_pair",
        "ai_provider_profiles",
        "(credential_ciphertext IS NULL AND credential_key_version IS NULL) OR "
        "(credential_ciphertext IS NOT NULL AND credential_key_version IS NOT NULL)",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_ai_provider_profiles_credential_key_pair",
        "ai_provider_profiles",
        type_="check",
    )
    op.drop_index("ix_dataset_sources_session_id", table_name="dataset_sources")

    op.drop_constraint(
        "ck_model_versions_lifecycle_status", "model_versions", type_="check"
    )
    op.drop_constraint(
        "ck_model_versions_version_positive", "model_versions", type_="check"
    )
    op.drop_constraint(
        "uq_model_versions_experiment_version", "model_versions", type_="unique"
    )
    op.drop_index("ix_model_versions_experiment_id", table_name="model_versions")

    op.drop_index("ix_analysis_plans_approved_by", table_name="analysis_plans")
    op.drop_constraint(
        "fk_analysis_plans_approved_by_users", "analysis_plans", type_="foreignkey"
    )
    op.drop_constraint(
        "ck_analysis_plans_approval_status", "analysis_plans", type_="check"
    )
    op.drop_constraint(
        "ck_analysis_plans_confidence_range", "analysis_plans", type_="check"
    )
    op.drop_constraint(
        "ck_analysis_plans_version_positive", "analysis_plans", type_="check"
    )
    op.drop_index("ix_analysis_plans_run_id", table_name="analysis_plans")
    op.drop_constraint(
        "uq_analysis_plans_run_version", "analysis_plans", type_="unique"
    )

    op.drop_index("ix_experiments_session_id", table_name="experiments")
    op.drop_index("ix_experiments_run_id", table_name="experiments")
    op.drop_constraint(
        "fk_experiments_run_session_analysis_runs",
        "experiments",
        type_="foreignkey",
    )
    op.create_foreign_key(
        "experiments_run_id_fkey",
        "experiments",
        "analysis_runs",
        ["run_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.drop_constraint(
        "uq_analysis_runs_id_session", "analysis_runs", type_="unique"
    )

    op.drop_constraint(
        "fk_analysis_runs_session_owner", "analysis_runs", type_="foreignkey"
    )
    op.create_foreign_key(
        "fk_analysis_runs_session_id_sessions",
        "analysis_runs",
        "sessions",
        ["session_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.drop_constraint("uq_sessions_id_user_id", "sessions", type_="unique")
