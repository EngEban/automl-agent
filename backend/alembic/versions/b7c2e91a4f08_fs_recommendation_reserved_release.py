"""Reserved/release lifecycle and training-run FK for FS recommendations.

P2 hardening of ``feature_selection_recommendations``:

- New ``reserved`` status: an approval is reserved for a run before training
  and only finally ``consumed`` after training succeeds; on failure or
  cancellation it is released back to ``approved``.
- ``training_run_id`` becomes a real foreign key to ``analysis_runs`` with a
  unique index (one recommendation per run), plus reservation audit columns.

Existing-data safety (conservative cleanup, no row is deleted and no approval
state is invented):

- ``training_run_id`` values that do not reference an existing run (orphans,
  possible because the column previously had no FK) are cleared. A consumed
  row stays consumed with its ``consumed_at`` history; only the dangling
  link is dropped.
- If several rows reference the same run (previously possible without a
  unique constraint), the earliest consumed row keeps the link and the rest
  have it cleared, again preserving their lifecycle status and timestamps.
- A run link on a non-consumed row is cleared: under the old lifecycle only
  consumption set it, so any other link is inconsistent residue.

Downgrade returns ``reserved`` rows to ``approved`` and clears their run
link (the old schema cannot represent a reservation), then drops the new
columns, constraints, and index. Consumed rows keep their run link, which
the old schema already stored as a plain UUID.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b7c2e91a4f08"
down_revision: Union[str, None] = "e3f6a8c1d204"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLE = "feature_selection_recommendations"


def upgrade() -> None:
    op.add_column(_TABLE, sa.Column("reserved_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(_TABLE, sa.Column("released_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(_TABLE, sa.Column("release_reason", sa.String(length=100), nullable=True))
    op.add_column(
        _TABLE,
        sa.Column("reservation_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        _TABLE,
        sa.Column("last_training_run_id", sa.Uuid(as_uuid=False), nullable=True),
    )

    # Conservative cleanup before constraints (see module docstring).
    op.execute(
        f"UPDATE {_TABLE} SET training_run_id = NULL "
        "WHERE training_run_id IS NOT NULL AND status <> 'consumed'"
    )
    op.execute(
        f"UPDATE {_TABLE} SET training_run_id = NULL "
        "WHERE training_run_id IS NOT NULL "
        "AND training_run_id NOT IN (SELECT id FROM analysis_runs)"
    )
    op.execute(
        f"UPDATE {_TABLE} SET training_run_id = NULL "
        "WHERE training_run_id IS NOT NULL AND EXISTS ("
        f"  SELECT 1 FROM {_TABLE} AS other "
        f"  WHERE other.training_run_id = {_TABLE}.training_run_id "
        f"    AND (COALESCE(other.consumed_at, other.created_at) "
        f"         < COALESCE({_TABLE}.consumed_at, {_TABLE}.created_at) "
        f"      OR (COALESCE(other.consumed_at, other.created_at) "
        f"          = COALESCE({_TABLE}.consumed_at, {_TABLE}.created_at) "
        f"          AND other.id < {_TABLE}.id))"
        ")"
    )
    op.execute(
        f"UPDATE {_TABLE} SET last_training_run_id = training_run_id "
        "WHERE training_run_id IS NOT NULL"
    )

    with op.batch_alter_table(_TABLE) as batch:
        batch.drop_constraint(
            "ck_feature_selection_recommendations_status", type_="check"
        )
        batch.create_check_constraint(
            "ck_feature_selection_recommendations_status",
            "status IN ('pending', 'approved', 'reserved', 'rejected', "
            "'expired', 'stale', 'consumed')",
        )
        batch.create_check_constraint(
            "ck_feature_selection_recommendations_run_link",
            "(status = 'reserved' AND training_run_id IS NOT NULL) "
            "OR (status = 'consumed') "
            "OR (status NOT IN ('reserved', 'consumed') "
            "AND training_run_id IS NULL)",
        )
        batch.create_foreign_key(
            "fk_feature_selection_recommendations_training_run",
            "analysis_runs",
            ["training_run_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch.create_foreign_key(
            "fk_feature_selection_recommendations_last_training_run",
            "analysis_runs",
            ["last_training_run_id"],
            ["id"],
            ondelete="SET NULL",
        )
    op.create_index(
        "uq_feature_selection_recommendations_training_run",
        _TABLE,
        ["training_run_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "uq_feature_selection_recommendations_training_run", table_name=_TABLE
    )
    # The old lifecycle has no reservation: return held approvals to
    # approved and clear the run link the old schema cannot interpret.
    op.execute(
        f"UPDATE {_TABLE} SET status = 'approved', training_run_id = NULL "
        "WHERE status = 'reserved'"
    )
    with op.batch_alter_table(_TABLE) as batch:
        batch.drop_constraint(
            "fk_feature_selection_recommendations_last_training_run",
            type_="foreignkey",
        )
        batch.drop_constraint(
            "fk_feature_selection_recommendations_training_run",
            type_="foreignkey",
        )
        batch.drop_constraint(
            "ck_feature_selection_recommendations_run_link", type_="check"
        )
        batch.drop_constraint(
            "ck_feature_selection_recommendations_status", type_="check"
        )
        batch.create_check_constraint(
            "ck_feature_selection_recommendations_status",
            "status IN ('pending', 'approved', 'rejected', 'expired', "
            "'stale', 'consumed')",
        )
        batch.drop_column("last_training_run_id")
        batch.drop_column("reservation_count")
        batch.drop_column("release_reason")
        batch.drop_column("released_at")
        batch.drop_column("reserved_at")
