"""Add structured user-facing response to AnalysisRun."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d7e0f1a2b3c4"
down_revision: Union[str, None] = "c9d0e1f2a3b4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "analysis_runs",
        sa.Column("user_response_json", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("analysis_runs", "user_response_json")
