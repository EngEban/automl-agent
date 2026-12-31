"""Add optional user display name (desktop name-only profile)."""
from alembic import op
import sqlalchemy as sa

revision = "a91d2c4e6f80"
down_revision = "e5f7a9b2c431"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.add_column(sa.Column("display_name", sa.String(length=120), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.drop_column("display_name")
