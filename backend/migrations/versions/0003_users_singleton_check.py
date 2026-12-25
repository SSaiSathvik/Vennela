"""require users.singleton = 1 (UNIQUE alone allowed any distinct value)

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    bad = bind.execute(sa.text("SELECT COUNT(*) FROM users WHERE singleton != 1")).scalar()
    if bad:
        raise RuntimeError(
            f"{bad} user row(s) have singleton != 1; this system is single-user. "
            "Resolve manually before migrating."
        )
    with op.batch_alter_table("users") as batch:
        batch.create_check_constraint("ck_users_singleton", "singleton = 1")


def downgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.drop_constraint("ck_users_singleton", type_="check")
