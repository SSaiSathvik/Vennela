"""single-user guarantee and enum check constraints

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

MESSAGE_ROLES = ("user", "assistant", "system", "tool")
MEMORY_CATEGORIES = ("identity", "episodic", "learning", "emotional", "relationship")
MEMORY_KINDS = ("verified_fact", "opinion", "assumption", "temporary_state")
MEMORY_STATUSES = ("proposed", "approved", "rejected", "archived")


def _in(column, values):
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def upgrade() -> None:
    bind = op.get_bind()
    n_users = bind.execute(sa.text("SELECT COUNT(*) FROM users")).scalar()
    if n_users and n_users > 1:
        raise RuntimeError(
            f"Found {n_users} users; this system is single-user. Resolve manually before migrating."
        )

    with op.batch_alter_table("users") as batch:
        batch.add_column(sa.Column("singleton", sa.Integer(), nullable=False, server_default="1"))
        batch.create_unique_constraint("uq_users_singleton", ["singleton"])
    with op.batch_alter_table("messages") as batch:
        batch.create_check_constraint("ck_messages_role", _in("role", MESSAGE_ROLES))
    with op.batch_alter_table("memories") as batch:
        batch.create_check_constraint("ck_memories_category", _in("category", MEMORY_CATEGORIES))
        batch.create_check_constraint("ck_memories_kind", _in("kind", MEMORY_KINDS))
        batch.create_check_constraint("ck_memories_status", _in("status", MEMORY_STATUSES))


def downgrade() -> None:
    with op.batch_alter_table("memories") as batch:
        batch.drop_constraint("ck_memories_status", type_="check")
        batch.drop_constraint("ck_memories_kind", type_="check")
        batch.drop_constraint("ck_memories_category", type_="check")
    with op.batch_alter_table("messages") as batch:
        batch.drop_constraint("ck_messages_role", type_="check")
    with op.batch_alter_table("users") as batch:
        batch.drop_constraint("uq_users_singleton", type_="unique")
        batch.drop_column("singleton")
