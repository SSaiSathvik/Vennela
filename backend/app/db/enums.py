"""Allowed values for constrained columns. Single source of truth for models, migrations and validation."""

MESSAGE_ROLES = ("user", "assistant", "system", "tool")
MEMORY_CATEGORIES = ("identity", "episodic", "learning", "emotional", "relationship")
MEMORY_KINDS = ("verified_fact", "opinion", "assumption", "temporary_state")
MEMORY_STATUSES = ("proposed", "approved", "rejected", "archived")


def sql_in(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{v}'" for v in values)
    return f"{column} IN ({quoted})"
