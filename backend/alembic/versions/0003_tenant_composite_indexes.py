"""Add composite tenant indexes on memory_sources and memory_links.

Revision ID: 0003_tenant_composite_indexes
Revises: 0002_memory_embedding_trigger
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003_tenant_composite_indexes"
down_revision: str | None = "0002_memory_embedding_trigger"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "idx_memsrc_user_memory",
        "memory_sources",
        ["user_id", "memory_id"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "idx_memsrc_user_item",
        "memory_sources",
        ["user_id", "item_id"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "idx_memlink_user_src",
        "memory_links",
        ["user_id", "source_memory_id"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "idx_memlink_user_tgt",
        "memory_links",
        ["user_id", "target_memory_id"],
        unique=False,
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_index("idx_memlink_user_tgt", table_name="memory_links", if_exists=True)
    op.drop_index("idx_memlink_user_src", table_name="memory_links", if_exists=True)
    op.drop_index("idx_memsrc_user_item", table_name="memory_sources", if_exists=True)
    op.drop_index("idx_memsrc_user_memory", table_name="memory_sources", if_exists=True)
