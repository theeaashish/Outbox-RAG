"""add conversation title column

Revision ID: d6e7f8a9b0c1
Revises: c4d5e6f7a8b9
Create Date: 2026-11-25 23:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d6e7f8a9b0c1"
down_revision: str | Sequence[str] | None = "c4d5e6f7a8b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable title column to conversations."""

    op.add_column(
        "conversations",
        sa.Column("title", sa.String(length=120), nullable=True),
    )


def downgrade() -> None:
    """Remove title column from conversations."""

    op.drop_column("conversations", "title")
