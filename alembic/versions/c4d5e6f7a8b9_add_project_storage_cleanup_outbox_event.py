"""add project storage cleanup outbox event

Revision ID: c4d5e6f7a8b9
Revises: 9afe510de62b
Create Date: 2026-11-18
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c4d5e6f7a8b9"
down_revision: str | Sequence[str] | None = "9afe510de62b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Permit durable project storage-cleanup events."""

    op.execute(
        "ALTER TYPE outbox_event_type ADD VALUE IF NOT EXISTS 'project.storage_cleanup'"
    )


def downgrade() -> None:
    """Keep the enum value because PostgreSQL cannot remove it in place safely."""

    # PostgreSQL enum value removal requires rebuilding the type. Leaving the
    # value is backward compatible with the previous application version.
