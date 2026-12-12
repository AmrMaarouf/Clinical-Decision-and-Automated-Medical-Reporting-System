"""rename_username_to_name

Revision ID: b1a2030836e1
Revises:
Create Date: 2026-12-10 19:04:46.458427
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = 'b1a2030836e1'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE users DROP CONSTRAINT IF EXISTS users_username_key")
    op.execute("DROP INDEX IF EXISTS ix_users_username")

    op.execute("ALTER TABLE users RENAME COLUMN username TO name")
    op.execute("ALTER TABLE users ALTER COLUMN name TYPE VARCHAR(80)")

    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_users_name ON users (name)"
    )


def downgrade() -> None:
    pass
