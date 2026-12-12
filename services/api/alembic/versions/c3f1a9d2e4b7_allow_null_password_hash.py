"""allow_null_password_hash_for_google_accounts

Accounts created through "Continue with Google" have no local password.

Revision ID: c3f1a9d2e4b7
Revises: f0c5628b1397
"""

from typing import Sequence, Union

from alembic import op

revision: str = "c3f1a9d2e4b7"
down_revision: Union[str, Sequence[str], None] = "f0c5628b1397"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE users ALTER COLUMN password_hash DROP NOT NULL")


def downgrade() -> None:
    # '!' is not a scrypt hash, so verify_password() always fails for these rows.
    op.execute("UPDATE users SET password_hash = '!' WHERE password_hash IS NULL")
    op.execute("ALTER TABLE users ALTER COLUMN password_hash SET NOT NULL")
