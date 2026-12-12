"""add_email_google_and_password_reset_otp

Revision ID: f0c5628b1397
Revises: b1a2030836e1
"""

from typing import Sequence, Union
from alembic import op

revision: str = 'f0c5628b1397'
down_revision: Union[str, Sequence[str], None] = 'b1a2030836e1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS email VARCHAR(255)")
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS email_verified_at TIMESTAMPTZ")
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS google_subject VARCHAR(255)")

    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_email_unique ON users (email)")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_google_subject_unique ON users (google_subject)")

    op.execute("""
    CREATE TABLE IF NOT EXISTS password_reset_otps (
        id VARCHAR(32) PRIMARY KEY,
        user_id VARCHAR(32) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        otp_hash VARCHAR(64) NOT NULL,
        expires_at TIMESTAMPTZ NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        used_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """)
    op.execute("""
    CREATE INDEX IF NOT EXISTS ix_password_reset_otps_user_id
    ON password_reset_otps (user_id)
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_password_reset_otps_user_id")
    op.execute("DROP TABLE IF EXISTS password_reset_otps")
    op.execute("DROP INDEX IF EXISTS ix_users_google_subject_unique")
    op.execute("DROP INDEX IF EXISTS ix_users_email_unique")
    op.execute("ALTER TABLE users DROP COLUMN IF EXISTS google_subject")
    op.execute("ALTER TABLE users DROP COLUMN IF EXISTS email_verified_at")
    op.execute("ALTER TABLE users DROP COLUMN IF EXISTS email")