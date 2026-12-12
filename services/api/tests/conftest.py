import os

# tests always use an in-memory SQLite database, never the real Postgres,
# and their own login secret. This must run before the app is imported.
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["JWT_SECRET"] = "test-secret-not-for-real-use-0123456789"
os.environ["USE_CELERY"] = "0"
os.environ["CLEANUP_INTERVAL_MIN"] = "0"
os.environ.pop("ADMIN_NAME", None)
os.environ.pop("ADMIN_EMAIL", None)
os.environ.pop("ADMIN_PASSWORD", None)

import pytest  # noqa: E402

from src.auth import CurrentUser, get_current_user, reset_login_rate_limit  # noqa: E402
from src.main import app  # noqa: E402


@pytest.fixture(autouse=True)
def fake_login():
    """Most tests are about the pipeline, uploads or services, so they run as a logged-in doctor.
    tests/test_auth.py turns this off and uses real tokens."""
    app.dependency_overrides[get_current_user] = lambda: CurrentUser("utest", "tester", "doctor")
    reset_login_rate_limit()
    yield
    reset_login_rate_limit()
    app.dependency_overrides.pop(get_current_user, None)
