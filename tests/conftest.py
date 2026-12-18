"""Ensure the backend package root is importable during tests."""
from pathlib import Path
import os
import sys

# Most tests exercise routes without a token. The auth tests turn auth back on
# themselves; these defaults only apply when the variable is not already set.
os.environ.setdefault("CROWD_AUTH_DISABLED", "1")
# TestClient sends Host: testserver, which the trusted-host check must allow.
os.environ.setdefault("CROWD_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver")

_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
