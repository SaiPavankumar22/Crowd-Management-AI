"""Start the dashboard server:  python run.py   (or set HOST/PORT env vars)"""
import json
import logging
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

# Load the repository-root .env for local development. Docker Compose also
# passes these values explicitly to the container.
load_dotenv()

# Application code lives under backend/; keep `import app` and
# `import services` working for run.py, tests, and tools.
_BACKEND = Path(__file__).resolve().parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


class JsonLogFormatter(logging.Formatter):
    """Small structured formatter with no additional runtime dependency."""
    def format(self, record: logging.LogRecord) -> str:
        row = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            row["exception"] = self.formatException(record.exc_info)
        return json.dumps(row, ensure_ascii=False)


def configure_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True

if __name__ == "__main__":
    # Weights arrive through Git LFS; a clone without `git lfs pull` would fail
    # later inside PyTorch with no hint about the cause.
    from tools import preflight

    if preflight.main() != 0:
        sys.exit(2)
    json_logs = os.environ.get("CROWD_LOG_JSON", "0").lower() in ("1", "true", "yes", "on")
    if json_logs:
        configure_logging()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    if port == 0:
        # Port 0 asks the OS for a free port. Ask first, so the startup message
        # and uvicorn logs show the real port instead of 0.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, 0))
            port = probe.getsockname()[1]
        os.environ["PORT"] = str(port)
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        # uvicorn reads a str as a config *file*; pass the built-in dict instead,
        # and skip its logging config entirely when our JSON formatter is active.
        log_config=None if json_logs else uvicorn.config.LOGGING_CONFIG,
    )
