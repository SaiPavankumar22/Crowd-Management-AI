"""Central configuration. Every value can be overridden with an env var."""
import os
import secrets

# backend/app/config.py → backend/ → repository root
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(BACKEND_DIR)
# Heavy folders (uploads / samples / alert DB) can live anywhere -- point them
# at a drive with real free space via env vars (see start_dev.sh).
def _dir(env_var: str, default: str) -> str:
    path = os.environ.get(env_var, default)
    os.makedirs(path, exist_ok=True)
    return path

DATA_DIR = _dir("CROWD_DATA_DIR", os.path.join(BASE_DIR, "data"))
UPLOADS_DIR = _dir("CROWD_UPLOADS_DIR", os.path.join(BASE_DIR, "uploads"))
SAMPLES_DIR = _dir("CROWD_SAMPLES_DIR", os.path.join(BASE_DIR, "samples"))
EVIDENCE_DIR = _dir("CROWD_EVIDENCE_DIR", os.path.join(DATA_DIR, "evidence"))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# MongoDB Atlas is an optional remote archive. SQLite and media files remain
# the local source of truth, so the app stays operational when Atlas is down.
MONGODB_URL = os.environ.get("MONGODB_URL", "").strip()
MONGODB_DB_NAME = os.environ.get("MONGODB_DB_NAME", "godavari").strip() or "godavari"
MAX_UPLOAD_BYTES = max(1, int(os.environ.get("CROWD_MAX_UPLOAD_BYTES", str(1024 ** 3))))

def resolve_media(path: str) -> str:
    """Return a usable local path for a stored camera source.

    Camera configs persist absolute paths, so moving the data folder (or
    the whole project) would otherwise leave every saved camera dead. If the
    recorded file is gone we look for the same filename in the current
    samples/uploads folders before giving up.
    """
    if not path or "://" in str(path) or str(path).strip().isdigit():
        return path
    if os.path.isfile(path):
        return path
    name = os.path.basename(str(path).replace("\\", "/"))
    for base in (SAMPLES_DIR, UPLOADS_DIR):
        candidate = os.path.join(base, name)
        if os.path.isfile(candidate):
            return candidate
    return path

def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")

# --- Model -----------------------------------------------------------------
# YOLO26-nano (Ultralytics, released Jan 2026): NMS-free end-to-end head,
# small-object aware - the current real-time pick for dense crowd counting.
# YOLO26n stays the default on every device. Measured on the dense sample
# clips it recovers far more people than RT-DETR (156 vs 36 on the 1080p crowd)
# because the detail pass is triggered by a near-empty full-frame count. RT-DETR
# is one switch away and wins on medium-density scenes; see docs/DETECTORS.md.
MODEL_NAME = os.environ.get("CROWD_MODEL", "yolo26n.pt").strip() or "yolo26n.pt"
FALLBACK_MODELS = ["yolo26n.pt", "yolo11n.pt", "yolov8n.pt"]
# Every family an operator may switch to, in picker order. The first entry of
# CROWD_MODELS stays the default; CROWD_MODEL_CHOICES can narrow or extend this
# list per deployment. Unknown names are shown but reported unavailable.
MODEL_CHOICES = [m.strip() for m in os.environ.get(
    "CROWD_MODEL_CHOICES",
    "yolo26n.pt,yolo11n.pt,yolov8n.pt,yolov8x.pt,rtdetr-l.pt,rtdetr-x.pt,"
    "rf-detr-base.pth,rf-detr-large.pth,dfine_m_coco.pt,dfine_l_coco.pt",
).split(",") if m.strip()]
CONF_THRESHOLD = float(os.environ.get("CROWD_CONF", "0.30"))
IMGSZ = int(os.environ.get("CROWD_IMGSZ", "640"))

# --- Frame / throughput ----------------------------------------------------
# Per-camera inference rate. 5 FPS is plenty for crowd counting and keeps
# CPU usage sane with several cameras running at once.
TARGET_INFER_FPS = float(os.environ.get("CROWD_TARGET_INFER_FPS", "5"))
MAX_FRAME_WIDTH = int(os.environ.get("CROWD_MAX_FRAME_WIDTH", "1280"))
JPEG_QUALITY = int(os.environ.get("CROWD_JPEG_QUALITY", "65"))
LOOP_FILE_SOURCES = env_bool("CROWD_LOOP", True)

# --- Alerts ----------------------------------------------------------------
DEFAULT_WARN_PCT = float(os.environ.get("CROWD_WARN_PCT", "75"))
DEFAULT_ZONE_CAPACITY = int(os.environ.get("CROWD_ZONE_CAPACITY", "100"))
DEFAULT_ALERT_SUSTAIN_S = float(os.environ.get("CROWD_ALERT_SUSTAIN", "5"))
DEFAULT_ALERT_COOLDOWN_S = float(os.environ.get("CROWD_ALERT_COOLDOWN", "60"))

# --- Dashboard -------------------------------------------------------------
WS_PERIOD_S = float(os.environ.get("CROWD_WS_PERIOD", "0.6"))
STREAM_FPS = int(os.environ.get("CROWD_STREAM_FPS", "12"))

# --- Reliability / quality -----------------------------------------------
FRAME_STALE_S = float(os.environ.get("CROWD_FRAME_STALE_S", "8"))
FROZEN_FRAME_S = float(os.environ.get("CROWD_FROZEN_FRAME_S", "10"))
QUALITY_SAMPLE_PERIOD_S = float(os.environ.get("CROWD_QUALITY_SAMPLE_PERIOD_S", "1"))
MIN_BRIGHTNESS = float(os.environ.get("CROWD_MIN_BRIGHTNESS", "12"))
MIN_CONTRAST = float(os.environ.get("CROWD_MIN_CONTRAST", "8"))
MIN_BLUR_SCORE = float(os.environ.get("CROWD_MIN_BLUR_SCORE", "18"))

# --- Inference / decoding -------------------------------------------------
BATCH_SIZE = int(os.environ.get("CROWD_BATCH_SIZE", "1"))
MAX_BATCH_WAIT_MS = float(os.environ.get("CROWD_MAX_BATCH_WAIT_MS", "8"))
FRAME_QUEUE_SIZE = int(os.environ.get("CROWD_FRAME_QUEUE_SIZE", "2"))
DECODER = os.environ.get("CROWD_DECODER", "auto").lower()
# Stale results are worse than dropped frames: drop anything older than this.
MAX_FRAME_AGE_MS = float(os.environ.get("CROWD_MAX_FRAME_AGE_MS", "500"))

# --- Tiled inference (gated: only when people are small in frame) ----------
TILING = os.environ.get("CROWD_TILING", "auto").lower()  # auto | off
TILE_ROWS = int(os.environ.get("CROWD_TILE_ROWS", "3"))
TILE_COLS = int(os.environ.get("CROWD_TILE_COLS", "3"))
TILE_OVERLAP = float(os.environ.get("CROWD_TILE_OVERLAP", "0.15"))
TILE_MIN_BOX_HEIGHT_PX = float(os.environ.get("CROWD_TILE_MIN_BOX_HEIGHT_PX", "40"))

# --- Detail escalation (recover people the full-frame pass cannot resolve) --
# When a frame yields almost nobody, a cheap tiled probe checks whether that is
# the truth or a resolution failure; only a clear disagreement pays for the
# high-resolution pass. See app/detail.py for the measurements behind this.
DETAIL_PASS = env_bool("CROWD_DETAIL_PASS", True)
DETAIL_PROBE_BELOW = int(os.environ.get("CROWD_DETAIL_PROBE_BELOW", "6"))
DETAIL_PROBE_IMGSZ = int(os.environ.get("CROWD_DETAIL_PROBE_IMGSZ", "640"))
DETAIL_PROBE_GRID = int(os.environ.get("CROWD_DETAIL_PROBE_GRID", "2"))
DETAIL_IMGSZ = int(os.environ.get("CROWD_DETAIL_IMGSZ", "1280"))
DETAIL_GRID = int(os.environ.get("CROWD_DETAIL_GRID", "3"))
DETAIL_IDLE_PROBE_EVERY = int(os.environ.get("CROWD_DETAIL_IDLE_PROBE_EVERY", "4"))
# Leaving detail mode needs sustained evidence, not one quiet frame.
DETAIL_EXIT_BELOW = int(os.environ.get("CROWD_DETAIL_EXIT_BELOW", "3"))
DETAIL_EXIT_FRAMES = int(os.environ.get("CROWD_DETAIL_EXIT_FRAMES", "10"))

# --- Mode router / degraded states ----------------------------------------
MODE_ROUTER = env_bool("CROWD_MODE_ROUTER", True)
DENSE_BOX_HEIGHT_PX = float(os.environ.get("CROWD_DENSE_BOX_HEIGHT_PX", "32"))
MODE_HYSTERESIS_FRAMES = int(os.environ.get("CROWD_MODE_HYSTERESIS_FRAMES", "3"))
# Density output is advisory until an operator signs off a validation gate.
DENSITY_MODEL = os.environ.get("CROWD_DENSITY_MODEL", "").strip()
DENSITY_VALIDATED = env_bool("CROWD_DENSITY_VALIDATED", False)
# Checkpoints for the dense PET / DM-Count service (backend/app/dense.py).
MODELS_DIR = _dir("CROWD_MODELS_DIR", os.path.join(BASE_DIR, "models"))
# PET's ShanghaiTech count correction is fitted on foreign footage; plan.md
# keeps it off until local validation, so the default is raw head points.
PET_CORRECTION_ENABLED = env_bool("CROWD_PET_CORRECTION", False)
DENSITY_PERIOD_S = float(os.environ.get("CROWD_DENSITY_PERIOD_S", "1.5"))
CALIBRATED_DENSITY_ENABLED = env_bool("CROWD_CALIBRATED_DENSITY", False)
# Dense estimators are optional: a detector-only node stays reliable when the
# PET / DM-Count service or checkpoints are unavailable. Value: "dense".
POINT_BACKEND = os.environ.get("CROWD_POINT_BACKEND", "").strip().lower()
DENSITY_BACKEND = os.environ.get("CROWD_DENSITY_BACKEND", "").strip().lower()
# Accept the legacy backend name so older .env files keep working.
if POINT_BACKEND == "crowdshield":
    POINT_BACKEND = "dense"
if DENSITY_BACKEND == "crowdshield":
    DENSITY_BACKEND = "dense"
POINT_MODEL_VALIDATED = env_bool("CROWD_POINT_MODEL_VALIDATED", False)
POINT_PERIOD_S = float(os.environ.get("CROWD_POINT_PERIOD_S", "1.5"))
# A promotion needs enough manually checked samples to be meaningful.  These
# are local operating limits, deliberately configurable per deployment.
VALIDATION_MIN_SAMPLES = int(os.environ.get("CROWD_VALIDATION_MIN_SAMPLES", "20"))
VALIDATION_MAX_MAPE = float(os.environ.get("CROWD_VALIDATION_MAX_MAPE", "0.20"))
VALIDATION_TTL_DAYS = int(os.environ.get("CROWD_VALIDATION_TTL_DAYS", "30"))

# --- Alerts / calibration -------------------------------------------------
# API authentication is on by default. When neither token is set, a random
# operator token is generated and printed once at startup. Set
# CROWD_AUTH_DISABLED=1 only for a loopback-only machine you fully trust.
AUTH_DISABLED = env_bool("CROWD_AUTH_DISABLED", False)
AUTH_OPERATOR_TOKEN = os.environ.get("CROWD_AUTH_OPERATOR_TOKEN", "").strip()
AUTH_VIEWER_TOKEN = os.environ.get("CROWD_AUTH_VIEWER_TOKEN", "").strip()
# Names recorded in the audit log for each role. The client cannot set them.
AUTH_OPERATOR_NAME = os.environ.get("CROWD_AUTH_OPERATOR_NAME", "operator").strip() or "operator"
AUTH_VIEWER_NAME = os.environ.get("CROWD_AUTH_VIEWER_NAME", "viewer").strip() or "viewer"
AUTH_GENERATED = False
if not AUTH_DISABLED and not AUTH_OPERATOR_TOKEN and not AUTH_VIEWER_TOKEN:
    AUTH_OPERATOR_TOKEN = secrets.token_urlsafe(24)
    AUTH_GENERATED = True

# Host names accepted in the Host header (comma separated). Behind a reverse
# proxy add the public name, e.g. CROWD_ALLOWED_HOSTS=crowd.example.org,127.0.0.1.
ALLOWED_HOSTS = [h.strip() for h in os.environ.get(
    "CROWD_ALLOWED_HOSTS", "127.0.0.1,localhost,::1").split(",") if h.strip()]

# Network camera URLs: loopback, link-local and metadata addresses are always
# refused. Private LAN ranges (typical CCTV) need CROWD_ALLOW_PRIVATE_SOURCES=1.
ALLOW_PRIVATE_SOURCES = env_bool("CROWD_ALLOW_PRIVATE_SOURCES", False)

WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
WEBHOOK_SECRET = os.environ.get("ALERT_WEBHOOK_SECRET", "").strip()
WEBHOOK_TIMEOUT_S = float(os.environ.get("ALERT_WEBHOOK_TIMEOUT_S", "5"))
WEBHOOK_RETRIES = int(os.environ.get("ALERT_WEBHOOK_RETRIES", "3"))

# --- Edge -> district (plan
# Empty push URL keeps a node standalone; a district node only needs the secret.
DISTRICT_NODE_ID = os.environ.get("CROWD_DISTRICT_NODE_ID", "").strip()
DISTRICT_PUSH_URL = os.environ.get("CROWD_DISTRICT_PUSH_URL", "").strip()
DISTRICT_SECRET = os.environ.get("CROWD_DISTRICT_SECRET", "").strip()
DISTRICT_PUSH_PERIOD_S = float(os.environ.get("CROWD_DISTRICT_PUSH_PERIOD_S", "15"))
DISTRICT_NODE_TTL_S = float(os.environ.get("CROWD_DISTRICT_NODE_TTL_S", "60"))
CALIBRATION_ENABLED = env_bool("CROWD_CALIBRATION_ENABLED", True)

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".wmv")
