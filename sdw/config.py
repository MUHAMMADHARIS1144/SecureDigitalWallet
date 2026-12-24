"""Central configuration for SecureDigitalWallet.

All tunables live here so that the web app, the MPI workers and the benchmark
scripts agree on thresholds, paths and limits. Secrets are read from the
environment (or generated into ``instance/`` on first run) and are never
written into the repository.
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCE_DIR = Path(os.environ.get("SDW_INSTANCE_DIR", "").strip()
                    or (BASE_DIR / "instance"))
VAULT_DIR = INSTANCE_DIR / "vault"          # encrypted originals
THUMB_DIR = INSTANCE_DIR / "thumbs"         # small non-sensitive previews
REPORT_DIR = INSTANCE_DIR / "reports"       # generated evidence PDFs
SCAN_DIR = INSTANCE_DIR / "scans"           # MPI job specs / status / results
LIVE_DIR = INSTANCE_DIR / "live"            # images fetched by live scans (third-party content)
DB_PATH = INSTANCE_DIR / "securewallet.db"
MODEL_DIR = BASE_DIR / "models"
CORPUS_DIR = BASE_DIR / "corpus"
CORPUS_DATA_DIR = CORPUS_DIR / "data"
CORPUS_MANIFEST = CORPUS_DIR / "manifest.json"
BENCH_RESULTS_DIR = BASE_DIR / "benchmarks" / "results"

for _d in (INSTANCE_DIR, VAULT_DIR, THUMB_DIR, REPORT_DIR, SCAN_DIR, LIVE_DIR,
           MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _persisted_secret(filename: str, generator) -> str:
    """Return a secret from env, else from instance/, else generate+persist it.

    Keeping generated keys under ``instance/`` (git-ignored, chmod 600) means a
    fresh clone works out of the box without ever committing key material.
    """
    path = INSTANCE_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    value = generator()
    path.write_text(value, encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:  # pragma: no cover - non-POSIX filesystems
        pass
    return value


# --------------------------------------------------------------------------
# Project rules
# --------------------------------------------------------------------------
#: An exact SHA-256 match or a perceptual similarity of at least 60%
#: qualifies for deepfake analysis. This is a project rule, not a validated
#: identity match.
SIMILARITY_THRESHOLD = _env_int("SDW_SIMILARITY_THRESHOLD", 60)

#: Configurable classification threshold for the deepfake score.
DEEPFAKE_THRESHOLD = _env_int("SDW_DEEPFAKE_THRESHOLD", 50)

#: Perceptual hash width in bits. similarity = 100 * (1 - hamming / PHASH_BITS)
PHASH_BITS = 64

#: Deepfake classifier input requirements (see sdw_cuda/MODEL_PROVENANCE.md).
MODEL_INPUT_SIZE = 128              # square, pixels
MODEL_INPUT_CHANNELS = 3            # RGB
MODEL_NORM_MEAN = (0.485, 0.456, 0.406)
MODEL_NORM_STD = (0.229, 0.224, 0.225)
#: Side of the native-resolution block-variance grid fed to the classifier's
#: forensic stream. Chosen by measurement: the splice/retouch signal is strong
#: at native resolution and is destroyed by resizing to MODEL_INPUT_SIZE, so
#: this statistic is computed BEFORE any downsampling. See
#: sdw_cuda/preprocess.py block_residual_var_kernel and docs/BENCHMARKS.md.
FORENSIC_GRID = 16

MODEL_WEIGHTS_PATH = MODEL_DIR / "sdw_deepfake_cnn_v1.pt"
MODEL_PROVENANCE_PATH = MODEL_DIR / "sdw_deepfake_cnn_v1.provenance.json"

# --------------------------------------------------------------------------
# Upload validation
# --------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}
#: Pillow format names we accept after sniffing the real bytes.
ALLOWED_PILLOW_FORMATS = {"PNG", "JPEG", "BMP", "WEBP", "TIFF", "MPO"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024          # 16 MiB per image
MAX_IMAGE_PIXELS = 50_000_000                # decompression-bomb guard
MIN_IMAGE_DIMENSION = 16                     # px, each side

# --------------------------------------------------------------------------
# MPI
# --------------------------------------------------------------------------
MPI_RANKS = _env_int("SDW_MPI_RANKS", 4)
MPIRUN = os.environ.get("SDW_MPIRUN", "").strip() or "mpirun"
MPI_ALLOW_ROOT = os.environ.get("SDW_MPI_ALLOW_ROOT", "1").strip() == "1"
MPI_TIMEOUT_SECONDS = 900

# --------------------------------------------------------------------------
# Secrets
# --------------------------------------------------------------------------
SECRET_KEY = os.environ.get("SDW_SECRET_KEY", "").strip() or _persisted_secret(
    "secret_key", lambda: secrets.token_urlsafe(48)
)


def vault_key() -> bytes:
    """Fernet key for encrypting registered originals at rest."""
    from cryptography.fernet import Fernet

    env = os.environ.get("SDW_VAULT_KEY", "").strip()
    if env:
        return env.encode("utf-8")
    return _persisted_secret(
        "vault.key", lambda: Fernet.generate_key().decode("utf-8")
    ).encode("utf-8")


# --------------------------------------------------------------------------
# NCCIA - simulated handoff only
# --------------------------------------------------------------------------
#: Official public complaint portal. The app only ever *directs* the user here
#: after explicit consent; it never transmits anything automatically.
NCCIA_PORTAL_URL = "https://complaint.nr3c.gov.pk/"
NCCIA_AGENCY_NAME = "National Cyber Crime Investigation Agency (NCCIA), Pakistan"
NCCIA_SIMULATED = True


class FlaskConfig:
    """Object consumed by ``app.config.from_object``."""

    SECRET_KEY = SECRET_KEY
    MAX_CONTENT_LENGTH = MAX_UPLOAD_BYTES
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    #: Left False so the demo works over plain HTTP on localhost. Set
    #: SDW_FORCE_HTTPS=1 behind a TLS terminator for a real deployment.
    SESSION_COOKIE_SECURE = os.environ.get("SDW_FORCE_HTTPS", "").strip() == "1"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 8
    TEMPLATES_AUTO_RELOAD = False
    DATABASE = str(DB_PATH)
