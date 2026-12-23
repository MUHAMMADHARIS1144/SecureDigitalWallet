"""SQLite access layer and schema for SecureDigitalWallet.

Uses the stdlib ``sqlite3`` driver with WAL journalling and enforced foreign
keys. The schema is created idempotently by :func:`init_db`, so ``python
manage.py init-db`` is safe to re-run.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

from flask import current_app, g

from sdw.config import DB_PATH

__all__ = ["get_db", "close_db", "init_db", "connect", "register_app", "SCHEMA"]

SCHEMA = """
PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------- users ----
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT    NOT NULL UNIQUE,
    email           TEXT,
    password_hash   TEXT    NOT NULL,
    created_at      TEXT    NOT NULL,
    last_login_at   TEXT,
    is_active       INTEGER NOT NULL DEFAULT 1
);

-- --------------------------------------------------------------- images ----
-- One row per image the user registers into their private vault.
-- `vault_object` names the Fernet-encrypted blob under instance/vault/.
CREATE TABLE IF NOT EXISTS images (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    image_uid       TEXT    NOT NULL UNIQUE,   -- public, non-guessable ID
    original_name   TEXT    NOT NULL,
    sha256          TEXT    NOT NULL,
    phash           TEXT    NOT NULL,          -- 16 hex chars = 64 bits
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    pillow_format   TEXT    NOT NULL,
    mode            TEXT    NOT NULL,
    size_bytes      INTEGER NOT NULL,
    vault_object    TEXT    NOT NULL,
    thumb_object    TEXT,
    exif_json       TEXT,
    registered_at   TEXT    NOT NULL,
    deleted_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_images_owner  ON images(owner_id);
CREATE INDEX IF NOT EXISTS idx_images_sha    ON images(sha256);

-- ---------------------------------------------------------------- scans ----
CREATE TABLE IF NOT EXISTS scans (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_uid            TEXT    NOT NULL UNIQUE,
    owner_id            INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    image_id            INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    scan_mode           TEXT    NOT NULL,      -- GENERAL | CUSTOM
    scope_json          TEXT    NOT NULL,      -- categories + source ids
    similarity_threshold INTEGER NOT NULL,
    mpi_ranks           INTEGER NOT NULL,
    status              TEXT    NOT NULL,      -- QUEUED|RUNNING|COMPLETE|FAILED
    started_at          TEXT    NOT NULL,
    finished_at         TEXT,
    wall_time_s         REAL,
    candidates_total    INTEGER DEFAULT 0,
    candidates_scanned  INTEGER DEFAULT 0,
    matches_found       INTEGER DEFAULT 0,
    sources_unavailable TEXT,                  -- JSON list
    rank_stats_json     TEXT,                  -- per-rank workload + timing
    error_message       TEXT
);
CREATE INDEX IF NOT EXISTS idx_scans_owner ON scans(owner_id);

-- -------------------------------------------------------------- matches ----
CREATE TABLE IF NOT EXISTS matches (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id             INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    candidate_id        TEXT    NOT NULL,      -- dataset ID
    source_category     TEXT    NOT NULL,      -- surface_web|social_media|deep_web|dark_web
    source_id           TEXT    NOT NULL,
    source_name         TEXT    NOT NULL,
    source_url          TEXT,
    post_reference      TEXT,
    candidate_path      TEXT    NOT NULL,
    candidate_sha256    TEXT    NOT NULL,
    candidate_phash     TEXT    NOT NULL,
    similarity          REAL    NOT NULL,
    hamming_distance    INTEGER NOT NULL,
    exact_match         INTEGER NOT NULL DEFAULT 0,
    qualifies           INTEGER NOT NULL DEFAULT 0,
    ground_truth        TEXT,                  -- corpus label, for FP/FN scoring
    computed_by_rank    INTEGER,
    collected_at        TEXT    NOT NULL,
    match_method        TEXT,                  -- CLASSIC|EXACT|GEOMETRIC|HASH
    inliers             INTEGER,               -- RANSAC inliers (multistage)
    hash_score          REAL,                  -- 256-bit hash similarity
    UNIQUE(scan_id, candidate_id)
);
CREATE INDEX IF NOT EXISTS idx_matches_scan ON matches(scan_id);

-- ---------------------------------------------------- deepfake analyses ----
CREATE TABLE IF NOT EXISTS detections (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id            INTEGER NOT NULL UNIQUE REFERENCES matches(id) ON DELETE CASCADE,
    model_name          TEXT    NOT NULL,
    model_version       TEXT    NOT NULL,
    likelihood          REAL,                  -- 0-100, NULL when unsupported
    classification      TEXT    NOT NULL,      -- LIKELY_MANIPULATED|LIKELY_GENUINE|UNCERTAIN|UNSUPPORTED
    threshold_used      INTEGER NOT NULL,
    compute_backend     TEXT    NOT NULL,      -- cuda | cpu-fallback
    preprocess_backend  TEXT    NOT NULL,      -- cuda-kernel | numpy-fallback
    preprocess_ms       REAL,
    inference_ms        REAL,
    h2d_ms              REAL,
    d2h_ms              REAL,
    device_name         TEXT,
    notes               TEXT,
    analysed_at         TEXT    NOT NULL
);

-- ------------------------------------------------------ evidence bundles --
CREATE TABLE IF NOT EXISTS evidence_bundles (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    bundle_uid          TEXT    NOT NULL UNIQUE,
    scan_id             INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    owner_id            INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    pdf_object          TEXT    NOT NULL,
    pdf_sha256          TEXT    NOT NULL,
    match_count         INTEGER NOT NULL,
    generated_at        TEXT    NOT NULL,
    nccia_consent_at    TEXT,
    nccia_reference     TEXT,
    nccia_status        TEXT    DEFAULT 'NOT_SUBMITTED'
);

-- ------------------------------------------------- hash-linked audit log --
-- Each record stores the previous record's hash and its own hash,
-- so any edit to a historical row breaks the chain from that point onward.
CREATE TABLE IF NOT EXISTS audit_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at     TEXT    NOT NULL,
    actor           TEXT    NOT NULL,
    action          TEXT    NOT NULL,
    subject         TEXT,
    payload_json    TEXT    NOT NULL,
    prev_hash       TEXT    NOT NULL,
    record_hash     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log(action);
"""


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open a configured connection. Used outside a Flask request too."""
    target = Path(path) if path else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0,
                           detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def get_db() -> sqlite3.Connection:
    """Request-scoped connection, cached on Flask's ``g``."""
    if "db" not in g:
        g.db = connect(current_app.config.get("DATABASE"))
    return g.db


def close_db(_exc: BaseException | None = None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(conn: sqlite3.Connection | None = None) -> None:
    """Create the schema and seed the audit genesis record."""
    own = conn is None
    conn = conn or connect()
    try:
        conn.executescript(SCHEMA)
        # Databases created before the multistage matcher lack three columns.
        have = {r[1] for r in conn.execute("PRAGMA table_info(matches)")}
        for col, ddl in (("match_method", "TEXT"), ("inliers", "INTEGER"),
                         ("hash_score", "REAL")):
            if col not in have:
                conn.execute(f"ALTER TABLE matches ADD COLUMN {col} {ddl}")
        conn.commit()
        from sdw.audit import ensure_genesis

        ensure_genesis(conn)
    finally:
        if own:
            conn.close()


def register_app(app) -> None:
    app.teardown_appcontext(close_db)


def query(conn: sqlite3.Connection, sql: str,
          params: Iterable[Any] = ()) -> list[sqlite3.Row]:
    return conn.execute(sql, tuple(params)).fetchall()


def query_one(conn: sqlite3.Connection, sql: str,
              params: Iterable[Any] = ()) -> sqlite3.Row | None:
    return conn.execute(sql, tuple(params)).fetchone()
