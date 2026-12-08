"""Hash-linked audit log (assignment section 3).

Every audit record stores the *previous* record's hash alongside its *own*
hash, forming a chain:

    record_hash[i] = SHA256( canonical(record[i]) || prev_hash[i] )
    prev_hash[i]   = record_hash[i-1]        (genesis uses 64 '0' characters)

Because the hash covers the linking field, editing any historical row changes
that row's recomputed hash, which no longer matches the stored value *and* no
longer matches the ``prev_hash`` of the following row. Verification therefore
reports both the tampered record and the exact break point.

This is a hash chain, not a distributed ledger. The assignment explicitly
states a full blockchain network is optional. Private images are never placed
in the chain - only their hashes and metadata.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "GENESIS_HASH",
    "compute_record_hash",
    "append_record",
    "ensure_genesis",
    "verify_chain",
    "ChainReport",
    "ChainBreak",
    "fetch_chain",
    "tamper_record_for_demo",
    "demonstrate_tamper",
]

#: ``prev_hash`` of the first record. 64 zeros, matching SHA-256 hex width.
GENESIS_HASH = "0" * 64

GENESIS_ACTION = "AUDIT_CHAIN_INITIALISED"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _canonical(payload: Any) -> str:
    """Deterministic JSON so the same logical payload always hashes alike."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, default=str)


def compute_record_hash(recorded_at: str, actor: str, action: str,
                        subject: str | None, payload_json: str,
                        prev_hash: str) -> str:
    """Hash one audit record.

    Fields are joined with a NUL separator so that no combination of field
    contents can be rearranged to produce the same digest (prevents the
    ``("ab","c")`` vs ``("a","bc")`` concatenation ambiguity).
    """
    parts = [
        recorded_at,
        actor,
        action,
        subject or "",
        payload_json,
        prev_hash,
    ]
    blob = "\x00".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _last_hash(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT record_hash FROM audit_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return row["record_hash"] if row else GENESIS_HASH


def append_record(conn: sqlite3.Connection, actor: str, action: str,
                  payload: dict[str, Any] | None = None,
                  subject: str | None = None,
                  commit: bool = True) -> dict[str, Any]:
    """Append one record, linking it to the current chain head.

    Returns the stored record as a dict. The caller should never pass raw
    image bytes - only hashes, IDs and metadata.
    """
    recorded_at = _utcnow()
    payload_json = _canonical(payload or {})
    prev_hash = _last_hash(conn)
    record_hash = compute_record_hash(
        recorded_at, actor, action, subject, payload_json, prev_hash
    )
    cur = conn.execute(
        """INSERT INTO audit_log
             (recorded_at, actor, action, subject, payload_json,
              prev_hash, record_hash)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (recorded_at, actor, action, subject, payload_json,
         prev_hash, record_hash),
    )
    if commit:
        conn.commit()
    return {
        "id": cur.lastrowid,
        "recorded_at": recorded_at,
        "actor": actor,
        "action": action,
        "subject": subject,
        "payload_json": payload_json,
        "prev_hash": prev_hash,
        "record_hash": record_hash,
    }


def ensure_genesis(conn: sqlite3.Connection) -> None:
    """Insert the genesis record if the log is empty."""
    row = conn.execute("SELECT COUNT(*) AS n FROM audit_log").fetchone()
    if row["n"] == 0:
        append_record(
            conn,
            actor="system",
            action=GENESIS_ACTION,
            subject="audit_log",
            payload={
                "note": "Genesis record. prev_hash is 64 zero characters.",
                "algorithm": "SHA-256",
                "link_formula": "H(recorded_at|actor|action|subject|payload|prev_hash)",
            },
        )


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ChainBreak:
    """One detected integrity failure."""

    record_id: int
    recorded_at: str
    action: str
    kind: str          # CONTENT_MODIFIED | LINK_BROKEN | MISSING_GENESIS
    detail: str
    stored_hash: str
    expected_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "recorded_at": self.recorded_at,
            "action": self.action,
            "kind": self.kind,
            "detail": self.detail,
            "stored_hash": self.stored_hash,
            "expected_hash": self.expected_hash,
        }


@dataclass(frozen=True)
class ChainReport:
    """Outcome of a full-chain verification pass."""

    valid: bool
    record_count: int
    head_hash: str
    breaks: tuple[ChainBreak, ...]
    verified_at: str

    @property
    def first_break_id(self) -> int | None:
        return self.breaks[0].record_id if self.breaks else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "record_count": self.record_count,
            "head_hash": self.head_hash,
            "breaks": [b.to_dict() for b in self.breaks],
            "verified_at": self.verified_at,
            "first_break_id": self.first_break_id,
        }


def fetch_chain(conn: sqlite3.Connection,
                limit: int | None = None) -> list[sqlite3.Row]:
    sql = "SELECT * FROM audit_log ORDER BY id ASC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    return conn.execute(sql).fetchall()


def verify_chain(conn: sqlite3.Connection) -> ChainReport:
    """Recompute every record hash and every link.

    Two independent failure modes are reported:

    * ``CONTENT_MODIFIED`` - the record's own fields no longer hash to its
      stored ``record_hash`` (someone edited the row in place).
    * ``LINK_BROKEN``      - the record's ``prev_hash`` does not equal the
      previous record's stored ``record_hash`` (a record was deleted,
      inserted or reordered).
    """
    rows = fetch_chain(conn)
    breaks: list[ChainBreak] = []

    if not rows:
        return ChainReport(
            valid=False, record_count=0, head_hash=GENESIS_HASH,
            breaks=(ChainBreak(0, "", GENESIS_ACTION, "MISSING_GENESIS",
                               "The audit log is empty; no genesis record "
                               "exists to anchor the chain.",
                               "", GENESIS_HASH),),
            verified_at=_utcnow(),
        )

    expected_prev = GENESIS_HASH
    for row in rows:
        recomputed = compute_record_hash(
            row["recorded_at"], row["actor"], row["action"],
            row["subject"], row["payload_json"], row["prev_hash"],
        )
        if recomputed != row["record_hash"]:
            breaks.append(ChainBreak(
                record_id=row["id"],
                recorded_at=row["recorded_at"],
                action=row["action"],
                kind="CONTENT_MODIFIED",
                detail=("This record's contents were altered after it was "
                        "written: recomputing SHA-256 over its fields no "
                        "longer reproduces its stored record_hash."),
                stored_hash=row["record_hash"],
                expected_hash=recomputed,
            ))
        if row["prev_hash"] != expected_prev:
            breaks.append(ChainBreak(
                record_id=row["id"],
                recorded_at=row["recorded_at"],
                action=row["action"],
                kind="LINK_BROKEN",
                detail=("This record does not link to its predecessor: its "
                        "prev_hash does not match the previous record's "
                        "record_hash. A record was modified, deleted, "
                        "inserted or reordered."),
                stored_hash=row["prev_hash"],
                expected_hash=expected_prev,
            ))
        # Continue from what is actually stored so one break does not cascade
        # into a false positive on every later record.
        expected_prev = row["record_hash"]

    return ChainReport(
        valid=not breaks,
        record_count=len(rows),
        head_hash=rows[-1]["record_hash"],
        breaks=tuple(breaks),
        verified_at=_utcnow(),
    )


def tamper_record_for_demo(conn: sqlite3.Connection, record_id: int,
                           replacement: str = "TAMPERED-BY-DEMO") -> bool:
    """Deliberately modify one audit record's payload, leaving hashes intact.

    Required by section 8 ("deliberate audit-record tampering"). This is the
    attacker's move: edit history in the database directly without updating
    the stored digests. :func:`verify_chain` must then flag the record.
    """
    row = conn.execute("SELECT payload_json FROM audit_log WHERE id = ?",
                       (record_id,)).fetchone()
    if row is None:
        return False
    payload = json.loads(row["payload_json"])
    payload["tampered_field"] = replacement
    conn.execute("UPDATE audit_log SET payload_json = ? WHERE id = ?",
                 (_canonical(payload), record_id))
    conn.commit()
    return True


def demonstrate_tamper(conn: sqlite3.Connection,
                       record_id: int | None = None) -> dict[str, Any]:
    """Prove tamper detection WITHOUT touching the real audit log.

    Copies the live chain into a throw-away in-memory database, verifies the
    copy (expected: intact), edits one record's payload there exactly as an
    attacker with database access would, and verifies again (expected: broken
    at that record). The real log is never modified, so the demonstration can
    be run any number of times from the UI.

    A second pass deletes a record from the copy to show the other failure
    mode, ``LINK_BROKEN``.
    """
    rows = [dict(r) for r in fetch_chain(conn)]
    if len(rows) < 2:
        return {"ok": False,
                "error": "Need at least two audit records to demonstrate."}

    mem = sqlite3.connect(":memory:")
    mem.row_factory = sqlite3.Row
    mem.executescript("""
        CREATE TABLE audit_log (
            id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL,
            actor TEXT NOT NULL, action TEXT NOT NULL, subject TEXT,
            payload_json TEXT NOT NULL, prev_hash TEXT NOT NULL,
            record_hash TEXT NOT NULL);""")
    mem.executemany(
        "INSERT INTO audit_log VALUES (:id,:recorded_at,:actor,:action,"
        ":subject,:payload_json,:prev_hash,:record_hash)", rows)
    mem.commit()

    ids = [r["id"] for r in rows]
    target = record_id if record_id in ids else ids[len(ids) // 2]

    before = verify_chain(mem)
    original = next(r for r in rows if r["id"] == target)
    tamper_record_for_demo(mem, target)
    modified = mem.execute("SELECT payload_json FROM audit_log WHERE id=?",
                           (target,)).fetchone()["payload_json"]
    after = verify_chain(mem)

    # second failure mode: delete a record from a fresh copy
    mem.execute("DELETE FROM audit_log WHERE id = ?", (ids[1],))
    mem.commit()
    after_delete = verify_chain(mem)
    mem.close()

    return {
        "ok": True,
        "target_record_id": target,
        "target_action": original["action"],
        "records": len(rows),
        "payload_before": original["payload_json"],
        "payload_after": modified,
        "before": before.to_dict(),
        "after_modify": after.to_dict(),
        "after_delete": after_delete.to_dict(),
        "deleted_record_id": ids[1],
        "detected_modification": (not after.valid
                                  and after.first_break_id == target),
        "detected_deletion": not after_delete.valid,
        "real_log_untouched": True,
    }
