import json

import pytest

from sdw import audit
from sdw.db import connect, init_db


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "a.db")
    init_db(c)
    yield c
    c.close()


def _fill(conn, n=6):
    for i in range(n):
        audit.append_record(conn, "alice", "IMAGE_REGISTERED",
                            {"i": i, "sha256": f"{i:064x}"}, subject=f"IMG-{i}")


def test_genesis_record_created(conn):
    rows = audit.fetch_chain(conn)
    assert len(rows) == 1
    assert rows[0]["prev_hash"] == audit.GENESIS_HASH
    assert rows[0]["action"] == "AUDIT_CHAIN_INITIALISED"


def test_init_db_is_idempotent(conn):
    init_db(conn)
    init_db(conn)
    assert len(audit.fetch_chain(conn)) == 1


def test_each_record_links_to_previous_hash(conn):
    _fill(conn)
    rows = audit.fetch_chain(conn)
    for prev, cur in zip(rows, rows[1:]):
        assert cur["prev_hash"] == prev["record_hash"]


def test_record_hash_recomputes(conn):
    _fill(conn, 3)
    for r in audit.fetch_chain(conn):
        assert r["record_hash"] == audit.compute_record_hash(
            r["recorded_at"], r["actor"], r["action"], r["subject"],
            r["payload_json"], r["prev_hash"])


def test_clean_chain_verifies(conn):
    _fill(conn)
    rep = audit.verify_chain(conn)
    assert rep.valid and rep.record_count == 7 and not rep.breaks


def test_modified_record_is_detected_at_exact_record(conn):
    """Section 8: deliberate audit-record tampering."""
    _fill(conn)
    assert audit.tamper_record_for_demo(conn, 4)
    rep = audit.verify_chain(conn)
    assert not rep.valid
    assert rep.first_break_id == 4
    assert [b.kind for b in rep.breaks] == ["CONTENT_MODIFIED"]
    assert [b.record_id for b in rep.breaks] == [4]      # no false cascade


def test_direct_sql_edit_of_actor_is_detected(conn):
    _fill(conn)
    conn.execute("UPDATE audit_log SET actor='mallory' WHERE id=3")
    conn.commit()
    assert audit.verify_chain(conn).first_break_id == 3


def test_deleted_record_breaks_link(conn):
    _fill(conn)
    conn.execute("DELETE FROM audit_log WHERE id=3")
    conn.commit()
    rep = audit.verify_chain(conn)
    assert not rep.valid
    assert "LINK_BROKEN" in {b.kind for b in rep.breaks}


def test_recomputing_only_own_hash_still_breaks_next_link(conn):
    """A smart attacker who fixes the edited row's own hash is still caught
    because the NEXT record's prev_hash no longer matches."""
    _fill(conn)
    r = conn.execute("SELECT * FROM audit_log WHERE id=3").fetchone()
    new_payload = json.dumps({"forged": True})
    new_hash = audit.compute_record_hash(r["recorded_at"], r["actor"], r["action"],
                                         r["subject"], new_payload, r["prev_hash"])
    conn.execute("UPDATE audit_log SET payload_json=?, record_hash=? WHERE id=3",
                 (new_payload, new_hash))
    conn.commit()
    rep = audit.verify_chain(conn)
    assert not rep.valid
    assert rep.breaks[0].record_id == 4 and rep.breaks[0].kind == "LINK_BROKEN"


def test_reordered_records_detected(conn):
    _fill(conn, 4)
    # swap records 3 and 4 via a temporary id
    conn.execute("UPDATE audit_log SET id=99 WHERE id=3")
    conn.execute("UPDATE audit_log SET id=3 WHERE id=4")
    conn.execute("UPDATE audit_log SET id=4 WHERE id=99")
    conn.commit()
    assert not audit.verify_chain(conn).valid


def test_empty_log_is_reported_not_crashed(tmp_path):
    c = connect(tmp_path / "e.db")
    c.executescript("CREATE TABLE audit_log (id INTEGER PRIMARY KEY, recorded_at TEXT,"
                    " actor TEXT, action TEXT, subject TEXT, payload_json TEXT,"
                    " prev_hash TEXT, record_hash TEXT);")
    rep = audit.verify_chain(c)
    assert not rep.valid and rep.breaks[0].kind == "MISSING_GENESIS"


def test_demonstration_does_not_touch_real_log(conn):
    _fill(conn)
    before = [dict(r) for r in audit.fetch_chain(conn)]
    demo = audit.demonstrate_tamper(conn)
    assert demo["ok"] and demo["detected_modification"] and demo["detected_deletion"]
    assert before == [dict(r) for r in audit.fetch_chain(conn)]
    assert audit.verify_chain(conn).valid


def test_demonstration_needs_two_records(conn):
    assert audit.demonstrate_tamper(conn)["ok"] is False


def test_canonical_payload_is_order_independent(conn):
    a = audit.append_record(conn, "x", "A", {"b": 1, "a": 2})
    b = audit.append_record(conn, "x", "A", {"a": 2, "b": 1})
    assert a["payload_json"] == b["payload_json"]


def test_field_separator_prevents_concat_collision():
    h1 = audit.compute_record_hash("t", "ab", "c", None, "{}", "p")
    h2 = audit.compute_record_hash("t", "a", "bc", None, "{}", "p")
    assert h1 != h2
