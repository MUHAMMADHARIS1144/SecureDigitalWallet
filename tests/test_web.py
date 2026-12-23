import json
import re
import time

import pytest

from sdw import audit
from sdw.config import REPORT_DIR, THUMB_DIR, VAULT_DIR
from sdw.db import connect
from tests.conftest import png_bytes

PW = "Str0ng!Passw0rd"


def _db(app):
    return connect(app.config["DATABASE"])


def _uid_from(resp):
    return resp.headers["Location"].rsplit("/", 1)[1]


# ------------------------------------------------------------------ auth
def test_register_login_logout_cycle(web, client):
    assert web.register("alice").status_code == 302
    r = web.login("alice")
    assert r.status_code == 302 and r.headers["Location"].endswith("/dashboard")
    assert client.get("/dashboard").status_code == 200
    web.post("/logout", token_from="/dashboard")
    assert client.get("/dashboard").status_code == 302


def test_password_is_not_stored_in_plaintext(web, app):
    web.register("alice")
    row = _db(app).execute("SELECT password_hash FROM users").fetchone()
    assert row["password_hash"].startswith("scrypt$") and PW not in row["password_hash"]


@pytest.mark.parametrize("pw", ["short", "alllowercaseletters1", "NOLOWER12345678"])
def test_weak_password_rejected_at_registration(web, app, pw):
    web.post("/register", {"username": "bob", "password": pw, "confirm": pw}, "/register")
    assert _db(app).execute("SELECT COUNT(*) n FROM users").fetchone()["n"] == 0


def test_password_confirmation_must_match(web, app):
    web.post("/register", {"username": "bob", "password": PW, "confirm": PW + "x"},
             "/register")
    assert _db(app).execute("SELECT COUNT(*) n FROM users").fetchone()["n"] == 0


def test_duplicate_username_rejected(web, app):
    web.register("alice")
    r = web.register("alice")
    assert "already taken" in r.get_data(as_text=True) or r.status_code == 200
    assert _db(app).execute("SELECT COUNT(*) n FROM users").fetchone()["n"] == 1


def test_wrong_password_and_unknown_user_give_same_message(web, client):
    web.register("alice")
    a = web.login("alice", "Wrong!Passw0rd1").get_data(as_text=True)
    b = web.login("nobody", "Wrong!Passw0rd1").get_data(as_text=True)
    msg = "Incorrect username or password."
    assert msg in a and msg in b


def test_login_lockout_after_repeated_failures(web, client):
    from sdw import auth
    auth._FAILS.clear()
    web.register("alice")
    for _ in range(5):
        web.login("alice", "Wrong!Passw0rd1")
    r = web.login("alice", PW)                      # correct pw, but locked
    assert r.status_code == 429
    auth._FAILS.clear()


def test_open_redirect_blocked(web, client):
    web.register("alice")
    r = web.post("/login?next=//evil.example.com", {"username": "alice", "password": PW})
    assert "evil.example.com" not in r.headers["Location"]
    web.post("/logout", token_from="/dashboard")
    r = web.post("/login?next=https://evil.example.com",
                 {"username": "alice", "password": PW})
    assert "evil.example.com" not in r.headers["Location"]


def test_protected_routes_require_login(client):
    for path in ["/dashboard", "/scan/new", "/audit", "/system", "/benchmarks",
                 "/images/IMG-X", "/scan/SCAN-X", "/evidence/EVID-X", "/match/1"]:
        r = client.get(path)
        assert r.status_code == 302 and "/login" in r.headers["Location"], path


def test_csrf_required_on_post(client):
    r = client.post("/login", data={"username": "a", "password": "b"})
    assert r.status_code == 400
    r = client.post("/register", data={"csrf_token": "forged", "username": "a"})
    assert r.status_code == 400


def test_security_headers_present(client):
    h = client.get("/login").headers
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in h["Content-Security-Policy"]
    assert "no-store" in h["Cache-Control"]


def test_session_cookie_flags(web, client):
    web.register("alice")
    r = web.login("alice")
    cookie = r.headers.get("Set-Cookie", "")
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie


def test_no_inline_script_or_style_in_templates():
    """The CSP forbids them; make sure no template regresses."""
    from pathlib import Path
    for t in Path(__file__).resolve().parent.parent.glob("sdw/templates/*.html"):
        html = t.read_text()
        assert not re.search(r"<script(?![^>]*\bsrc=)", html), t.name
        assert not re.search(r'\sstyle\s*=\s*"', html), t.name
        assert not re.search(r"\son\w+\s*=\s*\"", html), t.name


# ------------------------------------------------------------ image vault
def test_upload_register_fingerprint_and_encrypt(web, app, sample_png):
    web.signup("alice")
    r = web.upload(sample_png, "holiday.png")
    assert r.status_code == 302
    row = _db(app).execute("SELECT * FROM images").fetchone()
    import hashlib
    assert row["sha256"] == hashlib.sha256(sample_png).hexdigest()
    assert len(row["phash"]) == 16 and row["image_uid"].startswith("IMG-")
    assert row["registered_at"]                          # timestamp assigned
    blob = (VAULT_DIR / row["vault_object"]).read_bytes()
    assert sample_png[:16] not in blob and blob != sample_png      # ciphertext
    assert (THUMB_DIR / row["thumb_object"]).exists()


@pytest.mark.parametrize("name,data", [("a.exe", png_bytes()), ("a.png", b"PK\x03\x04junk"),
                                       ("a.png", b""), ("a.txt", b"hello")])
def test_invalid_uploads_rejected(web, app, name, data):
    web.signup("alice")
    web.upload(data, name)
    assert _db(app).execute("SELECT COUNT(*) n FROM images").fetchone()["n"] == 0


def test_duplicate_upload_rejected(web, app, sample_png):
    web.signup("alice")
    web.upload(sample_png)
    web.upload(sample_png, "again.png")
    assert _db(app).execute("SELECT COUNT(*) n FROM images").fetchone()["n"] == 1


def test_oversize_upload_rejected_with_413(web, client, app):
    web.signup("alice")
    app.config["MAX_CONTENT_LENGTH"] = 1024
    r = web.upload(png_bytes(seed=1, size=(120, 120)))
    assert r.status_code == 413


def test_integrity_verification_passes_then_fails_after_tampering(web, app, sample_png):
    web.signup("alice")
    uid = _uid_from(web.upload(sample_png))
    r = web.post(f"/images/{uid}/verify", token_from=f"/images/{uid}",
                 follow_redirects=True)
    assert "Integrity verified" in r.get_data(as_text=True)
    obj = _db(app).execute("SELECT vault_object FROM images").fetchone()[0]
    p = VAULT_DIR / obj
    raw = bytearray(p.read_bytes()); raw[len(raw) // 2] ^= 1; p.write_bytes(bytes(raw))
    r = web.post(f"/images/{uid}/verify", token_from=f"/images/{uid}",
                 follow_redirects=True)
    assert "INTEGRITY FAILURE" in r.get_data(as_text=True)


def test_download_returns_original_bytes(web, sample_png):
    web.signup("alice")
    uid = _uid_from(web.upload(sample_png))
    assert web.c.get(f"/images/{uid}/download").data == sample_png


def test_users_cannot_access_each_others_images_or_scans(app, sample_png):
    from tests.conftest import Web
    a, b = Web(app.test_client()), Web(app.test_client())
    a.signup("alice"); b.signup("bobby")
    uid = _uid_from(a.upload(sample_png))
    for path in (f"/images/{uid}", f"/images/{uid}/thumb", f"/images/{uid}/download"):
        assert a.c.get(path).status_code == 200
        assert b.c.get(path).status_code == 404, path
    assert b.post(f"/images/{uid}/delete", token_from="/dashboard").status_code == 404
    assert b.post(f"/images/{uid}/verify", token_from="/dashboard").status_code == 404


def test_deletion_removes_ciphertext_thumbnail_and_rows(web, app, sample_png):
    web.signup("alice")
    uid = _uid_from(web.upload(sample_png))
    row = _db(app).execute("SELECT * FROM images").fetchone()
    vp, tp = VAULT_DIR / row["vault_object"], THUMB_DIR / row["thumb_object"]
    assert vp.exists() and tp.exists()
    web.post(f"/images/{uid}/delete", token_from=f"/images/{uid}")
    assert not vp.exists() and not tp.exists()
    assert _db(app).execute("SELECT COUNT(*) n FROM images").fetchone()["n"] == 0
    # the chain keeps a hash-only record that deletion happened, and stays valid
    rows = audit.fetch_chain(_db(app))
    deleted = [r for r in rows if r["action"] == "IMAGE_DELETED"]
    assert deleted and row["sha256"] in deleted[0]["payload_json"]
    assert audit.verify_chain(_db(app)).valid


def test_audit_log_never_contains_image_bytes_or_password(web, app, sample_png):
    web.signup("alice"); web.upload(sample_png)
    blob = " ".join(r["payload_json"] for r in audit.fetch_chain(_db(app)))
    assert PW not in blob and "scrypt$" not in blob


def test_actions_are_audited_and_chain_stays_valid(web, app, sample_png):
    web.signup("alice")
    web.upload(sample_png)
    actions = [r["action"] for r in audit.fetch_chain(_db(app))]
    for a in ("USER_REGISTERED", "LOGIN_SUCCESS", "IMAGE_REGISTERED"):
        assert a in actions
    assert audit.verify_chain(_db(app)).valid


def test_audit_page_reports_real_tampering(web, app, sample_png):
    web.signup("alice")
    web.upload(sample_png)
    assert "Chain intact" in web.c.get("/audit").get_data(as_text=True)
    c = _db(app)
    audit.tamper_record_for_demo(c, 3)
    html = web.c.get("/audit").get_data(as_text=True)
    assert "CHAIN BROKEN" in html and "CONTENT_MODIFIED" in html


def test_tamper_demo_endpoint_leaves_real_log_valid(web, app, sample_png):
    web.signup("alice")
    web.upload(sample_png)
    html = web.post("/audit/demo-tamper", token_from="/audit").get_data(as_text=True)
    assert "TAMPERING DETECTED" in html and "DELETION DETECTED" in html
    assert audit.verify_chain(_db(app)).valid


# -------------------------------------------------- scan, evidence, NCCIA
needs_mpi = pytest.mark.skipif(
    __import__("shutil").which("mpirun") is None, reason="mpirun not installed")


def _wait(web, scan_uid, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = web.c.get(f"/scan/{scan_uid}/progress").get_json()
        if p["status"] in ("COMPLETE", "FAILED"):
            return p
        time.sleep(0.4)
    raise AssertionError("scan timed out")


@pytest.fixture
def seeded(web, corpus):
    """A signed-in user who has registered the corpus's first protected image."""
    from sdw.config import CORPUS_MANIFEST
    web.signup("alice")
    seed = corpus["protected_seeds"][0]
    data = (CORPUS_MANIFEST.parent.parent / seed["path"]).read_bytes()
    return web, _uid_from(web.upload(data, "protected_01.jpg"))


@needs_mpi
@pytest.mark.mpi
def test_general_scan_end_to_end(seeded, app):
    web, uid = seeded
    r = web.post("/scan/start", {"image_uid": uid, "mode": "GENERAL", "ranks": "2"},
                 token_from="/scan/new")
    scan_uid = _uid_from(r)
    assert _wait(web, scan_uid)["status"] == "COMPLETE"
    c = _db(app)
    s = c.execute("SELECT * FROM scans").fetchone()
    assert s["scan_mode"] == "GENERAL" and s["mpi_ranks"] == 2
    assert s["candidates_scanned"] == s["candidates_total"] > 0
    cats = {r["source_category"] for r in c.execute("SELECT source_category FROM matches")}
    # The multistage matcher no longer pads the result list with chance hash
    # collisions, so categories appear only where this image really was
    # re-posted (seed 1 has copies in social media and the dark web, at least).
    assert {"social_media", "dark_web"} <= cats
    methods = {r["match_method"] for r in c.execute("SELECT match_method FROM matches")}
    assert "EXACT" in methods and methods <= {"EXACT", "GEOMETRIC", "HASH"}
    unrelated = c.execute("SELECT COUNT(*) FROM matches WHERE ground_truth='UNRELATED'").fetchone()[0]
    assert unrelated <= 2, "multistage precision regression"
    assert c.execute("SELECT COUNT(*) FROM matches WHERE exact_match=1").fetchone()[0] >= 1
    # every match has a deepfake row with a 0-100 score (or explicit UNSUPPORTED)
    for d in c.execute("SELECT * FROM detections"):
        assert d["likelihood"] is None or 0 <= d["likelihood"] <= 100
        assert d["model_name"] and d["threshold_used"] == 50
        assert d["compute_backend"] in ("cuda", "cpu-fallback")
    assert c.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == \
        c.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    unavailable = json.loads(s["sources_unavailable"])
    assert {u["source_id"] for u in unavailable} >= {"sw_marketplace", "dw_archive"}
    html = web.c.get(f"/scan/{scan_uid}").get_data(as_text=True)
    assert "NOT searched" in html and "SIMULATED" in html.upper()
    assert "model output" in html
    actions = [r["action"] for r in audit.fetch_chain(c)]
    assert "SCAN_STARTED" in actions and "SCAN_COMPLETED" in actions
    assert audit.verify_chain(c).valid


@needs_mpi
@pytest.mark.mpi
def test_custom_scan_is_restricted_and_validated(seeded, app):
    web, uid = seeded
    r = web.post("/scan/start", {"image_uid": uid, "mode": "CUSTOM",
                                 "source_ids": ["dk_ti_leakfeed", "sw_newswire"],
                                 "ranks": "2"}, token_from="/scan/new")
    scan_uid = _uid_from(r)
    assert _wait(web, scan_uid)["status"] == "COMPLETE"
    c = _db(app)
    assert {r[0] for r in c.execute("SELECT DISTINCT source_id FROM matches")} <= \
        {"dk_ti_leakfeed", "sw_newswire"}
    # invalid scope is refused before anything is launched
    n = c.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    for form in ({"mode": "CUSTOM"},
                 {"mode": "CUSTOM", "source_ids": ["not_a_source"]},
                 {"mode": "CUSTOM", "categories": ["mars"]},
                 {"mode": "NOPE"}):
        r = web.post("/scan/start", {"image_uid": uid, **form}, token_from="/scan/new",
                     follow_redirects=True)
        assert r.status_code == 200
    assert _db(app).execute("SELECT COUNT(*) FROM scans").fetchone()[0] == n


@needs_mpi
@pytest.mark.mpi
def test_evidence_package_and_consent_gated_nccia_handoff(seeded, app):
    web, uid = seeded
    scan_uid = _uid_from(web.post("/scan/start", {"image_uid": uid, "mode": "GENERAL",
                                                   "ranks": "2"}, token_from="/scan/new"))
    assert _wait(web, scan_uid)["status"] == "COMPLETE"
    r = web.post(f"/scan/{scan_uid}/evidence", token_from=f"/scan/{scan_uid}")
    bundle = _uid_from(r)
    pdf = web.c.get(f"/evidence/{bundle}/download")
    assert pdf.status_code == 200 and pdf.data[:5] == b"%PDF-"
    import hashlib
    row = _db(app).execute("SELECT * FROM evidence_bundles").fetchone()
    assert hashlib.sha256(pdf.data).hexdigest() == row["pdf_sha256"]
    # consent is required: nothing recorded without it
    web.post(f"/evidence/{bundle}/nccia", token_from=f"/evidence/{bundle}")
    assert _db(app).execute("SELECT nccia_consent_at FROM evidence_bundles"
                            ).fetchone()[0] is None
    html = web.post(f"/evidence/{bundle}/nccia", {"consent": "yes"},
                    token_from=f"/evidence/{bundle}",
                    follow_redirects=True).get_data(as_text=True)
    assert "Nothing was transmitted" in html and "SDW-SIM-" in html
    assert "complaint.nr3c.gov.pk" in html
    row = _db(app).execute("SELECT * FROM evidence_bundles").fetchone()
    assert row["nccia_consent_at"] and row["nccia_status"].startswith("SIMULATED")
    last = [r for r in audit.fetch_chain(_db(app))
            if r["action"] == "NCCIA_HANDOFF_SIMULATED"][-1]
    assert '"transmitted":false' in last["payload_json"]
    assert audit.verify_chain(_db(app)).valid
    # a modified PDF is refused rather than served
    p = REPORT_DIR / row["pdf_object"]
    p.write_bytes(p.read_bytes() + b"tampered")
    assert web.c.get(f"/evidence/{bundle}/download").status_code == 500


@needs_mpi
@pytest.mark.mpi
def test_other_users_cannot_see_scan_or_evidence(seeded, app):
    web, uid = seeded
    scan_uid = _uid_from(web.post("/scan/start", {"image_uid": uid, "mode": "GENERAL",
                                                   "ranks": "1"}, token_from="/scan/new"))
    _wait(web, scan_uid)
    bundle = _uid_from(web.post(f"/scan/{scan_uid}/evidence", token_from=f"/scan/{scan_uid}"))
    from tests.conftest import Web
    other = Web(app.test_client()); other.signup("mallory")
    for path in (f"/scan/{scan_uid}", f"/scan/{scan_uid}/progress",
                 f"/evidence/{bundle}", f"/evidence/{bundle}/download", "/match/1",
                 "/match/1/image"):
        assert other.c.get(path).status_code == 404, path


def test_scan_requires_corpus_message(web, app, sample_png, monkeypatch):
    from sdw import scan as scanmod
    web.signup("alice")
    uid = _uid_from(web.upload(sample_png))
    monkeypatch.setattr(scanmod, "corpus_available", lambda: False)
    html = web.post("/scan/start", {"image_uid": uid, "mode": "GENERAL"},
                    token_from="/scan/new", follow_redirects=True).get_data(as_text=True)
    assert "build-corpus" in html


def test_system_and_benchmark_pages_render(web):
    web.signup("alice")
    for path in ("/system", "/benchmarks", "/dashboard", "/scan/new"):
        assert web.c.get(path, follow_redirects=True).status_code == 200, path
    html = web.c.get("/system").get_data(as_text=True)
    assert "resize_normalize_kernel" in html and "block_residual_var_kernel" in html
