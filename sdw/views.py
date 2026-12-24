"""Authenticated application views: vault, scans, evidence, audit, system."""
from __future__ import annotations

import io
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

from flask import (Blueprint, abort, current_app, flash, g, jsonify, redirect,
                   render_template, request, send_file, url_for)
from PIL import Image

from sdw import audit, scan as scanmod
from sdw.auth import login_required
from sdw.live import resolve_candidate
from sdw.config import (BENCH_RESULTS_DIR, CORPUS_MANIFEST, DEEPFAKE_THRESHOLD,
                        MODEL_PROVENANCE_PATH, MPI_RANKS, REPORT_DIR,
                        SIMILARITY_THRESHOLD, THUMB_DIR, VAULT_DIR)
from sdw.db import get_db
from sdw.exif_forensics import extract_exif_from_bytes
from sdw.fingerprint import fingerprint_bytes, sha256_bytes
from sdw.nccia import NCCIA_PORTAL_URL, build_handoff, consent_statement
from sdw.security import (ValidationError, VaultError, decrypt_from_vault,
                          encrypt_to_vault, validate_image_upload)
from sdw.sources import CATEGORIES, CATEGORY_LABELS, SOURCES
from sdw_mpi.protocol import confidence_band

bp = Blueprint("views", __name__)

RANK_CHOICES = (1, 2, 4, 8)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _own_image(uid: str):
    row = get_db().execute(
        "SELECT * FROM images WHERE image_uid = ? AND owner_id = ?",
        (uid, g.user["id"])).fetchone()
    if row is None:
        abort(404, description="Image not found.")
    return row


def _own_scan(uid: str):
    row = get_db().execute(
        "SELECT s.*, i.image_uid, i.original_name FROM scans s "
        "JOIN images i ON i.id = s.image_id "
        "WHERE s.scan_uid = ? AND s.owner_id = ?",
        (uid, g.user["id"])).fetchone()
    if row is None:
        abort(404, description="Scan not found.")
    return row


def _own_bundle(uid: str):
    row = get_db().execute(
        "SELECT b.*, s.scan_uid FROM evidence_bundles b "
        "JOIN scans s ON s.id = b.scan_id "
        "WHERE b.bundle_uid = ? AND b.owner_id = ?",
        (uid, g.user["id"])).fetchone()
    if row is None:
        abort(404, description="Evidence package not found.")
    return row


# ---------------------------------------------------------------------------
# Landing / dashboard
# ---------------------------------------------------------------------------
@bp.route("/")
def index():
    if g.user:
        return redirect(url_for("views.dashboard"))
    return render_template("landing.html")


@bp.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    images = db.execute(
        "SELECT * FROM images WHERE owner_id=? ORDER BY id DESC",
        (g.user["id"],)).fetchall()
    scans = db.execute(
        "SELECT s.*, i.image_uid, i.original_name FROM scans s "
        "JOIN images i ON i.id=s.image_id WHERE s.owner_id=? "
        "ORDER BY s.id DESC LIMIT 8", (g.user["id"],)).fetchall()
    return render_template(
        "dashboard.html", images=images, scans=scans,
        corpus=scanmod.corpus_summary(), mpi_ok=scanmod.mpi_available(),
        live_sources=livemod_status())


# ---------------------------------------------------------------------------
# Vault: upload, view, verify, download, delete
# ---------------------------------------------------------------------------
@bp.route("/images/upload", methods=["POST"])
@login_required
def upload():
    db = get_db()
    files = [f for f in request.files.getlist("image") if f and f.filename]
    if not files:
        flash("Choose at least one image to upload.", "error")
        return redirect(url_for("views.dashboard"))

    last_uid = None
    for f in files[:10]:
        try:
            data = f.read()
            v = validate_image_upload(f.filename, data)
            fp = fingerprint_bytes(data)
            dup = db.execute(
                "SELECT image_uid FROM images WHERE owner_id=? AND sha256=?",
                (g.user["id"], fp.sha256)).fetchone()
            if dup:
                raise ValidationError(
                    f"'{f.filename}' is byte-identical to an image you already "
                    f"registered ({dup['image_uid']}).")

            uid = "IMG-" + secrets.token_hex(6).upper()
            obj = secrets.token_hex(16) + ".bin"
            encrypt_to_vault(data, VAULT_DIR / obj)

            # Thumbnails of private images are private too: store encrypted.
            thumb_obj = "t_" + obj
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert("RGB")
                im.thumbnail((360, 360))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=82)
            encrypt_to_vault(buf.getvalue(), THUMB_DIR / thumb_obj)

            exif = extract_exif_from_bytes(data)
            safe_name = Path(f.filename).name[:120]
            db.execute(
                """INSERT INTO images (owner_id, image_uid, original_name,
                     sha256, phash, width, height, pillow_format, mode,
                     size_bytes, vault_object, thumb_object, exif_json,
                     registered_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (g.user["id"], uid, safe_name, fp.sha256, fp.phash_hex,
                 fp.width, fp.height, fp.pillow_format, fp.mode,
                 fp.size_bytes, obj, thumb_obj,
                 json.dumps(exif.to_dict(include_sensitive=False)), _now()))
            db.commit()
            audit.append_record(db, actor=g.user["username"],
                                action="IMAGE_REGISTERED", subject=uid,
                                payload={"sha256": fp.sha256,
                                         "phash": fp.phash_hex,
                                         "size_bytes": fp.size_bytes,
                                         "dimensions": f"{fp.width}x{fp.height}",
                                         "stored_encrypted": True})
            flash(f"Registered {safe_name} as {uid}.", "success")
            last_uid = uid
        except ValidationError as exc:
            flash(str(exc), "error")
    if len(files) == 1 and last_uid:
        return redirect(url_for("views.image_detail", uid=last_uid))
    return redirect(url_for("views.dashboard"))


@bp.route("/images/<uid>")
@login_required
def image_detail(uid):
    img = _own_image(uid)
    scans = get_db().execute(
        "SELECT * FROM scans WHERE image_id=? ORDER BY id DESC", (img["id"],)
    ).fetchall()
    exif = json.loads(img["exif_json"] or "{}")
    return render_template("image_detail.html", img=img, scans=scans, exif=exif)


@bp.route("/images/<uid>/thumb")
@login_required
def image_thumb(uid):
    img = _own_image(uid)
    try:
        data = decrypt_from_vault(THUMB_DIR / img["thumb_object"])
    except VaultError:
        abort(404, description="Thumbnail unavailable.")
    return send_file(io.BytesIO(data), mimetype="image/jpeg")


@bp.route("/images/<uid>/download")
@login_required
def image_download(uid):
    img = _own_image(uid)
    try:
        data = decrypt_from_vault(VAULT_DIR / img["vault_object"])
    except VaultError as exc:
        abort(500, description=str(exc))
    audit.append_record(get_db(), actor=g.user["username"],
                        action="IMAGE_ORIGINAL_DOWNLOADED", subject=uid)
    return send_file(io.BytesIO(data), as_attachment=True,
                     download_name=img["original_name"])


@bp.route("/images/<uid>/verify", methods=["POST"])
@login_required
def image_verify(uid):
    """Re-hash the decrypted original and compare with the registered SHA-256."""
    img = _own_image(uid)
    db = get_db()
    try:
        data = decrypt_from_vault(VAULT_DIR / img["vault_object"])
        actual = sha256_bytes(data)
        ok = actual == img["sha256"]
        detail = ""
    except VaultError as exc:
        actual, ok, detail = "", False, str(exc)
    audit.append_record(db, actor=g.user["username"],
                        action="IMAGE_INTEGRITY_CHECK", subject=uid,
                        payload={"registered_sha256": img["sha256"],
                                 "recomputed_sha256": actual, "match": ok,
                                 "detail": detail})
    if ok:
        flash("Integrity verified: the stored original still hashes to "
              f"{img['sha256'][:16]}... exactly as registered.", "success")
    else:
        flash("INTEGRITY FAILURE: the stored original no longer matches its "
              f"registered SHA-256. {detail}", "error")
    return redirect(url_for("views.image_detail", uid=uid))


@bp.route("/images/<uid>/delete", methods=["POST"])
@login_required
def image_delete(uid):
    """Permanent deletion: ciphertext, thumbnail, scans, reports."""
    img = _own_image(uid)
    db = get_db()
    scan_rows = db.execute("SELECT id, scan_uid FROM scans WHERE image_id=?",
                           (img["id"],)).fetchall()
    bundles = []
    for s in scan_rows:
        bundles += db.execute(
            "SELECT bundle_uid, pdf_object FROM evidence_bundles WHERE scan_id=?",
            (s["id"],)).fetchall()
    for b in bundles:
        for suffix in (".pdf", ".meta.json", ".handoff.json"):
            (REPORT_DIR / f"{b['bundle_uid']}{suffix}").unlink(missing_ok=True)
    for name, base in ((img["vault_object"], VAULT_DIR),
                       (img["thumb_object"], THUMB_DIR)):
        if name:
            (base / name).unlink(missing_ok=True)
    import shutil
    from sdw.config import SCAN_DIR
    for s in scan_rows:
        shutil.rmtree(SCAN_DIR / s["scan_uid"], ignore_errors=True)

    db.execute("DELETE FROM images WHERE id=?", (img["id"],))
    db.commit()
    # The chain keeps a hash-only record that deletion happened.
    audit.append_record(db, actor=g.user["username"], action="IMAGE_DELETED",
                        subject=uid, payload={
                            "sha256": img["sha256"],
                            "scans_removed": len(scan_rows),
                            "evidence_packages_removed": len(bundles)})
    flash(f"{uid} and everything derived from it were permanently deleted.",
          "success")
    return redirect(url_for("views.dashboard"))


# ---------------------------------------------------------------------------
# Scans
# ---------------------------------------------------------------------------
@bp.route("/scan/new")
@login_required
def scan_new():
    db = get_db()
    images = db.execute("SELECT * FROM images WHERE owner_id=? ORDER BY id DESC",
                        (g.user["id"],)).fetchall()
    if not images:
        flash("Register an image before scanning.", "info")
        return redirect(url_for("views.dashboard"))
    selected = request.args.get("image") or images[0]["image_uid"]
    grouped = {c: [s for s in SOURCES if s.category == c] for c in CATEGORIES}
    return render_template(
        "scan_new.html", images=images, selected=selected, grouped=grouped,
        labels=CATEGORY_LABELS, rank_choices=RANK_CHOICES,
        default_ranks=MPI_RANKS if MPI_RANKS in RANK_CHOICES else 4,
        sim_default=SIMILARITY_THRESHOLD, df_default=DEEPFAKE_THRESHOLD,
        corpus=scanmod.corpus_summary(), mpi_ok=scanmod.mpi_available(),
        live_sources=livemod_status())


def livemod_status():
    from sdw import live as livemod
    return livemod.source_status()


def _method(row) -> str | None:
    """Matcher recorded for a stored match (None = legacy 64-bit rule)."""
    m = row["match_method"]
    return None if m in (None, "CLASSIC") else m


@bp.route("/scan/start", methods=["POST"])
@login_required
def scan_start():
    img = _own_image(request.form.get("image_uid", ""))
    mode = request.form.get("mode", "GENERAL")
    live_request = None
    if request.form.get("scan_type") == "live":
        from sdw import live as livemod
        try:
            live_request = livemod.parse_request(
                request.form.getlist("live_sources"),
                request.form.get("keywords", ""), request.form.get("page_urls", ""),
                request.form.get("public_image_url", ""),
                request.form.get("tineye_consent") == "on",
                request.form.get("max_candidates", type=int))
        except livemod.LiveError as exc:
            flash(str(exc), "error")
            return redirect(url_for("views.scan_new", image=img["image_uid"]))
        mode = "LIVE"
    try:
        result = scanmod.start_scan(
            g.user["id"], g.user["username"], img, mode,
            categories=request.form.getlist("categories"),
            source_ids=request.form.getlist("source_ids"),
            ranks=request.form.get("ranks", type=int),
            similarity_threshold=request.form.get("similarity_threshold", type=int),
            deepfake_threshold=request.form.get("deepfake_threshold", type=int),
            matcher=request.form.get("matcher", "multistage"),
            live_request=live_request,
            db_path=current_app.config["DATABASE"])
    except scanmod.ScanError as exc:
        flash(str(exc), "error")
        return redirect(url_for("views.scan_new", image=img["image_uid"]))
    return redirect(url_for("views.scan_view", uid=result["scan_uid"]))


@bp.route("/scan/<uid>/progress")
@login_required
def scan_progress(uid):
    _own_scan(uid)
    prog = scanmod.scan_progress(uid)
    if prog["status"] == "UNKNOWN":      # not live: report the stored status
        row = _own_scan(uid)
        prog["status"] = row["status"]
        prog["percent"] = 100.0 if row["status"] == "COMPLETE" else prog["percent"]
        prog["error"] = row["error_message"]
    return jsonify(prog)


@bp.route("/scan/<uid>")
@login_required
def scan_view(uid):
    scan = _own_scan(uid)
    if scan["status"] in ("QUEUED", "RUNNING"):
        return render_template("scan_running.html", scan=scan,
                               scope=json.loads(scan["scope_json"]))
    db = get_db()
    scope = json.loads(scan["scope_json"] or "{}")
    info = json.loads(scan["rank_stats_json"] or "{}")
    rows = db.execute(
        """SELECT m.*, d.model_name, d.model_version, d.likelihood,
                  d.classification, d.threshold_used, d.compute_backend,
                  d.preprocess_backend, d.device_name
             FROM matches m LEFT JOIN detections d ON d.match_id=m.id
            WHERE m.scan_id=? ORDER BY m.exact_match DESC, m.similarity DESC""",
        (scan["id"],)).fetchall()
    matches = []
    for r in rows:
        d = dict(r)
        d["band"] = confidence_band(r["similarity"], bool(r["exact_match"]),
                                    _method(r), r["inliers"] or 0)
        matches.append(d)

    by_cat = {c: 0 for c in CATEGORIES}
    for m in matches:
        by_cat[m["source_category"]] = by_cat.get(m["source_category"], 0) + 1

    bundles = db.execute("SELECT * FROM evidence_bundles WHERE scan_id=? "
                         "ORDER BY id DESC", (scan["id"],)).fetchall()
    return render_template(
        "scan_results.html", scan=scan, scope=scope, info=info,
        matches=matches, by_cat=by_cat, labels=CATEGORY_LABELS,
        unavailable=json.loads(scan["sources_unavailable"] or "[]"),
        bundles=bundles, df_threshold=(matches[0]["threshold_used"]
                                       if matches and matches[0]["threshold_used"]
                                       is not None else DEEPFAKE_THRESHOLD))


@bp.route("/match/<int:mid>")
@login_required
def match_detail(mid):
    db = get_db()
    m = db.execute(
        """SELECT m.*, d.model_name, d.model_version, d.likelihood,
                  d.classification, d.threshold_used, d.compute_backend,
                  d.preprocess_backend, d.device_name, d.preprocess_ms,
                  d.inference_ms, d.h2d_ms, d.d2h_ms, d.notes AS det_notes,
                  s.scan_uid, s.owner_id, i.image_uid, i.original_name,
                  i.sha256 AS q_sha, i.phash AS q_phash
             FROM matches m
             JOIN scans s ON s.id=m.scan_id
             JOIN images i ON i.id=s.image_id
             LEFT JOIN detections d ON d.match_id=m.id
            WHERE m.id=? AND s.owner_id=?""", (mid, g.user["id"])).fetchone()
    if m is None:
        abort(404, description="Match not found.")
    from sdw.exif_forensics import extract_exif
    rep = extract_exif(resolve_candidate(m["candidate_path"]))
    return render_template("match_detail.html", m=m, exif=rep.to_dict(False),
                           gps_summary=rep.gps_summary,
                           band=confidence_band(m["similarity"],
                                                bool(m["exact_match"]),
                                                _method(m), m["inliers"] or 0))


@bp.route("/match/<int:mid>/image")
@login_required
def match_image(mid):
    row = get_db().execute(
        "SELECT m.candidate_path FROM matches m JOIN scans s ON s.id=m.scan_id "
        "WHERE m.id=? AND s.owner_id=?", (mid, g.user["id"])).fetchone()
    if row is None:
        abort(404)
    try:
        path = resolve_candidate(row["candidate_path"])   # traversal-guarded
    except ValueError:
        abort(404)
    if not path.is_file():
        abort(404)
    return send_file(path)


# ---------------------------------------------------------------------------
# Evidence package + simulated NCCIA handoff
# ---------------------------------------------------------------------------
@bp.route("/scan/<uid>/evidence", methods=["POST"])
@login_required
def evidence_generate(uid):
    from sdw.evidence import EvidenceError, generate_evidence_pdf
    scan = _own_scan(uid)
    try:
        res = generate_evidence_pdf(get_db(), scan["id"], g.user["username"])
    except EvidenceError as exc:
        flash(str(exc), "error")
        return redirect(url_for("views.scan_view", uid=uid))
    flash("Evidence package generated.", "success")
    return redirect(url_for("views.evidence_view", uid=res["bundle_uid"]))


@bp.route("/evidence/<uid>")
@login_required
def evidence_view(uid):
    b = _own_bundle(uid)
    meta_path = REPORT_DIR / f"{uid}.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    has_gps = bool(meta.get("has_gps"))
    handoff = None
    hp = REPORT_DIR / f"{uid}.handoff.json"
    if hp.exists():
        handoff = json.loads(hp.read_text())
    return render_template(
        "evidence.html", b=b, meta=meta, handoff=handoff,
        consent=consent_statement(b["match_count"], has_gps),
        portal=NCCIA_PORTAL_URL)


@bp.route("/evidence/<uid>/download")
@login_required
def evidence_download(uid):
    b = _own_bundle(uid)
    path = REPORT_DIR / b["pdf_object"]
    if not path.is_file():
        abort(404, description="The PDF file is missing from disk.")
    from sdw.fingerprint import sha256_file
    if sha256_file(path) != b["pdf_sha256"]:
        abort(500, description="The evidence PDF no longer matches the SHA-256 "
                               "recorded when it was generated. It has been "
                               "modified and will not be served.")
    audit.append_record(get_db(), actor=g.user["username"],
                        action="EVIDENCE_PACKAGE_DOWNLOADED", subject=uid,
                        payload={"pdf_sha256": b["pdf_sha256"]})
    return send_file(path, as_attachment=True,
                     download_name=f"SecureDigitalWallet-{uid}.pdf",
                     mimetype="application/pdf")


@bp.route("/evidence/<uid>/nccia", methods=["POST"])
@login_required
def nccia_report(uid):
    """Record user consent and hand off. Nothing is transmitted anywhere."""
    b = _own_bundle(uid)
    if request.form.get("consent") != "yes":
        flash("You must review the statement and tick the consent box before "
              "continuing. Nothing has been recorded.", "error")
        return redirect(url_for("views.evidence_view", uid=uid))
    meta_path = REPORT_DIR / f"{uid}.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    h = build_handoff(uid, b["scan_uid"], g.user["username"], b["match_count"],
                      bool(meta.get("has_gps")), b["pdf_sha256"])
    (REPORT_DIR / f"{uid}.handoff.json").write_text(json.dumps(h, indent=1))
    db = get_db()
    db.execute("UPDATE evidence_bundles SET nccia_consent_at=?, "
               "nccia_reference=?, nccia_status=? WHERE id=?",
               (h["consent_recorded_at"], h["reference"], h["status"], b["id"]))
    db.commit()
    audit.append_record(db, actor=g.user["username"],
                        action="NCCIA_HANDOFF_SIMULATED", subject=uid,
                        payload={"reference": h["reference"],
                                 "transmitted": False,
                                 "pdf_sha256": b["pdf_sha256"],
                                 "user_consented": True})
    flash("Consent recorded. Nothing was transmitted - see the next steps below.",
          "success")
    return redirect(url_for("views.evidence_view", uid=uid))


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------
@bp.route("/audit")
@login_required
def audit_view():
    db = get_db()
    report = audit.verify_chain(db)
    rows = db.execute(
        "SELECT * FROM audit_log WHERE actor IN (?, 'system') "
        "ORDER BY id DESC LIMIT 200", (g.user["username"],)).fetchall()
    return render_template(
        "audit.html", report=report, rows=rows,
        break_ids={b.record_id for b in report.breaks},
        demo=None)


@bp.route("/audit/demo-tamper", methods=["POST"])
@login_required
def audit_demo():
    db = get_db()
    demo = audit.demonstrate_tamper(db, request.form.get("record_id", type=int))
    audit.append_record(db, actor=g.user["username"],
                        action="AUDIT_TAMPER_DEMONSTRATION", subject="audit_log",
                        payload={"on_copy_only": True,
                                 "detected": demo.get("detected_modification")})
    report = audit.verify_chain(db)
    rows = db.execute(
        "SELECT * FROM audit_log WHERE actor IN (?, 'system') "
        "ORDER BY id DESC LIMIT 200", (g.user["username"],)).fetchall()
    return render_template("audit.html", report=report, rows=rows,
                           break_ids={b.record_id for b in report.breaks},
                           demo=demo)


# ---------------------------------------------------------------------------
# System / evidence of execution
# ---------------------------------------------------------------------------
@bp.route("/system")
@login_required
def system():
    from sdw_cuda.preprocess import (REDUCE_BLOCK, THREADS_PER_BLOCK, device_report,
                                     grid_for)
    import torch
    from sdw.config import FORENSIC_GRID, MODEL_INPUT_SIZE
    prov = {}
    if MODEL_PROVENANCE_PATH.exists():
        prov = json.loads(MODEL_PROVENANCE_PATH.read_text())
    mpi_lib = None
    try:
        from mpi4py import MPI
        mpi_lib = MPI.Get_library_version().strip().splitlines()[0]
    except Exception as exc:                          # noqa: BLE001
        mpi_lib = f"mpi4py unavailable: {exc}"
    return render_template(
        "system.html", gpu=device_report(), prov=prov, mpi_lib=mpi_lib,
        mpi_ok=scanmod.mpi_available(), torch_ver=torch.__version__,
        torch_cuda=torch.cuda.is_available(), torch_cuda_build=torch.version.cuda,
        grid_resize=grid_for(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
        grid_map=(FORENSIC_GRID, FORENSIC_GRID), block=THREADS_PER_BLOCK,
        block_reduce=REDUCE_BLOCK, corpus=scanmod.corpus_summary())


_BENCH_FILES = {"mpi_scaling.png", "cuda_vs_cpu.png", "load_balance.png",
                "communication.png"}


@bp.route("/benchmarks")
@login_required
def benchmarks():
    def _load(name):
        p = BENCH_RESULTS_DIR / name
        return json.loads(p.read_text()) if p.exists() else None
    return render_template(
        "benchmarks.html", mpi=_load("mpi_benchmark.json"),
        gpu=_load("cuda_benchmark.json"), corr=_load("correctness.json"),
        graphs=[g_ for g_ in sorted(_BENCH_FILES)
                if (BENCH_RESULTS_DIR / g_).exists()])


@bp.route("/benchmarks/graph/<name>")
@login_required
def benchmark_graph(name):
    if name not in _BENCH_FILES or not (BENCH_RESULTS_DIR / name).exists():
        abort(404)
    return send_file(BENCH_RESULTS_DIR / name, mimetype="image/png")
