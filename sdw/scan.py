"""Scan orchestration: launch MPI, track progress, persist results.

The Flask process never imports ``mpi4py``. It writes a job file, spawns
``mpirun`` as a subprocess in a background thread, polls the per-rank progress
files, and when the job finishes it reads the result file, runs CUDA deepfake
detection over the qualifying matches, extracts EXIF metadata and writes
everything into SQLite plus the hash-linked audit log.

Keeping MPI in a subprocess is deliberate: ``MPI_Init`` is process-global and
cannot be safely re-entered inside a long-lived web worker, and it lets the
rank count change per scan.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sdw import audit
from sdw.config import (
    BASE_DIR, CORPUS_MANIFEST, DEEPFAKE_THRESHOLD, MPI_ALLOW_ROOT,
    MPI_RANKS, MPI_TIMEOUT_SECONDS, MPIRUN, SCAN_DIR, SIMILARITY_THRESHOLD,
    CORPUS_DATA_DIR,
)
from sdw.db import connect
from sdw.exif_forensics import extract_exif
from sdw.sources import ScopeError, resolve_scope

__all__ = [
    "start_scan", "scan_progress", "ScanError", "corpus_available",
    "corpus_summary", "mpi_available", "mpirun_command",
]

#: Guards against two scans writing the same SQLite rows at once.
_LOCK = threading.Lock()
#: scan_uid -> live state for the progress endpoint.
_LIVE: dict[str, dict[str, Any]] = {}


class ScanError(RuntimeError):
    """Raised when a scan cannot be started."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Environment probes
# ---------------------------------------------------------------------------
def corpus_available() -> bool:
    return CORPUS_MANIFEST.exists() and CORPUS_DATA_DIR.is_dir()


def corpus_summary() -> dict[str, Any]:
    if not CORPUS_MANIFEST.exists():
        return {"available": False}
    try:
        m = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {"available": False}
    return {
        "available": True,
        "generated_at": m.get("generated_at"),
        "seed": m.get("seed"),
        "notice": m.get("notice"),
        "counts": m.get("counts", {}),
    }


def mpi_available() -> bool:
    return shutil.which(MPIRUN) is not None


def mpirun_command(ranks: int, job_file: Path) -> list[str]:
    """Build the mpirun argv.

    ``--oversubscribe`` lets the demo run more ranks than physical cores, and
    ``--allow-run-as-root`` is required inside most containers. Both are
    opt-in through configuration rather than hard-coded.
    """
    cmd = [MPIRUN]
    if MPI_ALLOW_ROOT:
        cmd.append("--allow-run-as-root")
    cmd += ["--oversubscribe", "-n", str(int(ranks)),
            sys.executable, "-m", "sdw_mpi.search_worker", str(job_file)]
    return cmd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def start_scan(user_id: int, username: str, image_row: Any,
               mode: str, categories: list[str] | None = None,
               source_ids: list[str] | None = None,
               ranks: int | None = None,
               similarity_threshold: int | None = None,
               deepfake_threshold: int | None = None,
               matcher: str = "multistage",
               live_request: Any = None,
               db_path: str | None = None) -> dict[str, Any]:
    """Validate scope, create the scan row and launch MPI in the background.

    Returns the scan descriptor immediately; poll :func:`scan_progress`.
    """
    if live_request is None and not corpus_available():
        raise ScanError(
            "The authorized candidate corpus has not been built yet. Run:\n"
            "    python manage.py build-corpus"
        )
    if not mpi_available():
        raise ScanError(
            f"'{MPIRUN}' was not found on PATH, so no MPI scan can be "
            "launched. Install an MPI runtime (e.g. "
            "'sudo apt-get install -y openmpi-bin libopenmpi-dev')."
        )

    if live_request is not None:
        from sdw import live as livemod
        scope = {
            "mode": "LIVE",
            "categories": sorted({livemod.SOURCE_DEFS[x]["category"]
                                  for x in live_request.sources}),
            "source_ids": list(live_request.sources),
            "unavailable": [], "simulated": False, "live": True,
            "sources": [{"name": livemod.SOURCE_DEFS[x]["name"],
                         "category_label": "live public source"}
                        for x in live_request.sources],
            "queries": {"keywords": live_request.keywords,
                        "page_urls": live_request.page_urls,
                        "max_candidates": live_request.max_candidates},
            "coverage_label": (
                "LIVE scan: real public sources were queried at scan time. "
                "Only the sources and queries above were searched; no dark web, "
                "no private profiles. A no-match result does not prove the image "
                "appears nowhere."),
        }
    else:
        try:
            scope = resolve_scope(mode, categories, source_ids)
        except ScopeError as exc:
            raise ScanError(str(exc)) from exc

    ranks = int(ranks or MPI_RANKS)
    if ranks < 1 or ranks > 64:
        raise ScanError("MPI rank count must be between 1 and 64.")
    sim_thr = int(similarity_threshold or SIMILARITY_THRESHOLD)
    if not 0 <= sim_thr <= 100:
        raise ScanError("Similarity threshold must be between 0 and 100.")
    df_thr = int(deepfake_threshold or DEEPFAKE_THRESHOLD)
    if not 0 <= df_thr <= 100:
        raise ScanError("Deepfake threshold must be between 0 and 100.")

    scan_uid = "SCAN-" + secrets.token_hex(8).upper()
    work_dir = SCAN_DIR / scan_uid
    work_dir.mkdir(parents=True, exist_ok=True)
    job_file = work_dir / "job.json"
    result_file = work_dir / "result.json"
    progress_dir = work_dir / "progress"
    progress_dir.mkdir(exist_ok=True)

    from sdw_mpi.protocol import JobSpec, write_job

    # Multistage matching needs the query's derived profile (orientation
    # hashes + SIFT descriptors). Only that derived data is written to the
    # scan directory, never the decrypted image, and it is deleted afterwards.
    profile_path = ""
    if matcher == "multistage":
        try:
            from sdw import matching
            from sdw.security import decrypt_from_vault
            from sdw.config import VAULT_DIR
            import io
            from PIL import Image

            raw = decrypt_from_vault(VAULT_DIR / image_row["vault_object"])
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                profile = matching.QueryProfile.from_image(im)
            profile_path = str(work_dir / "query_profile.npz")
            Path(profile_path).write_bytes(matching.pack_query_profile(profile))
        except Exception as exc:                       # noqa: BLE001
            raise ScanError(
                f"Could not prepare the query for multistage matching: {exc}") from exc
    else:
        matcher = "classic"

    job_spec = JobSpec(
        scan_uid=scan_uid,
        query_sha256=image_row["sha256"],
        query_phash_hex=image_row["phash"],
        manifest_path=str(CORPUS_MANIFEST),
        source_ids=scope["source_ids"],
        similarity_threshold=sim_thr,
        result_path=str(result_file),
        progress_dir=str(progress_dir),
        scan_mode=scope["mode"],
        matcher=matcher,
        query_profile_path=profile_path,
    )
    live_query_bytes = None
    if live_request is None:
        write_job(job_spec, job_file)
    elif "live_tineye" in live_request.sources:
        from sdw.security import decrypt_from_vault
        from sdw.config import VAULT_DIR
        live_query_bytes = decrypt_from_vault(VAULT_DIR / image_row["vault_object"])

    conn = connect(db_path)
    try:
        cur = conn.execute(
            """INSERT INTO scans
                 (scan_uid, owner_id, image_id, scan_mode, scope_json,
                  similarity_threshold, mpi_ranks, status, started_at,
                  sources_unavailable)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?)""",
            (scan_uid, user_id, image_row["id"], scope["mode"],
             json.dumps(scope), sim_thr, ranks, _utcnow(),
             json.dumps(scope["unavailable"])),
        )
        scan_id = cur.lastrowid
        conn.commit()
        audit.append_record(conn, actor=username, action="SCAN_STARTED",
                            subject=scan_uid, payload={
                                "image_uid": image_row["image_uid"],
                                "query_sha256": image_row["sha256"],
                                "query_phash": image_row["phash"],
                                "mode": scope["mode"],
                                "categories": scope["categories"],
                                "sources_searched": scope["source_ids"],
                                "sources_unavailable": [
                                    u["source_id"] for u in scope["unavailable"]],
                                "mpi_ranks": ranks,
                                "similarity_threshold": sim_thr,
                                "matcher": matcher,
                                "live": live_request is not None,
                                "live_sources": (list(live_request.sources)
                                                 if live_request else None),
                                "live_keywords": (live_request.keywords
                                                  if live_request else None),
                                "tineye_upload_consented": bool(
                                    live_request and live_request.tineye_consent
                                    and "live_tineye" in live_request.sources),
                            })
    finally:
        conn.close()

    _LIVE[scan_uid] = {
        "scan_uid": scan_uid, "scan_id": scan_id, "status": "RUNNING",
        "ranks": ranks, "progress_dir": str(progress_dir),
        "started_monotonic": time.monotonic(), "scope": scope,
        "stderr": "", "error": None,
    }

    thread = threading.Thread(
        target=_run_scan_thread,
        args=(scan_uid, scan_id, user_id, username, ranks, job_file,
              result_file, work_dir, df_thr, db_path,
              live_request, job_spec, live_query_bytes),
        name=f"scan-{scan_uid}", daemon=True,
    )
    thread.start()

    return {"scan_uid": scan_uid, "scan_id": scan_id, "scope": scope,
            "mpi_ranks": ranks, "similarity_threshold": sim_thr,
            "deepfake_threshold": df_thr}


def scan_progress(scan_uid: str) -> dict[str, Any]:
    """Live progress for the polling endpoint."""
    from sdw_mpi.protocol import read_progress

    live = _LIVE.get(scan_uid)
    if live is None:
        return {"scan_uid": scan_uid, "status": "UNKNOWN",
                "percent": 0.0, "ranks": []}
    prog = read_progress(live["progress_dir"])
    return {
        "scan_uid": scan_uid,
        "status": live["status"],
        "percent": prog["percent"],
        "done": prog["done"],
        "total": prog["total"],
        "ranks": prog["ranks"],
        "mpi_ranks": live["ranks"],
        "elapsed_s": round(time.monotonic() - live["started_monotonic"], 1),
        "error": live.get("error"),
        "phase": live.get("phase"),
        "matches_found": live.get("matches_found"),
        "scope": live.get("scope"),
    }


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------
def _run_scan_thread(scan_uid: str, scan_id: int, user_id: int, username: str,
                     ranks: int, job_file: Path, result_file: Path,
                     work_dir: Path, df_thr: int, db_path: str | None,
                     live_request: Any = None, job_spec: Any = None,
                     live_query_bytes: bytes | None = None) -> None:
    live = _LIVE[scan_uid]
    conn = connect(db_path)
    try:
        conn.execute("UPDATE scans SET status='RUNNING' WHERE id=?", (scan_id,))
        conn.commit()

        if live_request is not None:
            from dataclasses import replace
            from sdw import live as livemod
            from sdw_mpi.protocol import write_job
            live["phase"] = "fetching live sources"
            remotes, report = livemod.collect(live_request, live_query_bytes)
            live_query_bytes = None
            live["phase"] = "downloading candidate images"
            manifest = livemod.build_manifest(
                scan_uid, remotes, report, live_request.max_candidates)
            failed = [{
                "source_id": r["source_id"], "name": r["name"],
                "category_label": "Live connector", "availability": "FAILED",
                "reason": r["error"]} for r in report if r["status"] == "FAILED"]
            conn.execute("UPDATE scans SET sources_unavailable=? WHERE id=?",
                         (json.dumps(failed), scan_id))
            conn.commit()
            if not manifest["candidates"]:
                detail = "; ".join(f"{r['name']}: {r['error'] or 'no results'}"
                                   for r in report)
                raise ScanError("No candidate images could be retrieved from the "
                                f"live sources. {detail}")
            write_job(replace(job_spec, manifest_path=manifest["_path"]), job_file)
            live["phase"] = "matching with MPI"

        cmd = mpirun_command(ranks, job_file)
        env = dict(os.environ)
        # Each rank is single-threaded for BLAS so rank-level parallelism is
        # not fighting thread-level parallelism for the same cores. Without
        # this the speedup measurements are meaningless.
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                    "PYTHONPATH": str(BASE_DIR)})

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd, cwd=str(BASE_DIR), env=env, capture_output=True,
                text=True, timeout=MPI_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            (work_dir / "query_profile.npz").unlink(missing_ok=True)
            raise ScanError(
                f"The MPI scan exceeded its {MPI_TIMEOUT_SECONDS}s time "
                "limit and was terminated.")
        wall = time.perf_counter() - t0
        (work_dir / "query_profile.npz").unlink(missing_ok=True)

        (work_dir / "mpirun.stdout.log").write_text(proc.stdout or "",
                                                    encoding="utf-8")
        (work_dir / "mpirun.stderr.log").write_text(proc.stderr or "",
                                                    encoding="utf-8")
        live["stderr"] = (proc.stderr or "")[-4000:]

        if proc.returncode != 0:
            raise ScanError(
                f"mpirun exited with status {proc.returncode}. "
                f"stderr tail: {(proc.stderr or '').strip()[-600:]}")
        if not result_file.exists():
            raise ScanError(
                "The MPI job finished but wrote no result file. stderr tail: "
                f"{(proc.stderr or '').strip()[-600:]}")

        result = json.loads(result_file.read_text(encoding="utf-8"))
        _persist_results(conn, scan_id, scan_uid, username, result, wall,
                         df_thr, work_dir)
        live["status"] = "COMPLETE"
        live["matches_found"] = result.get("matches_found", 0)

    except Exception as exc:                       # noqa: BLE001 - reported
        message = f"{type(exc).__name__}: {exc}"
        live["status"] = "FAILED"
        live["error"] = message
        try:
            conn.execute(
                """UPDATE scans SET status='FAILED', finished_at=?,
                      error_message=? WHERE id=?""",
                (_utcnow(), message[:2000], scan_id))
            conn.commit()
            audit.append_record(conn, actor=username, action="SCAN_FAILED",
                                subject=scan_uid, payload={"error": message[:500]})
        except Exception:                          # pragma: no cover
            pass
    finally:
        conn.close()


def _persist_results(conn, scan_id: int, scan_uid: str, username: str,
                     result: dict[str, Any], wall: float, df_thr: int,
                     work_dir: Path) -> None:
    """Write matches, run CUDA detection, extract EXIF, update the audit log."""
    from sdw_mpi.protocol import confidence_band                 # noqa: F401

    matches = result.get("matches", [])
    from sdw.live import resolve_candidate

    with _LOCK:
        match_ids: list[int] = []
        for m in matches:
            cur = conn.execute(
                """INSERT OR IGNORE INTO matches
                     (scan_id, candidate_id, source_category, source_id,
                      source_name, source_url, post_reference, candidate_path,
                      candidate_sha256, candidate_phash, similarity,
                      hamming_distance, exact_match, qualifies, ground_truth,
                      computed_by_rank, collected_at,
                      match_method, inliers, hash_score)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?)""",
                (scan_id, m["candidate_id"], m["source_category"],
                 m["source_id"], m["source_name"], m["source_url"],
                 m.get("post_reference"), m["relpath"], m["candidate_sha256"],
                 m["candidate_phash"], m["similarity"], m["hamming_distance"],
                 1 if m["exact_match"] else 0, m.get("ground_truth"),
                 m.get("computed_by_rank"), m["collected_at"],
                 m.get("match_method"), m.get("inliers"), m.get("hash_score")),
            )
            match_ids.append(cur.lastrowid)
        conn.commit()

        # ---------------- CUDA deepfake detection ----------------------
        detection_summary = {"analysed": 0, "backend": None, "error": None}
        if matches:
            try:
                from sdw_cuda.detector import DeepfakeDetector, DetectorUnavailable

                detector = DeepfakeDetector(threshold=df_thr)
                paths = [resolve_candidate(m["relpath"]) for m in matches]
                dets = detector.analyse_paths(paths)
                detection_summary["backend"] = detector.compute_backend
                detection_summary["analysed"] = len(dets)
                (work_dir / "gpu_backend.json").write_text(
                    json.dumps(detector.backend_summary, indent=1),
                    encoding="utf-8")
                for mid, det in zip(match_ids, dets):
                    conn.execute(
                        """INSERT OR REPLACE INTO detections
                             (match_id, model_name, model_version, likelihood,
                              classification, threshold_used, compute_backend,
                              preprocess_backend, preprocess_ms, inference_ms,
                              h2d_ms, d2h_ms, device_name, notes, analysed_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (mid, det.model_name, det.model_version, det.likelihood,
                         det.classification, det.threshold_used,
                         det.compute_backend, det.preprocess_backend,
                         det.preprocess_ms, det.inference_ms, det.h2d_ms,
                         det.d2h_ms, det.device_name, det.notes, _utcnow()),
                    )
                conn.commit()
            except Exception as exc:               # noqa: BLE001
                detection_summary["error"] = f"{type(exc).__name__}: {exc}"

        # ---------------- EXIF metadata forensics ----------------------
        exif_written = 0
        for mid, m in zip(match_ids, matches):
            try:
                rep = extract_exif(resolve_candidate(m["relpath"]))
            except Exception:                      # pragma: no cover
                continue
            conn.execute(
                """UPDATE matches SET ground_truth = COALESCE(ground_truth, ?)
                   WHERE id = ?""", (m.get("ground_truth"), mid))
            (work_dir / "exif").mkdir(exist_ok=True)
            (work_dir / "exif" / f"{m['candidate_id']}.json").write_text(
                json.dumps(rep.to_dict(include_sensitive=True), indent=1),
                encoding="utf-8")
            exif_written += 1
        conn.commit()

        timing = result.get("timing", {})
        conn.execute(
            """UPDATE scans SET status='COMPLETE', finished_at=?,
                 wall_time_s=?, candidates_total=?, candidates_scanned=?,
                 matches_found=?, rank_stats_json=? WHERE id=?""",
            (_utcnow(), round(wall, 4), result.get("candidates_total", 0),
             result.get("candidates_scanned", 0), len(matches),
             json.dumps({"rank_stats": result.get("rank_stats", []),
                         "timing": timing,
                         "assigned_per_rank": result.get("assigned_per_rank", []),
                         "mpi_library": result.get("mpi_library"),
                         "inaccessible": result.get("inaccessible", []),
                         "matches_before_dedup": result.get("matches_before_dedup"),
                         "duplicates_collapsed": result.get("duplicates_collapsed"),
                         "detection": detection_summary}),
             scan_id),
        )
        conn.commit()

        audit.append_record(conn, actor=username, action="SCAN_COMPLETED",
                            subject=scan_uid, payload={
                                "candidates_total": result.get("candidates_total"),
                                "candidates_scanned": result.get("candidates_scanned"),
                                "matches_found": len(matches),
                                "duplicates_collapsed": result.get("duplicates_collapsed"),
                                "inaccessible_count": len(result.get("inaccessible", [])),
                                "wall_time_s": round(wall, 4),
                                "mpi_ranks": result.get("mpi_ranks"),
                                "compute_max_s": timing.get("compute_max_s"),
                                "communication_s": timing.get("communication_s"),
                                "load_imbalance": timing.get("load_imbalance"),
                                "deepfake_backend": detection_summary.get("backend"),
                                "deepfake_analysed": detection_summary.get("analysed"),
                                "exif_reports": exif_written,
                            })
