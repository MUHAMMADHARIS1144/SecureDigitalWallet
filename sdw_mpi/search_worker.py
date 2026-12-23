"""Distributed candidate search over MPI.

Launch with::

    mpirun -n 4 python -m sdw_mpi.search_worker /path/to/job.json

Decomposition
-------------
The work is a **data decomposition** over the scoped candidate list. Every
candidate costs roughly the same (decode -> greyscale -> 32x32 resize -> 2-D
DCT -> 64-bit threshold), so a contiguous block partition with the remainder
spread over the first ranks is close to optimal and needs no dynamic
scheduling.

Communication
-------------
=====================  =============================================
``MPI_Bcast``          rank 0 -> all: the 40-byte query fingerprint
                       (32-byte SHA-256 digest + 8-byte pHash)
``MPI_Scatterv``       rank 0 -> all: each rank's slice of candidate
                       indices (variable counts, hence the *v* form)
``MPI_Gatherv``        all -> rank 0: fixed-width float64 result rows
``MPI_Send``/``Recv``  worker -> rank 0: per-rank timing + workload
                       diagnostics, point to point
``MPI_Barrier``        fences the timed compute region so the measured
                       phase boundaries are meaningful
=====================  =============================================

All collectives operate on contiguous NumPy buffers through the uppercase
mpi4py API, so these are genuine MPI buffer calls, not pickle-backed
object-mode fallbacks.

Timing uses ``MPI_Wtime`` throughout.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mpi4py import MPI                                           # noqa: E402

from sdw.fingerprint import (                                    # noqa: E402
    PHASH_BITS, fingerprint_file, hamming_distance, similarity_percent,
    _fingerprint_from_image,
)
from sdw import matching                                         # noqa: E402
from sdw_mpi.protocol import (                                   # noqa: E402
    F_EXACT, F_HAMMING, F_HASH_SCORE, F_INDEX, F_INLIERS, F_METHOD,
    F_QUALIFIES, F_RANK, F_SECONDS, F_SIMILARITY, F_STATUS, METHOD_CODES,
    METHOD_NAMES, RESULT_WIDTH, STATUS_OK, STATUS_UNREADABLE,
    JobSpec, read_job, write_progress,
)

#: How often a worker refreshes its progress file.
_PROGRESS_EVERY = 5

#: Byte layout of the broadcast query fingerprint.
_SHA_BYTES = 32
_PHASH_BYTES = 8
_QUERY_BUF_BYTES = _SHA_BYTES + _PHASH_BYTES


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------
def block_partition(n_items: int, n_ranks: int) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous block partition.

    Returns ``(counts, displacements)`` as int32 arrays sized ``n_ranks``.
    The first ``n_items % n_ranks`` ranks take one extra item, so the maximum
    imbalance between any two ranks is a single candidate.
    """
    base, extra = divmod(max(0, n_items), max(1, n_ranks))
    counts = np.full(n_ranks, base, dtype=np.int32)
    if extra:
        counts[:extra] += 1
    displs = np.zeros(n_ranks, dtype=np.int32)
    if n_ranks > 1:
        displs[1:] = np.cumsum(counts)[:-1]
    return counts, displs


# ---------------------------------------------------------------------------
# Scope filtering (rank 0 only)
# ---------------------------------------------------------------------------
def scoped_candidates(manifest: dict, source_ids: list[str]) -> list[dict]:
    """Restrict the candidate list to the authorized, selected sources.

    This is the enforcement point for Custom Scan: a candidate hosted on a
    source outside ``source_ids`` is never handed to any worker, so it cannot
    appear in the results no matter what it contains.
    """
    allowed = set(source_ids)
    return [c for c in manifest["candidates"] if c["source_id"] in allowed]


# ---------------------------------------------------------------------------
# Worker compute
# ---------------------------------------------------------------------------
def _score_candidate(path: Path, query_sha: str, query_phash: int,
                     threshold: int, repeat: int) -> tuple[float, int, bool, bool, float]:
    """Fingerprint one candidate and score it against the query."""
    t0 = MPI.Wtime()
    fp = fingerprint_file(path)
    for _ in range(repeat - 1):
        # Benchmark-only amplification of the compute phase. repeat == 1 in
        # the application, so this loop does not execute.
        fp = fingerprint_file(path)
    elapsed = MPI.Wtime() - t0

    exact = fp.sha256 == query_sha
    dist = hamming_distance(query_phash, fp.phash)
    sim = similarity_percent(query_phash, fp.phash)
    # Project rule: an exact SHA-256 match OR >= threshold% similarity.
    qualifies = exact or sim >= float(threshold)
    return sim, dist, exact, qualifies, elapsed


def _score_candidate_multistage(path: Path, query_sha: str, query_phash: int,
                                profile: "matching.QueryProfile", threshold: int,
                                repeat: int):
    """Decode once, then run the 256-bit hash ensemble and SIFT/RANSAC."""
    import io
    from PIL import Image

    t0 = MPI.Wtime()
    raw = path.read_bytes()
    for _ in range(max(1, repeat)):
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            fp = _fingerprint_from_image(img, raw)        # SHA-256 + 64-bit pHash
            cand = matching.CandidateProfile.from_image(img)
    exact = fp.sha256 == query_sha
    dec = matching.decide(profile, cand, exact, hash_threshold=float(threshold))
    elapsed = MPI.Wtime() - t0
    return fp, dec, exact, elapsed


def run(job: JobSpec, comm: MPI.Comm) -> int:
    rank = comm.Get_rank()
    size = comm.Get_size()

    t_job_start = MPI.Wtime()

    # ---------------------------------------------------------------- setup
    # Every rank reads the manifest from the shared filesystem. Only rank 0's
    # *ordering* is authoritative, and it is reproduced identically everywhere
    # because scoped_candidates preserves manifest order and the scope list is
    # broadcast as part of the job file.
    manifest = json.loads(Path(job.manifest_path).read_text(encoding="utf-8"))
    candidates = scoped_candidates(manifest, job.source_ids)
    n_items = len(candidates)
    corpus_root = Path(job.manifest_path).resolve().parent

    # ------------------------------------------------- MPI_Bcast the query
    # Pack the query fingerprint into a 40-byte contiguous buffer so this is a
    # real buffer-mode broadcast.
    # Fence before the timed collectives. Ranks reach this point at different
    # moments (process spawn, interpreter start-up and manifest parsing all
    # vary), and without this barrier that skew is charged to the first
    # collective - rank 0 would appear to spend ~60 ms inside Scatterv when it
    # was really just waiting. Barrier first, then every reported
    # communication time is genuine message cost.
    comm.Barrier()

    query_buf = np.zeros(_QUERY_BUF_BYTES, dtype=np.uint8)
    if rank == 0:
        query_buf[:_SHA_BYTES] = np.frombuffer(
            bytes.fromhex(job.query_sha256), dtype=np.uint8)
        query_buf[_SHA_BYTES:] = np.frombuffer(
            int(job.query_phash_hex, 16).to_bytes(_PHASH_BYTES, "big"),
            dtype=np.uint8)

    t_bcast0 = MPI.Wtime()
    comm.Bcast([query_buf, MPI.UNSIGNED_CHAR], root=0)
    t_bcast = MPI.Wtime() - t_bcast0

    query_sha = bytes(query_buf[:_SHA_BYTES]).hex()
    query_phash = int.from_bytes(bytes(query_buf[_SHA_BYTES:]), "big")

    # Multistage matcher: rank 0 reads the query's derived profile (8-orientation
    # hashes + SIFT descriptors, ~100-300 KB) and broadcasts it as raw bytes:
    # first the length, then the buffer, both with real MPI_Bcast calls.
    profile = None
    t_bcast_profile = 0.0
    if job.matcher == "multistage":
        size_buf = np.zeros(1, dtype=np.int64)
        blob = np.empty(0, dtype=np.uint8)
        if rank == 0:
            raw = Path(job.query_profile_path).read_bytes()
            blob = np.frombuffer(raw, dtype=np.uint8).copy()
            size_buf[0] = blob.size
        t_p0 = MPI.Wtime()
        comm.Bcast([size_buf, MPI.INT64_T], root=0)
        if rank != 0:
            blob = np.empty(int(size_buf[0]), dtype=np.uint8)
        comm.Bcast([blob, MPI.UNSIGNED_CHAR], root=0)
        t_bcast_profile = MPI.Wtime() - t_p0
        profile = matching.unpack_query_profile(blob.tobytes())
        t_bcast += t_bcast_profile

    # -------------------------------------------- MPI_Scatterv the indices
    counts, displs = block_partition(n_items, size)
    my_count = int(counts[rank])

    send_indices = (np.arange(n_items, dtype=np.int32) if rank == 0
                    else np.empty(0, dtype=np.int32))
    my_indices = np.empty(my_count, dtype=np.int32)

    t_scatter0 = MPI.Wtime()
    comm.Scatterv(
        [send_indices, counts, displs, MPI.INT32_T] if rank == 0 else None,
        [my_indices, MPI.INT32_T],
        root=0,
    )
    t_scatter = MPI.Wtime() - t_scatter0

    # ---------------------------------------------------- compute my slice
    write_progress(job.progress_dir, rank, 0, my_count, "scanning")
    comm.Barrier()                      # fence: start the timed region together
    t_compute0 = MPI.Wtime()

    rows = np.zeros((my_count, RESULT_WIDTH), dtype=np.float64)
    n_unreadable = 0
    fingerprint_seconds = 0.0

    for local_i, global_i in enumerate(my_indices):
        cand = candidates[int(global_i)]
        path = corpus_root / "data" / cand["relpath"]
        row = rows[local_i]
        row[F_INDEX] = float(global_i)
        row[F_RANK] = float(rank)
        try:
            if profile is not None:
                fp, dec, exact, secs = _score_candidate_multistage(
                    path, query_sha, query_phash, profile,
                    job.similarity_threshold, job.work_repeat)
                sim = dec.score
                dist = hamming_distance(query_phash, fp.phash)
                qualifies = dec.qualifies
                row[F_HASH_SCORE] = dec.hash_score
                row[F_INLIERS] = float(dec.inliers)
                row[F_METHOD] = METHOD_CODES[dec.method]
            else:
                sim, dist, exact, qualifies, secs = _score_candidate(
                    path, query_sha, query_phash,
                    job.similarity_threshold, max(1, job.work_repeat),
                )
                row[F_METHOD] = METHOD_CODES["CLASSIC"] if qualifies else 0.0
        except (OSError, ValueError) as exc:
            # A candidate we cannot decode is recorded, not silently dropped:
            # inaccessible items must be reported separately.
            n_unreadable += 1
            row[F_STATUS] = STATUS_UNREADABLE
            row[F_SIMILARITY] = 0.0
            row[F_HAMMING] = float(PHASH_BITS)
            print(f"[rank {rank}] unreadable candidate "
                  f"{cand['candidate_id']}: {exc}", file=sys.stderr, flush=True)
        else:
            row[F_STATUS] = STATUS_OK
            row[F_SIMILARITY] = sim
            row[F_HAMMING] = float(dist)
            row[F_EXACT] = 1.0 if exact else 0.0
            row[F_QUALIFIES] = 1.0 if qualifies else 0.0
            row[F_SECONDS] = secs
            fingerprint_seconds += secs

        if (local_i + 1) % _PROGRESS_EVERY == 0 or local_i + 1 == my_count:
            write_progress(job.progress_dir, rank, local_i + 1, my_count,
                           "scanning")

    t_compute = MPI.Wtime() - t_compute0
    write_progress(job.progress_dir, rank, my_count, my_count, "gathering")

    # ------------------------------------------------ MPI_Gatherv the rows
    recv_counts = (counts * RESULT_WIDTH).astype(np.int32)
    recv_displs = (displs * RESULT_WIDTH).astype(np.int32)
    gathered = (np.empty((n_items, RESULT_WIDTH), dtype=np.float64)
                if rank == 0 else None)

    t_gather0 = MPI.Wtime()
    comm.Gatherv(
        [np.ascontiguousarray(rows), MPI.DOUBLE],
        [gathered, recv_counts, recv_displs, MPI.DOUBLE] if rank == 0 else None,
        root=0,
    )
    t_gather = MPI.Wtime() - t_gather0

    # ------------------------- point-to-point per-rank diagnostics -------
    my_stats = {
        "rank": rank,
        "hostname": MPI.Get_processor_name(),
        "pid": os.getpid(),
        "assigned": my_count,
        "unreadable": n_unreadable,
        "compute_s": round(t_compute, 6),
        "fingerprint_s": round(fingerprint_seconds, 6),
        "bcast_s": round(t_bcast, 6),
        "scatter_s": round(t_scatter, 6),
        "gather_s": round(t_gather, 6),
    }

    if rank == 0:
        rank_stats = [my_stats]
        for src in range(1, size):
            # MPI_Recv, matched to the MPI_Send below.
            rank_stats.append(comm.recv(source=src, tag=77))
    else:
        comm.send(my_stats, dest=0, tag=77)   # MPI_Send
        rank_stats = None

    total_wall = MPI.Wtime() - t_job_start

    # ------------------------------------------- rank 0 writes the result
    if rank == 0:
        _write_results(job, manifest, candidates, gathered, rank_stats,
                       total_wall, size)
        write_progress(job.progress_dir, 0, my_count, my_count, "complete")

    comm.Barrier()
    return 0


# ---------------------------------------------------------------------------
# Result assembly and deduplication (rank 0)
# ---------------------------------------------------------------------------
def _write_results(job: JobSpec, manifest: dict, candidates: list[dict],
                   gathered: np.ndarray, rank_stats: list[dict],
                   total_wall: float, size: int) -> None:
    """Turn the gathered matrix into deduplicated, source-attributed matches."""
    from sdw_mpi.protocol import confidence_band

    matches: list[dict] = []
    inaccessible: list[dict] = []
    scanned = 0

    for row in gathered:
        idx = int(row[F_INDEX])
        cand = candidates[idx]
        if row[F_STATUS] == STATUS_UNREADABLE:
            inaccessible.append({
                "candidate_id": cand["candidate_id"],
                "source_id": cand["source_id"],
                "source_category": cand["source_category"],
                "reason": "Candidate object could not be decoded.",
            })
            continue
        scanned += 1
        if row[F_QUALIFIES] != 1.0:
            continue
        exact = bool(row[F_EXACT] == 1.0)
        method = METHOD_NAMES.get(float(row[F_METHOD]), "CLASSIC")
        inliers = int(row[F_INLIERS])
        matches.append({
            "match_method": method,
            "inliers": inliers,
            "hash_score": round(float(row[F_HASH_SCORE]), 4),
            "candidate_id": cand["candidate_id"],
            "source_id": cand["source_id"],
            "source_name": cand["source_name"],
            "source_category": cand["source_category"],
            "source_url": cand["source_url"],
            "post_reference": cand.get("post_reference"),
            "relpath": cand["relpath"],
            "candidate_sha256": cand["sha256"],
            "candidate_phash": cand["phash"],
            "similarity": round(float(row[F_SIMILARITY]), 4),
            "hamming_distance": int(row[F_HAMMING]),
            "exact_match": exact,
            "confidence_band": confidence_band(
                float(row[F_SIMILARITY]), exact,
                None if job.matcher != "multistage" else method, inliers),
            "computed_by_rank": int(row[F_RANK]),
            "collected_at": cand["collected_at"],
            "ground_truth": cand.get("ground_truth"),
            "is_manipulated_ground_truth": cand.get("is_manipulated"),
            "metadata_mode": cand.get("metadata_mode"),
        })

    # ---- deduplicate by image content ----------------------
    # The same image is often re-posted across several sources. Report one
    # match per distinct SHA-256 and attach the other sightings to it, so the
    # evidence package keeps every source reference without double counting.
    by_sha: dict[str, dict] = {}
    for m in sorted(matches, key=lambda r: (-r["similarity"], r["candidate_id"])):
        key = m["candidate_sha256"]
        if key in by_sha:
            by_sha[key].setdefault("also_seen_at", []).append({
                "candidate_id": m["candidate_id"],
                "source_id": m["source_id"],
                "source_name": m["source_name"],
                "source_category": m["source_category"],
                "source_url": m["source_url"],
                "collected_at": m["collected_at"],
            })
        else:
            by_sha[key] = dict(m, also_seen_at=[])

    deduped = sorted(by_sha.values(),
                     key=lambda r: (not r["exact_match"], -r["similarity"]))

    # ---- load-balance metrics -----------------------------------------
    compute_times = [s["compute_s"] for s in rank_stats]
    assigned = [s["assigned"] for s in rank_stats]
    t_max, t_min = max(compute_times), min(compute_times)
    t_mean = sum(compute_times) / len(compute_times)
    comm_s = sum(s["bcast_s"] + s["scatter_s"] + s["gather_s"]
                 for s in rank_stats)

    payload = {
        "scan_uid": job.scan_uid,
        "scan_mode": job.scan_mode,
        "mpi_ranks": size,
        "mpi_library": MPI.Get_library_version().strip().splitlines()[0].strip().rstrip("\x00"),
        "source_ids": job.source_ids,
        "similarity_threshold": job.similarity_threshold,
        "matcher": job.matcher,
        "query": {"sha256": job.query_sha256, "phash": job.query_phash_hex},
        "candidates_total": len(candidates),
        "candidates_scanned": scanned,
        "matches_found": len(deduped),
        "matches_before_dedup": len(matches),
        "duplicates_collapsed": len(matches) - len(deduped),
        "inaccessible": inaccessible,
        "matches": deduped,
        "timing": {
            "total_wall_s": round(total_wall, 6),
            "compute_max_s": round(t_max, 6),
            "compute_min_s": round(t_min, 6),
            "compute_mean_s": round(t_mean, 6),
            "communication_s": round(comm_s, 6),
            # 1.0 is perfect balance; higher means one rank straggled.
            "load_imbalance": round(t_max / t_mean, 4) if t_mean else 1.0,
            "load_spread_s": round(t_max - t_min, 6),
        },
        "rank_stats": rank_stats,
        "assigned_per_rank": assigned,
        "corpus_notice": manifest.get("notice"),
        "coverage_label": ("SIMULATED COVERAGE - offline authorized corpus "
                           "only. Not exhaustive web coverage."),
    }

    out = Path(job.result_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(out)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    comm = MPI.COMM_WORLD
    if not argv:
        if comm.Get_rank() == 0:
            print("usage: mpirun -n P python -m sdw_mpi.search_worker JOB.json",
                  file=sys.stderr)
        return 2
    try:
        job = read_job(argv[0])
    except (OSError, ValueError, TypeError) as exc:
        if comm.Get_rank() == 0:
            print(f"could not read job file {argv[0]}: {exc}", file=sys.stderr)
        return 2
    try:
        return run(job, comm)
    except Exception as exc:                       # pragma: no cover
        print(f"[rank {comm.Get_rank()}] fatal: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        comm.Abort(1)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
