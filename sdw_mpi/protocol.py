"""Shared on-disk contract between the Flask app and the MPI workers.

The web process never imports ``mpi4py``. It writes a job file, launches
``mpirun``, polls per-rank progress files and reads a result file. Keeping the
contract in one module means the launcher and the workers cannot drift apart.

Result rows are deliberately a flat ``float64`` matrix rather than pickled
Python objects, because that is what lets rank 0 collect them with a real
``MPI_Gatherv`` on a contiguous buffer instead of an object-mode gather.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "RESULT_FIELDS",
    "RESULT_WIDTH",
    "F_INDEX", "F_SIMILARITY", "F_HAMMING", "F_EXACT", "F_QUALIFIES",
    "F_RANK", "F_SECONDS", "F_STATUS",
    "STATUS_OK", "STATUS_UNREADABLE",
    "JobSpec",
    "write_job", "read_job",
    "progress_path", "write_progress", "read_progress",
    "confidence_band",
]

# ---------------------------------------------------------------------------
# Flat result-row layout, gathered with MPI_Gatherv
# ---------------------------------------------------------------------------
RESULT_FIELDS = (
    "candidate_index",   # position in the scoped candidate list
    "similarity",        # percent, 0-100
    "hamming",           # bits differing, 0-64
    "exact_match",       # 1 if SHA-256 matched the query exactly
    "qualifies",         # 1 if it clears the project rule
    "rank",              # which MPI rank computed this row
    "seconds",           # wall time this rank spent fingerprinting it
    "status",            # STATUS_OK | STATUS_UNREADABLE
)
RESULT_WIDTH = len(RESULT_FIELDS)

(F_INDEX, F_SIMILARITY, F_HAMMING, F_EXACT,
 F_QUALIFIES, F_RANK, F_SECONDS, F_STATUS) = range(RESULT_WIDTH)

STATUS_OK = 0.0
STATUS_UNREADABLE = 1.0


# ---------------------------------------------------------------------------
# Job specification
# ---------------------------------------------------------------------------
@dataclass
class JobSpec:
    """Everything a worker needs to run one scan."""

    scan_uid: str
    query_sha256: str
    query_phash_hex: str
    manifest_path: str
    #: Authorized source IDs the workers may touch. This is what restricts
    #: MPI workers to the chosen scope (section 4).
    source_ids: list[str]
    similarity_threshold: int
    result_path: str
    progress_dir: str
    scan_mode: str = "GENERAL"
    #: Repeat the per-candidate fingerprint this many times. Used only by the
    #: benchmark harness to lengthen the compute phase; always 1 in the app.
    work_repeat: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_job(spec: JobSpec, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec.to_dict(), indent=1), encoding="utf-8")
    return p


def read_job(path: str | Path) -> JobSpec:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return JobSpec(**data)


# ---------------------------------------------------------------------------
# Per-rank progress (one file per rank: no write contention, no locking)
# ---------------------------------------------------------------------------
def progress_path(progress_dir: str | Path, rank: int) -> Path:
    return Path(progress_dir) / f"rank_{rank:03d}.json"


def write_progress(progress_dir: str | Path, rank: int, done: int, total: int,
                   phase: str = "scanning") -> None:
    p = progress_path(progress_dir, rank)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "rank": rank, "done": done, "total": total, "phase": phase,
    }), encoding="utf-8")
    tmp.replace(p)   # atomic, so a reader never sees a half-written file


def read_progress(progress_dir: str | Path) -> dict[str, Any]:
    """Aggregate every rank's progress file into one summary."""
    directory = Path(progress_dir)
    ranks: list[dict[str, Any]] = []
    if directory.is_dir():
        for f in sorted(directory.glob("rank_*.json")):
            try:
                ranks.append(json.loads(f.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue   # a file mid-rename; it will be there next poll
    done = sum(r.get("done", 0) for r in ranks)
    total = sum(r.get("total", 0) for r in ranks)
    return {
        "ranks": ranks,
        "done": done,
        "total": total,
        "percent": round(100.0 * done / total, 1) if total else 0.0,
    }


# ---------------------------------------------------------------------------
# Reporting helper
# ---------------------------------------------------------------------------
def confidence_band(similarity: float, exact_match: bool) -> str:
    """Label a qualifying match by how trustworthy its score is.

    The assignment fixes a single 60% qualification rule, and this project
    implements exactly that rule. These bands are an *additional* reporting
    aid, not a second filter: nothing is discarded because of them.

    They exist because a 64-bit hash has a measurable coincidental-collision
    rate. For two independent balanced 64-bit hashes,
    P(similarity >= 60%) = 3.97%, so the 60-75% band is dominated by chance
    collisions. Measured on this project's corpus, STRONG and MODERATE bands
    held 47 of 48 true matches with zero false positives, while every one of
    the 172 false positives landed in WEAK. See docs/BENCHMARKS.md.
    """
    if exact_match:
        return "EXACT"
    if similarity >= 90.0:
        return "STRONG"
    if similarity >= 75.0:
        return "MODERATE"
    return "WEAK"
