# Architecture

SecureDigitalWallet is a Flask application that registers a user's own photos,
fingerprints them (SHA-256 + 64-bit DCT perceptual hash), searches an
**authorized, simulated** candidate corpus with MPI, scores matches for
manipulation with a CUDA-capable detector (CPU fallback when no GPU), and
produces a PDF evidence package whose lifecycle is recorded in a hash-linked
audit log. Nothing crawls the real internet, dark web or social media.

## End-to-end flow

![Architecture flowchart](architecture_flowchart.png)

The same flow as a Mermaid diagram (renders on GitHub):

```mermaid
flowchart TD
    U[User browser] -->|register / login<br/>scrypt, lockout, CSRF| A[Flask app<br/>sdw/]
    A -->|upload: validate by content| V[Vault<br/>Fernet-encrypted original<br/>+ thumbnail]
    V --> F[Fingerprint<br/>SHA-256 + pHash 64-bit]
    F --> DB[(SQLite<br/>users images scans<br/>matches detections<br/>evidence audit_log)]
    A -->|start scan<br/>GENERAL or CUSTOM scope| S[sources.resolve_scope<br/>14 simulated sources<br/>4 categories]
    S --> J[job.json]
    J -->|subprocess| M{{mpirun -n P<br/>sdw_mpi.search_worker}}

    subgraph MPI[MPI search - mpi4py]
      direction TB
      M --> B[Bcast query<br/>32B sha + 8B phash]
      B --> SC[Scatterv candidate indices<br/>block partition]
      SC --> CMP[Per-rank compare<br/>exact SHA-256 OR sim >= 60%<br/>sim = 100 x 1 - Hamming/64]
      CMP --> G[Gatherv float64 rows]
      CMP --> ST[send/recv per-rank stats]
      G --> D[Rank 0: dedupe by SHA-256<br/>confidence band, also_seen_at]
    end

    D -->|result.json + per-rank progress files| P[scan.py persists matches]
    P --> DET[Deepfake detector<br/>sdw_cuda]
    P --> EX[EXIF forensics<br/>sdw/exif_forensics.py]
    P --> AU[(audit_log append)]

    subgraph CUDA[sdw_cuda - GPU if present, else CPU twin]
      direction TB
      DET --> K1[resize_normalize_kernel<br/>bilinear + normalise to CHW]
      DET --> K2[highpass_residual_kernel + downsample2x_kernel]
      K2 --> K3[block_residual_var_kernel<br/>shared-memory reduction]
      K1 --> CNN[SDWForensicCNN<br/>RGB + forensic map]
      K3 --> CNN
      CNN --> OUT[score, class, backend label]
    end

    OUT --> R[Results page]
    EX --> R
    R -->|generate| PDF[ReportLab PDF evidence package<br/>+ meta.json sidecar]
    PDF --> AU
    PDF -->|explicit consent checkbox| N[SIMULATED NCCIA handoff<br/>local reference SDW-SIM-..., no network]
    N --> AU
    AU --> T[Audit page: verify chain,<br/>non-destructive tamper demo]
```

## Components

| Package | Responsibility |
|---|---|
| `sdw/` | Flask app factory, blueprints, SQLite, auth, vault encryption, audit chain, EXIF, PDF, NCCIA simulation, templates/static |
| `sdw_mpi/` | `protocol.py` (job/result schema, field layout) and `search_worker.py` (the MPI program) |
| `sdw_cuda/` | Numba CUDA kernels + NumPy twins (`preprocess.py`), hand-written CUDA C reference, classifier (`model.py`), training (`train_detector.py`), inference (`detector.py`) |
| `corpus/` | Deterministic synthetic scene generator and candidate-corpus builder |
| `benchmarks/` | Measured PDC evaluation + graph generation |
| `tests/` | pytest suite (real `mpirun` for MPI tests) |

## Data model (SQLite)

`users`, `images` (hashes, encrypted-blob path, owner), `scans` (scope, status,
rank count, timing), `matches`, `detections` (score, class, **backend**),
`evidence_bundles`, `audit_log`. Foreign keys on, WAL mode.

## Hash-linked audit log

```
record_hash = SHA256(recorded_at \0 actor \0 action \0 subject \0 payload_json \0 prev_hash)
```

Each row stores `prev_hash` and `record_hash`; the first row links to a fixed
genesis value. `verify_chain` recomputes every hash and reports
`CONTENT_MODIFIED` (a row's content no longer hashes to its stored value) or
`LINK_BROKEN` (a row's `prev_hash` is not its predecessor's hash). The tamper
demonstration edits an **in-memory copy**, so the real log is never damaged.

## MPI design

* One program, launched by Flask as an `mpirun` subprocess from a background
  thread; the web request returns immediately and polls per-rank progress files.
* Collectives use mpi4py's buffer-based (uppercase) calls: `Bcast`, `Scatterv`,
  `Gatherv`; per-rank statistics travel with point-to-point `send`/`recv`;
  `Barrier` fences isolate each timed phase; time is `MPI_Wtime`.
* Block partition of candidate indices; ranks differ by at most one item.
* Qualification rule: exact SHA-256 equality **or** similarity >= 60 where
  `similarity = 100 x (1 - Hamming(pHash_a, pHash_b) / 64)`.

## CUDA design

Four custom kernels (16x16 thread blocks, ceil-division grid):
`resize_normalize_kernel`, `highpass_residual_kernel`, `downsample2x_kernel`
(2x2 box mean, feeds the high/mid-frequency ratio channel) and
`block_residual_var_kernel` (one block per grid cell, shared-memory tree
reduction). The forensic feature map is two channels: log-variance of the
Laplacian residual, and that minus the same statistic one octave lower. The host code makes the transfers explicit
(`cuda.to_device`, `copy_to_host`) and calls `cuda.synchronize`; the timing
object records H2D, kernel and D2H separately. Every kernel has a NumPy twin
used as the CPU fallback; tests prove the twins agree numerically with the
kernels executed under the Numba CUDA simulator. Each detection row records
`cuda` or `cpu-fallback` so a CPU result can never be mistaken for a GPU one.
A hand-written CUDA C version (`preprocess_kernels.cuh`, `preprocess_kernel.cu`,
`Makefile`) is compile-checked with NVRTC by `scripts/verify_cuda_c.py`.

## Security controls

scrypt password hashing; session CSRF tokens; strict CSP (no inline script or
style); login lockout (5 failures / 300 s); upload validation by decoded content
rather than extension; originals and thumbnails encrypted at rest (Fernet) with
a key generated into the git-ignored `instance/`; per-user ownership checks on
every object; delete controls that remove the encrypted original and thumbnail
(audit rows are retained by design - they hold hashes, not images); SHA-256
re-verification of the stored original on demand.
