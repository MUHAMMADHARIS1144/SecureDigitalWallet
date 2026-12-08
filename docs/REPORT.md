# Technical report - SecureDigitalWallet

CS426 Parallel & Distributed Computing, Assignment 3.
Read with `docs/LIMITATIONS.md`, `docs/BENCHMARKS.md` and `docs/TEST_RESULTS.md`.

## 1. Problem and scope
Victims of image misuse need to know where their photos appear and whether copies
were manipulated. The system registers a user's own photos, fingerprints them,
searches an **authorized, simulated** corpus for exact and near-duplicate copies
in parallel, assesses matches for manipulation, extracts metadata evidence, keeps a
tamper-evident log and builds a PDF package, with a consent-gated **simulated**
hand-off to NCCIA. No real web, social, deep-web or dark-web access occurs;
simulated sources are labelled as such in the UI, the PDFs and the data.

## 2. Design
See `docs/ARCHITECTURE.md` for the flowchart. In short: Flask front end and SQLite
store; originals encrypted at rest; a scan is a job file consumed by an `mpirun`
subprocess; ranks write progress files the UI polls; results are persisted, scored
by the detector, and enter the audit chain.

### 2.1 Fingerprints
Exact identity is SHA-256 of the stored bytes. Near-duplicate similarity uses a
64-bit DCT perceptual hash (32x32 grayscale, DCT, top-left 8x8 block, bits set
against the median of the 63 non-DC coefficients, so exactly 32 bits are always
set). `similarity = 100 x (1 - Hamming/64)`. A candidate qualifies if its SHA-256
equals the query's **or** similarity >= 60 (user-adjustable).

### 2.2 MPI search
Every rank reads the manifest and derives the same in-scope candidate list.
`MPI_Bcast` sends the 40-byte query (32 B SHA-256 + 8 B pHash) from rank 0.
`MPI_Scatterv` distributes int32 candidate indices by block partition (counts
differ by at most one). Each rank then **opens and decodes each of its candidate
image files and computes SHA-256 and the DCT perceptual hash itself**, applies the
qualification rule, and `MPI_Gatherv` returns float64 rows (8 columns) to rank 0,
which de-duplicates by SHA-256 (keeping `also_seen_at` for the other sources),
assigns confidence bands and writes the result. Per-rank statistics travel by
point-to-point `send`/`recv`; `Barrier` isolates each timed phase; time is
`MPI_Wtime`. With only 438 small files the compute phase is short, so the
"compute x4" experiment repeats the per-candidate fingerprinting 4 times to show
scaling when compute dominates; it is labelled everywhere.

### 2.3 CUDA pipeline
Four custom kernels (all `numba.cuda`, plus hand-written CUDA C in
`sdw_cuda/preprocess_kernels.cuh`):

| Kernel | Mapping | Grid / block | Purpose |
|---|---|---|---|
| `resize_normalize_kernel` | 1 thread = 1 output pixel (3 channels) | block 16x16, grid ceil(128/16)^2 = 8x8 | bilinear resize + mean/std normalise to CHW |
| `highpass_residual_kernel` | 1 thread = 1 pixel | 16x16, ceil-div of image size | 3x3 Laplacian residual |
| `downsample2x_kernel` | 1 thread = 1 output pixel | 16x16, ceil-div of half size | 2x2 box mean (one octave lower) |
| `block_residual_var_kernel` | 1 block = 1 grid cell | block 16x16 = 256 threads, grid 16x16 cells | variance per cell via shared-memory tree reduction |

The host side performs explicit `cuda.to_device` (H2D) and `copy_to_host` (D2H)
transfers and `cuda.synchronize()`, and reports each separately. Block size 256 is
a multiple of the 32-thread warp. Every kernel has a NumPy twin used both as the
tested reference and as the CPU fallback; each stored detection records `cuda` or
`cpu-fallback`. **The kernels were never run on GPU hardware here** (see
LIMITATIONS and BENCHMARKS section 2).

### 2.4 Classifier
`SDWForensicCNN` (about 226 K parameters) takes the resized RGB image and a
two-channel 16x16 forensic map computed at native resolution *before* resizing,
because resizing destroys the signal. Output is `100 x P(manipulated)`, threshold
50, `UNCERTAIN` within +-7.5. It is trained from scratch on procedural data
(`sdw_cuda/MODEL_PROVENANCE.md`).

### 2.5 Audit log
`record_hash = SHA256(recorded_at, actor, action, subject, payload, prev_hash)`
joined by NUL bytes. Verification recomputes each hash and each link and reports
`CONTENT_MODIFIED` or `LINK_BROKEN`. The demonstration modifies and deletes
records in an in-memory copy.

### 2.6 Privacy and safety controls
Originals and thumbnails are Fernet-encrypted; the key and the Flask secret live
in git-ignored `instance/`. Uploads are validated by decoding. Sessions use CSRF
tokens and a strict CSP. EXIF GPS is withheld from the default view. The user can
delete an image (encrypted original and thumbnail are removed; audit rows keep
hashes only). The NCCIA hand-off cannot transmit anything.

## 3. Evaluation (summary)
Full tables are in `docs/BENCHMARKS.md`.

* **Parallel speedup** (median of 5 trials, 4-core machine, 438 candidates):
  1.85x / 3.23x / 3.32x at 2 / 4 / 8 ranks (8 oversubscribed); efficiency 92.6 % /
  80.7 % / 41.5 %. Run-to-run variation is a few tenths of speedup.
* **Search correctness**: recall 100 %, precision 21.8 % at the 60 % rule; all 172
  false positives were in the WEAK band and none of the 47 matches in higher bands
  was false.
* **Detector**: AUC 0.855 on unseen corpus files; 85.0 % on its in-distribution
  held-out split. Synthetic data only.
* **CUDA**: no GPU timings (none available).

## 4. What went wrong and what was learned
* The first detector looked excellent (88 %) and was a shortcut learner: the
  held-out split shared the training pipeline's lack of JPEG encoding. Evaluating on
  files produced the way the deployed system receives them exposed it (AUC 0.68).
  Fixing the pipeline dropped honest accuracy to 61 %, and a better feature (a
  content-adaptive high/mid-frequency ratio) was needed to recover a useful
  detector.
* A 64-bit hash with a 60 % cut-off is far less selective than it sounds; banding
  is what makes the output usable.
* Several of my own scripts had bugs that only an end-to-end run found (a header
  "Sign out" button captured by a generic selector, wrong argument order in a
  helper command). Running the real workflow rather than unit tests alone caught
  them.

## 5. Requirements status
See the final section of `docs/TEST_RESULTS.md` and `docs/LIMITATIONS.md`. The one
requirement that cannot be demonstrated in this environment is CUDA execution and
timing on an NVIDIA GPU; everything else is implemented and tested.
