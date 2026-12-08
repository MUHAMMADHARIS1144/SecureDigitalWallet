# Test results

Environment: Linux container, 4 CPU cores, **no GPU**, Python 3.13, Open MPI 4.1.6,
mpi4py 4.1.2. Command: `python manage.py test` (= `pytest`).

**Final full run: 197 passed, 0 failed, 0 skipped, 13 min 05 s.**
MPI tests launch a real `mpirun` (no mocking); kernel tests run the real kernel
bodies under the Numba CUDA simulator.

| File | Tests | What it covers |
|---|---:|---|
| `tests/test_fingerprint.py` | 17 | SHA-256, DCT pHash (always 32 set bits, determinism, robustness to resize/recompress), Hamming and the `100 x (1 - H/64)` formula |
| `tests/test_security.py` | 23 | scrypt hashing, CSRF, upload validation by content, Fernet vault round-trip, ciphertext differs, tampered blob detected, missing object |
| `tests/test_audit.py` | 15 | chain construction, `CONTENT_MODIFIED` and `LINK_BROKEN` detection, non-destructive tamper demo |
| `tests/test_sources.py` | 15 | General vs Custom scope resolution, four categories, offline/restricted sources excluded and reported, invalid selections rejected |
| `tests/test_exif.py` | 11 | full / GPS / inconsistent-timestamp / no-EXIF cases, GPS withheld from the public dict |
| `tests/test_mpi.py` | 45 | block partition, Bcast/Scatterv/Gatherv run with 1/2/4 ranks, **identical results for every rank count**, exact match ranked first, no false negatives on true derivatives, unavailable sources never reported, Custom scan restricted, timing/rank statistics present |
| `tests/test_cuda_kernel.py` | 18 | CPU twins vs reference maths, grid = ceil-div, **all four kernels equal their twins under the CUDA simulator** (ragged sizes included), end-to-end two-channel feature parity, loud failure when CUDA is forced without a device, launch-config and transfer reporting |
| `tests/test_detector.py` | 11 | model I/O contract, labelled `cpu-fallback` backend, UNCERTAIN band, UNSUPPORTED input, **AUC > 0.75 on unseen corpus files** |
| `tests/test_nccia.py` | 6 | hand-off never transmits, module has no network capability, unique local references, consent text (states the user files it themselves, GPS mentioned only when present, score caveats), required disclosures |
| `tests/test_web.py` | 36 | register/login/lockout, ownership isolation, upload -> encrypted vault, integrity verify passes then fails after tampering, scan -> results -> evidence PDF, NCCIA consent gating, audit page reports real tampering, tamper-demo leaves the real log valid, security headers, no inline script/style in templates, cookie flags, open-redirect blocked, system and benchmark pages render; consent-gated NCCIA hand-off end to end |

## Additional checks outside pytest

| Check | Command | Result |
|---|---|---|
| CUDA C compiles (NVRTC, no GPU needed) | `python scripts/verify_cuda_c.py` | all 4 kernels present in generated PTX |
| Audit tamper detection | `python manage.py audit-tamper-demo` | before: INTACT; modify -> BROKEN at record 5; delete -> `LINK_BROKEN`, `CONTENT_MODIFIED`; real log untouched |
| Real browser workflow with screenshots | `node scripts/take_screenshots.js` | register/login, upload, integrity verify, General and Custom scan, 4-rank MPI search, results, match detail, PDF + consent + simulated NCCIA reference, audit chain + tamper demo, system, benchmarks; no console errors. Images in `docs/screenshots/` |
| Measured benchmarks | `python manage.py benchmark` | `docs/BENCHMARKS.md` |

## Bugs found by running the real system (and fixed)
* Detector benchmark path still passed a 4-D map to the model after the feature
  change (found by the benchmark run, not by unit tests).
* `manage.py demo-seed` called the audit helper with arguments in the wrong order
  (found by the end-to-end screenshot run).
* The first-version detector's 88 % was a shortcut-learning artifact (AUC 0.68 on
  corpus files); see `docs/BENCHMARKS.md` section 4. The AUC gate in
  `test_detector.py` was **not** lowered; the model and features were fixed.

## What these tests do not show
* Nothing here executes on a GPU. Kernel correctness is shown by the simulator and
  by NVRTC compilation; GPU speed is not measured.
* Detector results are for synthetic manipulations only.
* Search results are over a simulated corpus.

## Feature status

| Capability | Status |
|---|---|
| Flask site, registration/login, photo upload | Done, tested |
| SHA-256 + perceptual hash, 60 % rule | Done, tested |
| General Scan and Custom Scan; four categories | Done, tested (simulated sources, labelled) |
| MPI search with mpi4py (Bcast/Scatterv/Gatherv) | Done, real `mpirun`, tested at 1/2/4 ranks, benchmarked to 8 |
| CUDA deepfake detection (4 custom kernels) | Kernels, host code, CPU fallback, simulator + NVRTC verification done. **Not executed on a GPU: no GPU available** |
| EXIF forensics | Done, tested |
| Hash-linked audit log + tamper demo | Done, tested |
| PDF complaint package | Done, tested |
| Consent-gated simulated NCCIA handoff | Done, tested |
| Performance benchmarks (1/2/4/8 ranks, 5 trials, median, speedup, efficiency, communication overhead, load balance) | Done, measured (CPU) |
| CPU vs CUDA comparison with transfer costs | CPU measured; **CUDA column not measured (no GPU)** |
| Correctness cases | Done (exact, near, unrelated, genuine, manipulated, no-match, missing-metadata) |
| Encrypted originals, deletion controls | Done, tested |
| Docs, tests, dependency pins, .gitignore, screenshots | Done |
