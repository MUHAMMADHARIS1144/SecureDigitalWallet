# SecureDigitalWallet

**Photo protection and deepfake detection.** Register your own photos, search an
authorized corpus for exact and near-duplicate copies in parallel with MPI, assess
matches for manipulation with a CUDA-capable detector, and produce a
tamper-evident PDF evidence package, with a consent-gated hand-off to a
cybercrime-reporting agency.

> **Scope, stated plainly.** Searching runs over a **synthetic, simulated corpus**
> (no live web, social-media or Tor access), and the agency hand-off is a
> **simulation** that transmits nothing. The CUDA kernels are implemented and
> verified, but **no GPU was available during development**, so no GPU timings are
> reported and every detection is labelled `cuda` or `cpu-fallback`. The classifier
> is small and trained on synthetic data only. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

| Scan results with per-match similarity and deepfake score | Consent-gated evidence hand-off | Hash-linked audit log with tamper demo |
|---|---|---|
| [![results](docs/screenshots/08_scan_results.png)](docs/screenshots/08_scan_results.png) | [![handoff](docs/screenshots/11_nccia_simulated_handoff.png)](docs/screenshots/11_nccia_simulated_handoff.png) | [![audit](docs/screenshots/13_audit_tamper_demo.png)](docs/screenshots/13_audit_tamper_demo.png) |

## Features

| Area | What is implemented |
|---|---|
| Accounts | Registration and login, scrypt password hashes, CSRF protection, login lockout, per-user isolation |
| Photo vault | Uploads validated by decoding the content, Fernet-encrypted originals and thumbnails, on-demand integrity verification, permanent delete |
| Fingerprints | SHA-256 for exact identity; **multi-stage matcher** by default (two 256-bit hashes checked under 8 flips/rotations, then SIFT keypoints verified with RANSAC); the original 64-bit DCT pHash rule (`similarity = 100 x (1 - Hamming / 64)`) remains selectable as "classic" |
| Scans | **General** (all sources) and **Custom** (chosen categories or sources) over surface web, social media, deep web and dark web; offline or restricted sources are reported, never silently skipped |
| MPI search | mpi4py `Bcast`, `Scatterv`, `Gatherv`, point-to-point rank statistics, `MPI_Wtime`; a candidate qualifies on an exact SHA-256 match **or** similarity >= 60 % |
| Deepfake detection | Four custom CUDA kernels (Numba) with hand-written CUDA C counterparts, explicit host/device transfers and synchronisation, a CNN classifier, and a labelled NumPy CPU fallback |
| Forensics | EXIF extraction, timestamp-consistency checks, GPS withheld from default views |
| Audit | Hash-linked log (`prev_hash` + `record_hash`) detecting modified and deleted records; non-destructive tamper demonstration |
| Reporting | ReportLab PDF evidence package with a SHA-256 sidecar; consent checkbox before the simulated hand-off |

## Architecture

![Architecture flowchart](docs/architecture_flowchart.png)

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Live scanning

Besides the offline corpus, the app can run **live scans** against real public sources (Wikimedia Commons, Flickr, Unsplash, URLs you supply, and TinEye / Google reverse image search with your own API keys). See [docs/LIVE_SCANNING.md](docs/LIVE_SCANNING.md).

## Quick start

Requires Python 3.11+ and an MPI implementation (Open MPI shown).

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential openmpi-bin libopenmpi-dev
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install --no-binary=mpi4py -r requirements.txt   # builds mpi4py against the system MPI
```

`mpi4py` must be built against the same MPI that provides `mpirun`. Check it:

```bash
mpirun --oversubscribe -n 4 python -c "from mpi4py import MPI; c = MPI.COMM_WORLD; print(c.Get_rank(), c.Get_size())"
```

(Add `--allow-run-as-root` inside containers.) For a GPU host also run
`pip install -r requirements-gpu.txt` with the NVIDIA driver installed.

```bash
python manage.py build-corpus      # deterministic synthetic corpus, about 15 s
python manage.py init-db
python manage.py gpu-check         # reports CUDA / MPI / model status honestly
python manage.py demo-seed         # optional: demo user + 6 protected images (random one-time password printed)
python manage.py run               # http://127.0.0.1:5000
```

Secrets (Flask secret key, vault key) are generated on first start into the
git-ignored `instance/` directory. `.env.example` lists optional overrides.

## Using it

Register, upload a photo, choose **New scan** (General or Custom, number of MPI
ranks, thresholds), watch per-rank progress, open a match for EXIF and the
manipulation assessment, generate the PDF, tick the consent box to create the
simulated hand-off reference, then open **Audit log** to verify the chain and run
the tamper demonstration.

## Testing

```bash
python manage.py test                 # 197 tests; MPI tests use a real mpirun
python manage.py test -m "not slow"   # skips the slow CUDA-simulator tests
python manage.py audit-tamper-demo    # tamper detection on a copy of the chain
python scripts/verify_cuda_c.py       # compiles the CUDA C kernels to PTX with NVRTC (no GPU needed)
```

Results and coverage: [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md).

## Measured results

On a 4-core machine, 438 candidates, median of 5 trials (full tables and caveats in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| MPI ranks | Median time | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 1.27 s | 1.00x | 100 % |
| 2 | 0.69 s | 1.85x | 92.6 % |
| 4 | 0.39 s | 3.23x | 80.7 % |
| 8 (oversubscribed) | 0.38 s | 3.32x | 41.5 % |

| Check | Result |
|---|---|
| Search recall at the 60 % rule | 100 % (no false negatives) |
| Search precision at the 60 % rule | 21.8 % - all false positives fall in the WEAK band; none of 47 matches at 75 %+ was false |
| Detector AUC on unseen synthetic corpus files | 0.855 |
| GPU timings | not measured (no GPU available) |

```bash
python manage.py benchmark --trials 5   # re-measure on your machine; CUDA is measured automatically on a GPU host
```

## Technology

| Layer | Stack |
|---|---|
| Web | Python, Flask, SQLite, Jinja2, strict CSP |
| Hashing / forensics | SHA-256, DCT perceptual hash (Pillow, NumPy, SciPy), piexif |
| Parallel | MPI via mpi4py (Open MPI) |
| GPU | Numba CUDA kernels, CUDA C reference, PyTorch classifier, NVRTC verification |
| Security | scrypt, Fernet (cryptography), CSRF tokens |
| Reporting | ReportLab, Matplotlib |
| Testing | pytest (197 tests) |

## Repository layout

```
sdw/          Flask app: auth, DB, audit chain, EXIF, PDF, hand-off simulation, templates
sdw_mpi/      MPI program (search_worker.py) and job protocol
sdw_cuda/     CUDA kernels + CPU twins, CUDA C reference, model, training, inference
corpus/       synthetic scene and candidate-corpus generator
benchmarks/   benchmark harness and measured results (JSON + graphs)
tests/        pytest suite
docs/         architecture, dataset, benchmarks, limitations, report, screenshots
models/       trained weights (under 1 MB) and provenance JSON
scripts/      NVRTC check, screenshot and diagram generators
```

## Documentation

[Architecture](docs/ARCHITECTURE.md) - [Dataset](docs/DATASET.md) -
[Benchmarks](docs/BENCHMARKS.md) - [Test results](docs/TEST_RESULTS.md) -
[Technical report](docs/REPORT.md) - [Model provenance](sdw_cuda/MODEL_PROVENANCE.md) -
[Limitations](docs/LIMITATIONS.md)

## What is deliberately not in this repository
Passwords, API keys, the `instance/` secrets, the database, uploaded or vaulted
images, the generated corpus (rebuild it with `build-corpus`), and any real
person's data.
