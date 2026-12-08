# SecureDigitalWallet - Photo Protection and Deepfake Detection System

CS426 Parallel & Distributed Computing, Assignment 3. A Flask web application
that lets a person register their own photos, search an **authorized, simulated**
candidate corpus for exact and near-duplicate copies using **MPI (mpi4py)**,
score matches for manipulation with a **CUDA-capable detector** (labelled CPU
fallback when no GPU exists), extract EXIF forensics, keep a **hash-linked audit
log**, and produce a **PDF evidence package** with a consent-gated, **simulated**
NCCIA handoff.

> **Read first: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).**
> Search coverage is simulated (no real web, social, deep-web or dark-web
> crawling). The build machine had **no NVIDIA GPU**, so no GPU run or GPU timing
> is claimed anywhere; every detection is tagged `cuda` or `cpu-fallback`. The
> classifier is small, trained locally on synthetic data only.

## Features

| Area | What is implemented |
|---|---|
| Accounts | registration, login, scrypt hashes, CSRF, login lockout, per-user isolation |
| Photos | upload validated by content, SHA-256 + 64-bit DCT pHash, Fernet-encrypted originals and thumbnails, integrity re-verification, delete control |
| Scans | **General Scan** (all authorized sources) and **Custom Scan** (chosen categories / sources) over surface web, social media, deep web, dark web; offline/restricted sources reported, not searched |
| MPI search | `Bcast` / `Scatterv` / `Gatherv` with mpi4py, point-to-point stats, `MPI_Wtime`; exact SHA-256 or >= 60 % similarity qualifies |
| Deepfake detection | 4 custom CUDA kernels (Numba) + CUDA C reference, CNN classifier, explicit H2D/D2H/sync, NumPy CPU fallback labelled in the UI |
| Forensics | EXIF extraction, GPS withheld by default, timestamp-inconsistency flags, missing-metadata handling |
| Audit | hash-linked log (`prev_hash` + `record_hash`), verification page, non-destructive tamper demo |
| Reporting | ReportLab PDF evidence bundle; simulated NCCIA handoff behind explicit consent |
| PDC evaluation | `manage.py benchmark`: 1/2/4/8 ranks, >= 3 trials, median `MPI_Wtime`, speedup, efficiency, comm overhead, load balance, CPU vs CUDA |

Architecture and flowchart: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) -
dataset: [docs/DATASET.md](docs/DATASET.md) - results:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) - report: [docs/REPORT.md](docs/REPORT.md).

## Setup (Ubuntu/Debian)

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential openmpi-bin libopenmpi-dev
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install --no-binary=mpi4py -r requirements.txt   # builds mpi4py against the system MPI
```

`mpi4py` must be built against the MPI library `mpirun` comes from, otherwise
ranks will not form one communicator. Verify:

```bash
mpirun --allow-run-as-root --oversubscribe -n 4 python -c "from mpi4py import MPI; c=MPI.COMM_WORLD; print(c.Get_rank(), c.Get_size())"
```

(`--allow-run-as-root` is only needed inside containers.) For a GPU host also run
`pip install -r requirements-gpu.txt` and have the NVIDIA driver installed.

Secrets (Flask secret key, vault encryption key) are generated on first start
into the git-ignored `instance/` directory. Copy `.env.example` only if you want
to override paths.

## Run

```bash
python manage.py build-corpus        # synthetic candidate corpus (~15 s, deterministic)
python manage.py init-db
python manage.py gpu-check           # reports CUDA / MPI / model status honestly
python manage.py demo-seed           # optional: demo user + 6 protected images (prints a random one-time password)
python manage.py run                 # http://127.0.0.1:5000
```

Using the app: register, upload a photo (or use the demo user), **New scan**,
choose General or Custom, watch per-rank progress, open a match for EXIF and the
manipulation assessment, generate the PDF, tick the consent box to create the
simulated NCCIA reference, then open **Audit log** to verify the chain and run
the tamper demonstration.

## Tests

```bash
python manage.py test                # whole suite (real mpirun is used for MPI tests)
python manage.py test -m "not mpi"   # quick subset without launching MPI
python manage.py audit-tamper-demo   # shows tamper detection on a copy of the chain
python scripts/verify_cuda_c.py      # NVRTC-compiles the hand-written CUDA C kernels
```

Results are recorded in [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md).

## Benchmarks

```bash
python manage.py benchmark --trials 5            # writes benchmarks/results/*.json + PNG graphs
```

Run it on an otherwise idle machine. Everything is measured; the script has no
code path that writes a number it did not measure. On a host without a GPU the
CUDA column is reported as "not measured".

## Train the classifier

```bash
python manage.py train-detector --pairs 1500 --epochs 24
```

Provenance: [sdw_cuda/MODEL_PROVENANCE.md](sdw_cuda/MODEL_PROVENANCE.md).

## Repository layout

```
sdw/          Flask app, DB, auth, audit chain, EXIF, PDF, NCCIA simulation
sdw_mpi/      MPI program (search_worker.py) and job protocol
sdw_cuda/     CUDA kernels + CPU twins, CUDA C reference, model, training, inference
corpus/       synthetic scene and candidate-corpus generator
benchmarks/   benchmark harness and results/ (JSON + graphs)
tests/        pytest suite
docs/         architecture, dataset, benchmarks, limitations, report, screenshots
models/       trained weights + provenance JSON (small; no external checkpoint)
```

## What is deliberately not in this repository
Passwords, API keys, the `instance/` secrets, the database, uploaded or vaulted
images, the generated corpus (rebuild it), and any real person's data.
