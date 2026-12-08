# Benchmarks and correctness results

Every number here was **measured** on the machine below by
`python manage.py benchmark` (`benchmarks/run_benchmarks.py`). Raw data:
`benchmarks/results/*.json`; graphs: `benchmarks/results/*.png`. There is no code
path in the harness that writes a value it did not measure.

| | |
|---|---|
| CPU | Intel Xeon @ 2.10 GHz, **4 logical cores** (virtualised container) |
| MPI | Open MPI 4.1.6 via mpi4py 4.1.2 (built against the system MPI) |
| Python / torch | 3.13 / 2.15.0 (CUDA 13.2 build, `cuda_available = False`) |
| GPU | **none** - see "CPU vs CUDA" below |
| Workload | 438 authorized candidates (General Scan, 10 available sources), same set and same algorithm for every rank count |
| Method | 1 discarded warm-up + **5 timed trials** per configuration; **median** reported |

## 1. MPI strong scaling

`T` is `MPI_Wtime` from job start (after `MPI_Init`) to the end of result
assembly on rank 0: manifest load, `Bcast`, `Scatterv`, local compute, `Gatherv`,
de-duplication and result write. `S = T1/Tp`, `E = S/p x 100`. Karp-Flatt `e =
(1/S - 1/p)/(1 - 1/p)` is the experimentally determined serial fraction.

### As shipped (each candidate decoded, hashed and compared once)

| Ranks p | Median T (s) | Speedup S | Efficiency E | Slowest-rank compute (s) | Comm. time (s, % of T) | Load imbalance (max/mean) | Karp-Flatt |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.2746 | 1.00 | 100.0 % | 1.2700 | 0.0001 (0.0 %) | 1.000 | - |
| 2 | 0.6884 | 1.85 | 92.6 % | 0.6474 | 0.0459 (6.7 %) | 1.037 | 0.08 |
| 4 | 0.3946 | 3.23 | 80.7 % | 0.3763 | 0.1054 (26.7 %) | 1.174 | 0.08 |
| 8 (oversubscribed) | 0.3843 | 3.32 | 41.5 % | 0.3471 | 0.0622 (16.2 %) | 1.143 | 0.20 |

### Compute x4 (each candidate's decode + SHA-256 + pHash repeated 4 times)

This lengthens the compute phase relative to fixed costs. It changes the
workload size, **not** the algorithm, and is labelled as such everywhere.

| Ranks p | Median T (s) | Speedup S | Efficiency E | Comm. time (s, % of T) | Load imbalance |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.0781 | 1.00 | 100.0 % | 0.0001 (0.0 %) | 1.000 |
| 2 | 2.2901 | 1.78 | 89.0 % | 0.0638 (2.8 %) | 1.014 |
| 4 | 1.2648 | 3.22 | 80.6 % | 0.2013 (15.9 %) | 1.083 |
| 8 (oversubscribed) | 1.3322 | 3.06 | 38.3 % | 0.2007 (15.1 %) | 1.095 |

All rank counts return the identical match set (36 matches); the harness asserts
this. Individual trials: `benchmarks/results/mpi_benchmark_all.json`.

![scaling](../benchmarks/results/mpi_scaling.png)
![communication](../benchmarks/results/communication.png)
![load balance](../benchmarks/results/load_balance.png)

### Reading the results honestly

* **Scaling is good to 4 ranks, then stops.** The machine has 4 cores, so 8
  ranks are oversubscribed and cannot add compute; efficiency falls to about 40 %
  and wall time is no better than at 4 ranks. This is a hardware limit of the
  test machine, not evidence about larger clusters.
* **Fixed costs matter at this size.** Only 438 candidates are compared, so at 4
  ranks the whole search is ~0.4 s and the collectives plus assembly are a visible
  share. Compute x4 exists to show the trend when compute dominates; its 4-rank
  efficiency (80.6 %) is no better than the as-shipped run (80.7 %), so the
  remaining loss is not explained by fixed costs alone and is probably shared-core
  contention on a virtualised host. I did not investigate further.
* **"Comm. time" is an upper bound.** It is the slowest rank's `Bcast + Scatterv +
  Gatherv` time, which includes time spent *waiting* in `Gatherv` for slower
  ranks, so part of it is load imbalance rather than data movement. Per-phase
  timings per rank are on every scan's results page.
* **Load imbalance is mostly timing noise, not partition skew.** The block
  partition gives ranks within one candidate of each other (110/110/109/109 at
  p = 4); the 1.04-1.17 max/mean spread is per-core speed variation.
* **Run-to-run variation is real.** An earlier complete run on the same machine
  gave as-shipped speedups of 1.81 / 2.97 / 2.52 at p = 2 / 4 / 8 (compute x4:
  1.84 / 3.43 / 2.86), against 1.85 / 3.23 / 3.32 here. Treat differences of a few
  tenths in speedup, especially at p = 8, as noise. Only the second run's data are
  kept in the repository; the first run's figures are quoted from its console log.

## 2. CPU vs CUDA

| Path | Preprocess (ms) | Inference (ms) | H2D (ms) | D2H (ms) | Total (ms) | Per image (ms) |
|---|---:|---:|---:|---:|---:|---:|
| CPU (NumPy twins of the 4 kernels + CPU inference), 32 images of 512x384 | 288.8 | 217.0 | n/a | n/a | 528.7 | 16.5 |
| **CUDA** | **not measured** | **not measured** | - | - | - | - |

**No NVIDIA GPU or driver was available, so no GPU timing exists in this
repository, and none is estimated.** The harness measures the CUDA path
automatically (separate H2D, kernel, D2H and inference columns) when
`torch.cuda.is_available()`; on a GPU host the same command fills that row. What
*is* verified without a GPU is correctness of the kernels (simulator vs CPU twin,
NVRTC compilation of the CUDA C), listed in `docs/TEST_RESULTS.md`.

![cpu vs cuda](../benchmarks/results/cuda_vs_cpu.png)

## 3. Search correctness (60 % rule, General Scan, 6 protected photos)

2,628 (query, candidate) decisions over the 10 available sources.

| | Count |
|---|---:|
| True positives (related candidate returned) | 48 |
| False negatives (related candidate missed) | **0** |
| False positives (unrelated candidate returned) | **172** |
| True negatives | 2,408 |
| Recall | 100 % |
| **Precision** | **21.8 %** |
| False-positive rate | 6.67 % (theory for random balanced 64-bit hashes: 3.97 %) |

| Confidence band | True matches | False matches |
|---|---:|---:|
| EXACT (SHA-256 equal) | 6 | 0 |
| STRONG (>= 90 %) | 31 | 0 |
| MODERATE (>= 75 %) | 10 | 0 |
| WEAK (60-75 %) | 1 | **172** |

**The 60 % rule as specified is a high-recall, low-precision filter.** A 64-bit
DCT hash only encodes coarse layout, and the synthetic scenes share layout
families, so unrelated pairs collide above 60 % more often than the iid
theoretical rate. In this corpus every false positive fell in the WEAK band and
no band at 75 % or above contained one; that is why results are banded and the UI
says WEAK means "review manually". This is a property of this corpus; real photo
collections would differ.

Per-case recall: exact copy 100 %, genuine near-duplicate 100 % (similarity 71.9-100,
mean 94.5), manipulated near-duplicate 100 % (78.1-100, mean 91.2).

**No-match case.** A scene absent from the corpus returns **0** matches at a 90 %
threshold but **35** at the default 60 % - the false-positive behaviour above, not
a bug.

**Missing / odd metadata.** Matches for the first query: 7 without EXIF, 6 with
GPS, 10 with inconsistent timestamps, 13 clean. None crash the report.

## 4. Deepfake detector quality

Two different measurements; do not confuse them.

| Measurement | Result |
|---|---|
| Held-out split of the **training distribution** (300 images) | accuracy 85.0 %, precision 84.3 %, recall 86.0 % (`models/*.provenance.json`) |
| **Corpus files** never used in training (240 images: 48 manipulated, 192 genuine) | **AUC 0.855**; mean score 76.3 (manipulated) vs 32.2 (genuine) |
| Same corpus files, decided cases at threshold 50 (24 of 240 were UNCERTAIN, excluded) | accuracy 76.4 % - TP 37, FN 5, FP 46, TN 128 |

The genuine class includes benign re-posts (rescale, recompress, crop, watermark,
brightness), so re-encoding alone is not a cue. The 46 false positives are
genuine images flagged manipulated - the dominant error. Synthetic data only: this
says nothing about real photographs or modern deepfakes (see
`docs/LIMITATIONS.md`).

### How this model got here (kept because it is a real lesson)
1. **v1.1** - 88 % on its own held-out split, but AUC 0.68 on JPEG corpus files.
   Cause: training images were never JPEG-encoded while deployed images always
   are, so "no JPEG history" had become a cue for the manipulated class.
2. **v1.2** - both classes given the same storage encode. Honest held-out accuracy
   fell to 60.7 % (the earlier figure had been inflated by the shortcut).
3. **v1.3** - added a content-adaptive channel (high-frequency residual energy
   relative to mid-frequency energy, via a fourth kernel `downsample2x_kernel`).
   Simple statistics on that channel reached AUC 0.76 where the same statistics on
   the raw channel reached 0.55, and the retrained network reached the figures
   above.

## 5. Integrity
Tamper detection and original-hash verification are exercised by
`tests/test_audit.py` and `tests/test_web.py` (modified row -> `CONTENT_MODIFIED`,
deleted row -> `LINK_BROKEN`, modified vault blob -> verification failure) and
visible in the app under **Audit log -> Run tamper demonstration**
(`docs/screenshots/12_audit_chain.png`, `13_audit_tamper_demo.png`).
