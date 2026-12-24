# Limitations and honest scope statement

Read this before relying on any number in the repository.

## 1. No GPU was available where this was built
The development container has **no NVIDIA GPU or driver**. Consequently:

* The four CUDA kernels were **never executed on GPU hardware** here.
  They are verified by (a) the Numba CUDA simulator running the real kernel
  bodies, compared numerically to the NumPy twins, (b) the hand-written CUDA C
  being compiled to PTX with NVRTC, and (c) the launch-configuration and
  transfer bookkeeping being exercised under the simulator.
* **No GPU timings exist in this repository.** `benchmarks/results/cuda_benchmark.json`
  contains CPU numbers only and says so; the graph shows "not measured" for CUDA.
  On a CUDA machine run `python manage.py gpu-check` then
  `python manage.py benchmark` and the CUDA columns will be filled in by real
  measurement (H2D, kernel, D2H and inference reported separately).
* Every stored detection is tagged `cuda` or `cpu-fallback`. In this
  environment all are `cpu-fallback`. GPU execution is therefore
  **not demonstrated on hardware** until the project is run on a GPU host;
  CPU-only inference does not count as GPU execution.

## 2. Simulated coverage
Searching is done over a local, synthetic, labelled corpus standing in for four
source categories. There is no crawling of the surface web, social platforms,
deep-web stores or the dark web, and no Tor access. A "no match" result means
"no match in the simulated corpus", never "the image is not online".

## 3. The deepfake classifier is small, locally trained and synthetic-data only
* It is a ~226 K-parameter CNN trained from scratch by `train_detector.py`; no
  external or pretrained checkpoint is used (see `sdw_cuda/MODEL_PROVENANCE.md`).
* It detects the two manipulation families present in training (splice with
  resampling mismatch, local smoothing/retouch) on procedural scenes. It has
  **not** been evaluated on real photographs, GAN/diffusion faces, or modern
  face-swap output, and should be expected to fail on them.
* The score is `100 x P(manipulated)` from the model. It is not the fraction of
  manipulated pixels. A band of +-7.5 around the threshold is reported as
  `UNCERTAIN`; unsupported inputs are reported `UNSUPPORTED`, not guessed.
* Development note: a first version (v1.1) reached 88 % held-out accuracy but
  only AUC 0.68 on JPEG corpus files because training images were never
  JPEG-encoded (train/deploy skew). v1.2 encodes both classes identically. This
  is the kind of failure to expect when moving to real data.

## 4. Perceptual hash behaviour
A 64-bit DCT hash with a 60 % rule has a non-zero chance-collision rate
(theory: about 4 % of random balanced 64-bit hash pairs reach >= 60 %). Real
false positives are measured and reported in `docs/BENCHMARKS.md`. Human review
is required; the UI labels bands EXACT / STRONG / MODERATE / WEAK.

## 5. NCCIA handoff is a simulation
The handoff has no network capability. It produces a local reference
`SDW-SIM-...` after an explicit consent checkbox and shows where the real
complaint portal is. Nothing is transmitted to any agency, and the PDF is not a
legal document.

## 6. Parallel speedup is bounded by this machine
Measured on a 4-core container. Rank counts above the core count are
oversubscribed and are labelled as such. The candidate set is small (hundreds of
items) so fixed costs (process launch, collectives, result assembly) are a large
share of wall time; see `docs/BENCHMARKS.md` for what was measured, including a
clearly labelled amplified-compute run.

## 7. Operational scope
Single-node development server, SQLite, a single instance key file. Not hardened
for internet exposure (no TLS termination, no rate limiting beyond login
lockout, no multi-tenant key separation). Audit rows persist after image
deletion by design (hashes only).

## Matching

See [MATCHING.md](MATCHING.md). The multi-stage matcher is far more precise than
the 64-bit rule and finds flipped, rotated and cropped copies, but its
thresholds were tuned on the evaluation data, the natural-photo evaluation is
small, and heavily edited or regenerated copies are not detected.

## Live scanning

See [LIVE_SCANNING.md](LIVE_SCANNING.md). Only public sources are searched; there is no dark-web
or Tor access and no scraping of platforms that forbid it. Flickr, Unsplash, SerpApi and TinEye
connectors are covered by mocked-response tests only; Wikimedia and the page fetcher were
verified against the real internet.
