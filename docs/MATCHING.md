# Matching: how a copy is recognised

A match is decided in stages, cheapest first. Each stage can only *add*
evidence; every result records which stage produced it.

| Stage | Method | Finds | Notes |
|---|---|---|---|
| 1 | SHA-256 | byte-identical copies | exact, no false positives |
| 2 | Two independent 256-bit hashes (DCT pHash and dHash), query hashed in all 8 flips/rotations | recompression, resize, colour changes, mirroring, 90-degree rotations | both hashes must agree at >= 62 % |
| 3 | SIFT keypoints, Lowe ratio test (0.75), one-to-one matching, RANSAC similarity transform | crops, tilt, overlays, screenshots of part of the image | needs >= 14 geometrically consistent keypoints, >= 20 % of ratio matches, and >= 30 keypoints in the query |

Stage 3 is what makes a hit explainable: the evidence is a count of
keypoints that all agree on one transform, not a similarity percentage.
Stage 3 is skipped for query images with too little texture (fewer than
30 keypoints), where it would be unreliable; the match then falls back to
stages 1-2.

In a scan the query profile (hashes + descriptors, derived data only) is built
once on the web side, written to the scan directory, broadcast to all MPI
ranks with `MPI_Bcast`, and deleted when the scan ends. Candidates are
decoded once per rank and passed through all stages. Results are identical
for 1, 2 and 4 ranks (tested).

The legacy 64-bit rule is still available (`matcher="classic"`) and is the
default for programmatic `JobSpec`s so older runs stay reproducible.

## Measured quality

`python benchmarks/matcher_eval.py` -> `benchmarks/results/matcher_eval.json`.
Every positive is a transformed copy of a protected image; every negative is
an unrelated corpus image or a derivative of a different seed.

| Set | Method | Recall | Precision | False positives |
|---|---|---|---|---|
| Main corpus, mild edits (48 positives, 2580 negatives) | classic >= 60 % | 100 % | 21.8 % | 172 |
| | classic >= 75 % | 97.9 % | 100 % | 0 |
| | **multi-stage** | 95.8 % | 95.8 % | 2 |
| Hard transforms, synthetic seeds (84 / 3696) | classic >= 60 % | 57.1 % | 15.9 % | 253 |
| | classic >= 75 % | 45.2 % | 100 % | 0 |
| | **multi-stage** | 75.0 % | 95.5 % | 3 |
| Hard transforms, natural photos (56 / 2352) | classic >= 60 % | 60.7 % | 17.7 % | 158 |
| | classic >= 75 % | 42.9 % | 92.3 % | 2 |
| | **multi-stage** | 96.4 % | 100 % | 0 |

Hard transforms: mirror, rotation 90/180, tilt, centre and corner crop,
screenshot-style crop, aspect squeeze, sticker overlay, grayscale, sepia,
heavy recompression, contrast boost, mirror + crop.

Timing: roughly 20 ms per candidate to build its profile and under 1 ms per
decision. Profiling is the dominant cost, so the search is more
compute-bound than the 64-bit version.

## Caveats (read before trusting the numbers)

- Thresholds (62 % hash agreement, 14 inliers, 30 query keypoints) were
  chosen by sweeping the same evaluation sets that are reported. The numbers
  are optimistic for unseen data.
- The natural-photo set has only four query windows (from two public-domain /
  CC-BY sample photographs bundled with scikit-learn, loaded at run time and not stored in
  this repository). It shows the method works on real texture; it is not a
  benchmark.
- The synthetic corpus is texture-poor (a few to ~120 keypoints), so stage 3
  helps much less there. Crops and screenshots remain the weakest cases.
- Heavy edits, AI re-generation and face swaps change the pixels beyond what
  any of these methods can follow. Not detected.
- Nothing here is 100 % accurate. A match is a lead for human review.
- The search covers the bundled simulated corpus only; there is no live web
  crawling.

## Deep embeddings (experimental, not in the default matcher)

`sdw/embeddings.py` computes DINOv2-small embeddings (384-d, cosine similarity,
best of 8 orientations; CUDA if present, otherwise CPU at roughly 30-40 ms per
image). Weights are downloaded on first use and are not stored in this
repository; install with `requirements-embeddings.txt`.

Measured on the same evaluation sets (`emb_*` figures from a one-off sweep, not
yet part of `matcher_eval.py`):

- **As a standalone gate it is not usable.** DINOv2 encodes *what the picture
  shows*, not *which file it came from*. Unrelated images of similar scenes
  score up to 97 % on the synthetic corpus (1,400+ false positives at a 60 %
  threshold) and up to 93 % on natural photos. It is not trained for copy
  detection (SSCD-style models are, but were not evaluated).
- **As corroboration it helps a little.** Accepting a candidate when cosine
  >= 70 % *and* at least 8 RANSAC inliers (below the 14 needed alone) recovered
  3 more of the 84 synthetic positives (66/84, 3 false positives, unchanged) and
  the 2 missed natural-photo positives (56/56, 0 false positives).
  The gain is small, was tuned on the same data, and costs a neural-network
  forward pass per candidate, so it is **not enabled** in scans.

## Not implemented

Face embeddings, invisible watermarking / C2PA provenance, copy-detection
models (SSCD) with an ANN index, and reverse-image-search APIs. None of them
is claimed here.
