# Test dataset description

**The corpus is 100% synthetic and generated locally by `corpus/build_corpus.py`.
It contains no real photograph and no real person's image.** Every "source" is an
offline stand-in; nothing is crawled, no platform API is called, and no Tor
access occurs. Coverage is simulated and not exhaustive. All URLs use reserved
domains (`.example.*`, `.invalid`, `.test`, `.onion` placeholders).

Regenerate deterministically (seed `20260426`, about 15 s):

```bash
python manage.py build-corpus
```

`corpus/data/`, `corpus/seed_images/` and `corpus/manifest.json` are
git-ignored; they are rebuilt from the generator.

## Scenes

`corpus/synth.py` renders 512x384 procedural scenes from six structurally
different archetypes (landscape, portrait, geometric, radial, bands, blobs)
with per-scene lighting fields. Using distinct layouts matters: a DCT
perceptual hash encodes low-frequency layout, so near-identical compositions
would make every pair look similar and the 60 % rule meaningless. The residual
chance-collision rate is measured and reported in `docs/BENCHMARKS.md` rather
than hidden.

## Composition (600 candidates, 14 sources, 4 categories)

| Category | Candidates | Sources |
|---|---:|---|
| surface_web | 173 | image host, newswire archive, blog ring, classifieds |
| social_media | 175 | Facebook-style sandbox, Instagram-style sandbox, microblog, private-groups index |
| deep_web | 122 | academic repository, forensic case store, paywalled archive |
| dark_web | 130 | threat-intel leak-feed snapshot, simulated marketplace mirror, simulated paste board |

Some sources are deliberately **offline or restricted**; they are excluded from
the scope and reported as unavailable. A near-duplicate planted on such a source
is therefore neither a hit nor a miss.

## Ground truth

6 protected seed photos are registered by the user. Related candidates:

| Label | Count | Meaning |
|---|---:|---|
| `EXACT_COPY` | 6 | byte-identical to a seed (SHA-256 equal) |
| `NEAR_DUPLICATE_GENUINE` | 36 | benign transform: rescale, recompress, crop, watermark, brightness |
| `NEAR_DUPLICATE_MANIPULATED` | 12 | spliced or retouched region |
| `UNRELATED` | 546 | independent scenes (about 22 % also manipulated, so manipulation alone does not imply a match) |

## Metadata cases (EXIF)

Each candidate gets one of four modes: `full_exif` (155), `exif_with_gps` (149),
`exif_inconsistent_timestamps` (148), `no_exif` (148). GPS values are synthetic
coordinates and are withheld from the default public view.

## Correctness cases covered

| Case | Where it is exercised |
|---|---|
| exact match | `EXACT_COPY` candidates; SHA-256 path |
| near match | `NEAR_DUPLICATE_*`; perceptual path |
| unrelated | 546 independent scenes |
| genuine photo | genuine near-duplicates; detector class `LIKELY_GENUINE` |
| manipulated photo | spliced/retouched; detector class `LIKELY_MANIPULATED` |
| no match | a scene absent from the corpus (`benchmarks/results/correctness.json`) |
| missing metadata | `no_exif` candidates; EXIF report says so, no crash |
| integrity failure | tampered audit row, tampered stored original (tests) |

## Detector training data

`sdw_cuda/train_detector.py` generates its own pairs from seeds disjoint from
the corpus (`TRAIN_SEED_BASE = 2_000_000`). Each pair starts from one scene; the
genuine member gets a benign transform, the manipulated member a splice or local
retouch. Both then receive the same deployment storage encode (JPEG q72-93
4:2:0, or PNG for ~10 %). Details and the held-out metrics are in
`models/sdw_deepfake_cnn_v1.provenance.json`.
