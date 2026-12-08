"""Build the authorized candidate corpus (assignment sections 4, 8, 9, 10).

Produces a deterministic, fully synthetic dataset of candidate images spread
across the four authorized source categories, plus the six "protected" seed
images a user registers into their vault.

Correctness cases covered (section 8 "Correctness" row):

  EXACT_COPY                  byte-identical re-post  -> SHA-256 match
  NEAR_DUPLICATE_GENUINE      rescale/recompress/crop/watermark/brightness
  NEAR_DUPLICATE_MANIPULATED  spliced or retouched    -> should score high
  UNRELATED                   a different scene       -> should fall below 60%

Metadata cases: full EXIF, EXIF with GPS, EXIF with an inconsistent
modification timestamp, and no EXIF at all.

Run with:  python manage.py build-corpus [--scenes N] [--seed S]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import piexif
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corpus.synth import (                                    # noqa: E402
    BENIGN_TRANSFORMS, SceneParams, manipulate_smooth_region,
    manipulate_splice, render_scene, to_jpeg_bytes, to_png_bytes,
)
from sdw.config import CORPUS_DATA_DIR, CORPUS_MANIFEST, CORPUS_DIR  # noqa: E402
from sdw.fingerprint import fingerprint_bytes                 # noqa: E402
from sdw.sources import SOURCES                               # noqa: E402

SEED_IMAGE_DIR = CORPUS_DIR / "seed_images"

#: How many protected images the demo user owns.
N_SEEDS = 6

#: Ground-truth labels.
L_EXACT = "EXACT_COPY"
L_NEAR_GENUINE = "NEAR_DUPLICATE_GENUINE"
L_NEAR_MANIPULATED = "NEAR_DUPLICATE_MANIPULATED"
L_UNRELATED = "UNRELATED"

#: Metadata treatments applied to candidates, in rotation.
META_FULL = "full_exif"
META_GPS = "exif_with_gps"
META_INCONSISTENT = "exif_inconsistent_timestamps"
META_NONE = "no_exif"
META_MODES = (META_FULL, META_GPS, META_INCONSISTENT, META_NONE)

_CAMERAS = [
    (b"Canon", b"Canon EOS 90D"),
    (b"NIKON CORPORATION", b"NIKON D7500"),
    (b"SONY", b"ILCE-7M3"),
    (b"Apple", b"iPhone 14 Pro"),
    (b"samsung", b"SM-S918B"),
    (b"Google", b"Pixel 8"),
]
_EDITORS = [
    b"Adobe Photoshop 25.3 (Windows)",
    b"GIMP 2.10.36",
    b"Affinity Photo 2.4",
    b"Snapseed 2.21",
    b"Topaz Photo AI 3.0",
]
_PLAIN_SOFTWARE = [b"Camera Firmware 1.4.2", b"Android 14", b"iOS 17.4"]


def _exif_bytes(rng: np.random.Generator, mode: str, width: int, height: int,
                manipulated: bool) -> bytes | None:
    """Build an EXIF block for one candidate, or None for the no-EXIF case."""
    if mode == META_NONE:
        return None

    make, model = _CAMERAS[int(rng.integers(0, len(_CAMERAS)))]
    captured = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=int(rng.integers(0, 700)), hours=int(rng.integers(0, 24)),
        minutes=int(rng.integers(0, 60)),
    )
    cap_s = captured.strftime("%Y:%m:%d %H:%M:%S").encode()

    if manipulated:
        software = _EDITORS[int(rng.integers(0, len(_EDITORS)))]
        modified = captured + timedelta(days=int(rng.integers(1, 40)))
    else:
        software = _PLAIN_SOFTWARE[int(rng.integers(0, len(_PLAIN_SOFTWARE)))]
        modified = captured

    if mode == META_INCONSISTENT:
        # Modification timestamp BEFORE capture: physically impossible.
        modified = captured - timedelta(days=int(rng.integers(1, 200)))

    zeroth = {
        piexif.ImageIFD.Make: make,
        piexif.ImageIFD.Model: model,
        piexif.ImageIFD.Software: software,
        piexif.ImageIFD.DateTime: modified.strftime("%Y:%m:%d %H:%M:%S").encode(),
        piexif.ImageIFD.Orientation: 1,
    }
    exif_ifd = {
        piexif.ExifIFD.DateTimeOriginal: cap_s,
        piexif.ExifIFD.DateTimeDigitized: cap_s,
        piexif.ExifIFD.ColorSpace: 1,
        piexif.ExifIFD.PixelXDimension: width,
        piexif.ExifIFD.PixelYDimension: height,
        piexif.ExifIFD.LensModel: b"24-70mm f/2.8",
    }
    gps_ifd: dict = {}
    if mode == META_GPS:
        # Synthetic coordinates only. These are generated numbers, not any
        # real person's location.
        lat = float(rng.uniform(24.0, 37.0))
        lon = float(rng.uniform(61.0, 77.0))

        def dms(value: float):
            deg = int(value)
            minutes_f = (value - deg) * 60
            minutes = int(minutes_f)
            seconds = round((minutes_f - minutes) * 60 * 100)
            return ((deg, 1), (minutes, 1), (seconds, 100))

        gps_ifd = {
            piexif.GPSIFD.GPSLatitudeRef: b"N",
            piexif.GPSIFD.GPSLatitude: dms(lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E",
            piexif.GPSIFD.GPSLongitude: dms(lon),
            piexif.GPSIFD.GPSAltitudeRef: 0,
            piexif.GPSIFD.GPSAltitude: (int(rng.uniform(5, 2500) * 100), 100),
            piexif.GPSIFD.GPSDateStamp: captured.strftime("%Y:%m:%d").encode(),
        }

    return piexif.dump({"0th": zeroth, "Exif": exif_ifd, "GPS": gps_ifd,
                        "1st": {}, "thumbnail": None})


def _write_candidate(path: Path, img: Image.Image, exif: bytes | None,
                     quality: int, as_png: bool) -> bytes:
    """Write one candidate to disk and return the exact bytes stored."""
    if as_png:
        data = to_png_bytes(img)          # PNG carries no EXIF here
    else:
        import io

        buf = io.BytesIO()
        kwargs = {"quality": quality, "subsampling": 2}
        if exif:
            kwargs["exif"] = exif
        img.convert("RGB").save(buf, "JPEG", **kwargs)
        data = buf.getvalue()
    path.write_bytes(data)
    return data


def build(total_scenes: int = 600, seed: int = 20260426,
          clean: bool = True, quiet: bool = False) -> dict:
    """Generate the corpus and write ``corpus/manifest.json``."""
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    if clean and CORPUS_DATA_DIR.exists():
        shutil.rmtree(CORPUS_DATA_DIR)
    CORPUS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SEED_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    available_sources = [s for s in SOURCES if s.is_available]
    all_sources = list(SOURCES)

    # ---------------------------------------------------------------- seeds
    # The six protected images. These are what the demo user uploads.
    seed_records = []
    seed_images: list[Image.Image] = []
    seed_bytes: list[bytes] = []
    for i in range(N_SEEDS):
        scene_seed = seed + 100_000 + i
        img = render_scene(SceneParams(seed=scene_seed))
        exif = _exif_bytes(rng, META_FULL, img.width, img.height, manipulated=False)
        name = f"protected_{i + 1:02d}.jpg"
        data = _write_candidate(SEED_IMAGE_DIR / name, img, exif, 92, as_png=False)
        # Re-read so the in-memory image matches the stored bytes exactly.
        with Image.open(SEED_IMAGE_DIR / name) as reread:
            reread.load()
            seed_images.append(reread.convert("RGB"))
        seed_bytes.append(data)
        fp = fingerprint_bytes(data)
        seed_records.append({
            "index": i,
            "filename": name,
            "path": str((SEED_IMAGE_DIR / name).relative_to(CORPUS_DIR.parent)),
            "scene_seed": scene_seed,
            "sha256": fp.sha256,
            "phash": fp.phash_hex,
            "width": fp.width,
            "height": fp.height,
            "size_bytes": fp.size_bytes,
        })
        if not quiet:
            print(f"  seed {i + 1}/{N_SEEDS}: {name} sha={fp.sha256[:12]} "
                  f"phash={fp.phash_hex}")

    # ----------------------------------------------------------- candidates
    candidates: list[dict] = []
    cand_n = 0
    meta_cycle = 0

    def next_meta() -> str:
        nonlocal meta_cycle
        mode = META_MODES[meta_cycle % len(META_MODES)]
        meta_cycle += 1
        return mode

    def add_candidate(img: Image.Image, label: str, seed_index: int | None,
                      derived_from: str | None, transform: str,
                      manipulated: bool, source, meta_mode: str,
                      as_png: bool = False,
                      exact_bytes: bytes | None = None) -> dict:
        nonlocal cand_n
        cand_n += 1
        cid = f"CAND-{cand_n:05d}"
        rel = f"{source.category}/{source.source_id}/{cid}.{'png' if as_png else 'jpg'}"
        path = CORPUS_DATA_DIR / rel
        path.parent.mkdir(parents=True, exist_ok=True)

        if exact_bytes is not None:
            # Byte-identical re-post: write the original bytes verbatim so the
            # SHA-256 matches exactly.
            path.write_bytes(exact_bytes)
            data = exact_bytes
        else:
            exif = _exif_bytes(rng, meta_mode, img.width, img.height, manipulated)
            data = _write_candidate(path, img, exif,
                                    int(rng.integers(72, 94)), as_png)
        fp = fingerprint_bytes(data)
        collected = (datetime(2026, 1, 1, tzinfo=timezone.utc)
                     + timedelta(days=int(rng.integers(0, 330)),
                                 seconds=int(rng.integers(0, 86400))))
        rec = {
            "candidate_id": cid,
            "relpath": rel,
            "source_id": source.source_id,
            "source_name": source.name,
            "source_category": source.category,
            "source_url": source.url_for(cid),
            "post_reference": f"{source.source_id}/post/{cand_n:06d}",
            "collected_at": collected.isoformat(),
            "sha256": fp.sha256,
            "phash": fp.phash_hex,
            "width": fp.width,
            "height": fp.height,
            "size_bytes": fp.size_bytes,
            "format": fp.pillow_format,
            "ground_truth": label,
            "is_manipulated": bool(manipulated),
            "derived_from_seed_index": seed_index,
            "derived_from_sha256": derived_from,
            "transform": transform,
            "metadata_mode": meta_mode,
        }
        candidates.append(rec)
        return rec

    # --- related candidates: one group per protected seed image ----------
    for i, (seed_img, s_bytes) in enumerate(zip(seed_images, seed_bytes)):
        # 1) exact byte-identical copy
        src = available_sources[int(rng.integers(0, len(available_sources)))]
        add_candidate(seed_img, L_EXACT, i, seed_records[i]["sha256"],
                      "identical_bytes", False, src, META_FULL,
                      exact_bytes=s_bytes)

        # 2) genuine near-duplicates, one per benign transform
        for tname, tfn in BENIGN_TRANSFORMS:
            src = available_sources[int(rng.integers(0, len(available_sources)))]
            add_candidate(tfn(seed_img, rng), L_NEAR_GENUINE, i,
                          seed_records[i]["sha256"], tname, False, src,
                          next_meta(), as_png=(tname == "rescaled" and i % 3 == 0))

        # 3) manipulated versions
        donor = seed_images[(i + 3) % N_SEEDS]
        src = available_sources[int(rng.integers(0, len(available_sources)))]
        add_candidate(manipulate_splice(seed_img, donor, rng),
                      L_NEAR_MANIPULATED, i, seed_records[i]["sha256"],
                      "spliced_region", True, src, next_meta())
        src = available_sources[int(rng.integers(0, len(available_sources)))]
        add_candidate(manipulate_smooth_region(seed_img, rng),
                      L_NEAR_MANIPULATED, i, seed_records[i]["sha256"],
                      "retouched_region", True, src, next_meta())

        # 4) one copy planted on an OFFLINE source: it must never be reported,
        #    because that source is skipped. Demonstrates scope restriction.
        offline = [s for s in all_sources if not s.is_available]
        if offline:
            src = offline[i % len(offline)]
            add_candidate(BENIGN_TRANSFORMS[1][1](seed_img, rng),
                          L_NEAR_GENUINE, i, seed_records[i]["sha256"],
                          "recompressed_on_unavailable_source", False, src,
                          next_meta())

    related_count = len(candidates)

    # --- unrelated filler, spread over every source ----------------------
    remaining = max(0, total_scenes - related_count)
    for j in range(remaining):
        scene_seed = seed + 500_000 + j
        img = render_scene(SceneParams(seed=scene_seed))
        src = all_sources[j % len(all_sources)]
        manipulated = bool(rng.random() < 0.22)   # some unrelated are also edits
        if manipulated:
            donor = render_scene(SceneParams(seed=scene_seed + 7777))
            img = (manipulate_splice(img, donor, rng) if rng.random() < 0.6
                   else manipulate_smooth_region(img, rng))
        rec = add_candidate(img, L_UNRELATED, None, None,
                            "independent_scene" + ("_manipulated" if manipulated else ""),
                            manipulated, src, next_meta())
        rec["scene_seed"] = scene_seed
        if not quiet and (j + 1) % 100 == 0:
            print(f"  unrelated {j + 1}/{remaining} ...")

    # ------------------------------------------------------------- manifest
    by_source: dict[str, int] = {}
    by_category: dict[str, int] = {}
    by_label: dict[str, int] = {}
    by_meta: dict[str, int] = {}
    for c in candidates:
        by_source[c["source_id"]] = by_source.get(c["source_id"], 0) + 1
        by_category[c["source_category"]] = by_category.get(c["source_category"], 0) + 1
        by_label[c["ground_truth"]] = by_label.get(c["ground_truth"], 0) + 1
        by_meta[c["metadata_mode"]] = by_meta.get(c["metadata_mode"], 0) + 1

    manifest = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "corpus/build_corpus.py",
        "seed": seed,
        "build_seconds": round(time.perf_counter() - t_start, 2),
        "data_root": str(CORPUS_DATA_DIR.relative_to(CORPUS_DIR.parent)),
        "notice": (
            "FULLY SYNTHETIC, LOCALLY GENERATED DATASET. No real photograph "
            "and no real person's image is present. Every 'source' is an "
            "offline simulated stand-in; no live crawling, no platform API "
            "call and no Tor access occurs. Coverage is NOT exhaustive."
        ),
        "protected_seeds": seed_records,
        "counts": {
            "candidates": len(candidates),
            "related": related_count,
            "unrelated": len(candidates) - related_count,
            "by_source": by_source,
            "by_category": by_category,
            "by_ground_truth": by_label,
            "by_metadata_mode": by_meta,
        },
        "candidates": candidates,
    }
    CORPUS_MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    if not quiet:
        total_bytes = sum(c["size_bytes"] for c in candidates)
        print(f"\n  candidates : {len(candidates)}")
        print(f"  on disk    : {total_bytes / 1048576:.1f} MiB")
        print(f"  by category: {by_category}")
        print(f"  by label   : {by_label}")
        print(f"  by metadata: {by_meta}")
        print(f"  manifest   : {CORPUS_MANIFEST}")
        print(f"  elapsed    : {manifest['build_seconds']}s")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the authorized candidate corpus.")
    ap.add_argument("--scenes", type=int, default=600,
                    help="total candidate images to generate (default 600)")
    ap.add_argument("--seed", type=int, default=20260426,
                    help="PRNG seed; the corpus is fully reproducible from it")
    ap.add_argument("--keep", action="store_true",
                    help="do not wipe corpus/data first")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    build(total_scenes=args.scenes, seed=args.seed,
          clean=not args.keep, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
