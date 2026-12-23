"""Compare matching methods on a hard, labelled evaluation set.

The main corpus only contains mild edits (rescale, recompress, small crop,
watermark, brightness), which is exactly what a 64-bit hash handles. This
harness adds the edits that real re-posts and deliberate evasion produce:
mirroring, rotation, heavy crops, screenshots with borders, aspect changes,
stickers/overlays, colour grading and aggressive degradation, and measures
every method on the same positives and negatives.

Positives for query *i* : hard derivatives of protected seed *i*.
Negatives for query *i* : every UNRELATED corpus candidate, plus the hard
                          derivatives of the *other* seeds (so a method cannot
                          score well by calling everything a match).

Nothing here is simulated: derivatives are produced by real image operations
and every number is computed by the code in ``sdw.matching`` /
``sdw.fingerprint``. Results -> ``benchmarks/results/matcher_eval.json``.

    python benchmarks/matcher_eval.py
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sdw import matching as M                                     # noqa: E402
from sdw.fingerprint import (fingerprint_bytes, hamming_distance,  # noqa: E402
                             similarity_percent)

RESULTS = ROOT / "benchmarks" / "results"
MANIFEST = ROOT / "corpus" / "manifest.json"


# ---------------------------------------------------------------- transforms
def _jpeg(img: Image.Image, q: int) -> Image.Image:
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def t_hflip(im, rng): return _jpeg(ImageOps.mirror(im), 80)
def t_rot90(im, rng): return _jpeg(im.transpose(Image.Transpose.ROTATE_90), 80)
def t_rot180(im, rng): return _jpeg(im.transpose(Image.Transpose.ROTATE_180), 80)
def t_tilt(im, rng):
    a = float(rng.choice([-9, -6, 6, 9]))
    return _jpeg(im.rotate(a, resample=Image.Resampling.BICUBIC, expand=True,
                           fillcolor=(20, 20, 20)), 80)
def t_center_crop(im, rng):
    w, h = im.size
    return _jpeg(im.crop((int(.2 * w), int(.2 * h), int(.8 * w), int(.8 * h))), 80)
def t_corner_crop(im, rng):
    w, h = im.size
    return _jpeg(im.crop((0, 0, int(.62 * w), int(.62 * h))), 80)
def t_screenshot(im, rng):
    w, h = im.size
    canvas = Image.new("RGB", (int(w * 1.2), int(h * 1.25)), (245, 245, 245))
    canvas.paste(im, (int(.1 * w), int(.15 * h)))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, canvas.width, int(.08 * h)], fill=(60, 60, 70))
    small = canvas.resize((canvas.width // 2, canvas.height // 2), Image.Resampling.LANCZOS)
    return _jpeg(small, 45)
def t_aspect(im, rng):
    return _jpeg(im.resize((int(im.width * .7), im.height), Image.Resampling.LANCZOS), 75)
def t_overlay(im, rng):
    out = im.copy()
    d = ImageDraw.Draw(out, "RGBA")
    w, h = out.size
    d.ellipse([int(.55 * w), int(.1 * h), int(.85 * w), int(.4 * h)], fill=(255, 220, 0, 230))
    d.rectangle([int(.05 * w), int(.78 * h), int(.95 * w), int(.95 * h)], fill=(0, 0, 0, 170))
    d.text((int(.1 * w), int(.83 * h)), "SHARE IF YOU AGREE!!!", fill=(255, 255, 255, 255))
    return _jpeg(out, 78)
def t_grayscale(im, rng): return _jpeg(ImageOps.grayscale(im).convert("RGB"), 80)
def t_sepia(im, rng):
    g = ImageOps.grayscale(im)
    return _jpeg(ImageOps.colorize(g, (30, 15, 0), (255, 235, 200)), 80)
def t_degraded(im, rng):
    small = im.resize((im.width // 3, im.height // 3), Image.Resampling.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(1.0))
    arr = np.asarray(small, dtype=np.float32) + rng.normal(0, 6, (small.height, small.width, 3))
    noisy = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return _jpeg(noisy, 22)
def t_contrast(im, rng):
    return _jpeg(ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.25)).enhance(1.5), 80)
def t_flip_crop(im, rng):
    w, h = im.size
    return _jpeg(ImageOps.mirror(im).crop((int(.1 * w), int(.1 * h), int(.75 * w), int(.9 * h))), 70)

HARD = (("mirrored", t_hflip), ("rotated_90", t_rot90), ("rotated_180", t_rot180),
        ("tilted", t_tilt), ("center_crop", t_center_crop), ("corner_crop", t_corner_crop),
        ("screenshot", t_screenshot), ("aspect_squeeze", t_aspect),
        ("overlay_sticker", t_overlay), ("grayscale", t_grayscale), ("sepia", t_sepia),
        ("degraded", t_degraded), ("contrast_boost", t_contrast),
        ("mirrored_and_cropped", t_flip_crop))


# ------------------------------------------------------------------- methods
def classic_score(q_img, c_img):
    q = fingerprint_bytes(_bytes(q_img)).phash
    c = fingerprint_bytes(_bytes(c_img)).phash
    return similarity_percent(q, c)


def _bytes(img):
    b = io.BytesIO()
    img.convert("RGB").save(b, "PNG")
    return b.getvalue()


def synthetic_queries() -> list[Image.Image]:
    seeds = sorted((MANIFEST.parent / "seed_images").glob("protected_*.jpg"))
    out = []
    for sp in seeds:
        with Image.open(sp) as im:
            im.load()
            out.append(im.convert("RGB"))
    return out


def natural_queries() -> list[Image.Image]:
    """Four distinct, non-overlapping windows of two CC-BY photographs that ship
    inside scikit-learn (loaded at run time, never copied into this repo)."""
    from sklearn.datasets import load_sample_images
    out = []
    for arr in load_sample_images().images:
        im = Image.fromarray(arr)
        w, h = im.size
        for box in ((0, 0, w // 2, h), (w // 2, 0, w, h)):
            out.append(im.crop(box).resize((384, 512), Image.Resampling.LANCZOS))
    return out


def evaluate(queries: list[Image.Image], trials_per_transform: int = 1) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    root = MANIFEST.parent
    rng = np.random.default_rng(424242)

    # ---- profiles for the 546 unrelated corpus candidates -----------------
    t0 = time.perf_counter()
    unrelated = [c for c in manifest["candidates"] if c["ground_truth"] == "UNRELATED"]
    neg_items = []
    for c in unrelated:
        with Image.open(root / "data" / c["relpath"]) as im:
            im.load()
            neg_items.append(("UNRELATED", None, im.convert("RGB")))

    # ---- hard derivatives --------------------------------------------------
    deriv = []   # (kind, seed_index, image)
    for si, base in enumerate(queries):
        for name, fn in HARD:
            for _ in range(trials_per_transform):
                deriv.append((name, si, fn(base, rng)))
    print(f"built {len(deriv)} hard derivatives + {len(neg_items)} unrelated "
          f"in {time.perf_counter()-t0:.1f}s")

    all_cands = [(k, si, im) for k, si, im in deriv] + neg_items
    # Precompute candidate-side data once.
    t0 = time.perf_counter()
    c_prof = [M.CandidateProfile.from_image(im) for _, _, im in all_cands]
    t_cand = time.perf_counter() - t0
    c_classic = [fingerprint_bytes(_bytes(im)).phash for _, _, im in all_cands]

    rows = []       # one per (query, candidate)
    t_decide = 0.0
    n_decide = 0
    for qi, qimg in enumerate(queries):
        qprof = M.QueryProfile.from_image(qimg)
        qclassic = fingerprint_bytes(_bytes(qimg)).phash
        for ci, (kind, si, _) in enumerate(all_cands):
            positive = (si == qi)
            t0 = time.perf_counter()
            d = M.decide(qprof, c_prof[ci], exact=False)
            t_decide += time.perf_counter() - t0
            n_decide += 1
            rows.append({
                "q": qi, "kind": kind, "positive": positive,
                "classic64": similarity_percent(qclassic, c_classic[ci]),
                "hash_min": d.hash_score, "inliers": d.inliers,
                "ratio_matches": d.ratio_matches, "method": d.method,
                "qualifies": d.qualifies, "score": d.score,
            })
    return {"rows": rows, "per_decision_ms": 1000 * t_decide / n_decide,
            "candidate_profile_ms": 1000 * t_cand / len(all_cands)}


def summarise(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]

    def stats(pred):
        tp = sum(1 for r in pos if pred(r)); fn = len(pos) - tp
        fp = sum(1 for r in neg if pred(r)); tn = len(neg) - fp
        return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "recall_pct": round(100 * tp / max(1, len(pos)), 1),
                "precision_pct": round(100 * tp / max(1, tp + fp), 1),
                "fp_rate_pct": round(100 * fp / max(1, len(neg)), 3)}

    methods = {
        "classic 64-bit pHash >= 60%": lambda r: r["classic64"] >= 60.0,
        "classic 64-bit pHash >= 75%": lambda r: r["classic64"] >= 75.0,
        "hash ensemble only (2x256-bit, 8 orientations) >= 60%": lambda r: r["hash_min"] >= 60.0,
        "local features + RANSAC only": lambda r: r["method"] == "GEOMETRIC",
        "multi-stage (geometric OR both hashes agree)": lambda r: r["qualifies"],
    }
    out = {"positives": len(pos), "negatives": len(neg),
           "methods": {k: stats(f) for k, f in methods.items()}}
    kinds = sorted({r["kind"] for r in pos})
    out["recall_by_transform"] = {
        k: {m: round(100 * sum(1 for r in pos if r["kind"] == k and f(r))
                     / max(1, sum(1 for r in pos if r["kind"] == k)), 1)
            for m, f in methods.items()} for k in kinds}
    # Inlier distributions - this is what justifies the verification floor.
    pi = np.array([r["inliers"] for r in pos]); ni = np.array([r["inliers"] for r in neg])
    out["inliers"] = {
        "positives": {"min": int(pi.min()), "p10": float(np.percentile(pi, 10)),
                      "median": float(np.median(pi)), "max": int(pi.max())},
        "negatives": {"median": float(np.median(ni)),
                      "p99": float(np.percentile(ni, 99)), "max": int(ni.max())},
    }
    return out


def corpus_eval() -> dict:
    """Classic vs multistage on the main corpus (mild edits, 6 queries)."""
    from sdw.sources import resolve_scope
    manifest = json.loads(MANIFEST.read_text())
    root = MANIFEST.parent.parent
    allowed = set(resolve_scope("GENERAL", None, None)["source_ids"])
    cands = [c for c in manifest["candidates"] if c["source_id"] in allowed]
    profs = []
    for c in cands:
        with Image.open(root / "corpus" / "data" / c["relpath"]) as im:
            im.load()
            profs.append(M.CandidateProfile.from_image(im))
    rows = []
    for si, seed in enumerate(manifest["protected_seeds"]):
        with Image.open(root / seed["path"]) as im:
            im.load()
            qp = M.QueryProfile.from_image(im)
        qh = int(seed["phash"], 16)
        for c, cp in zip(cands, profs):
            d = M.decide(qp, cp, c["sha256"] == seed["sha256"])
            rows.append({"positive": c["derived_from_seed_index"] == si or c["sha256"] == seed["sha256"],
                         "kind": c["ground_truth"],
                         "classic60": similarity_percent(qh, int(c["phash"], 16)) >= 60.0,
                         "classic75": similarity_percent(qh, int(c["phash"], 16)) >= 75.0,
                         "multistage": d.qualifies, "method": d.method})
    pos = [r for r in rows if r["positive"]]; neg = [r for r in rows if not r["positive"]]
    out = {"positives": len(pos), "negatives": len(neg), "methods": {}}
    for k in ("classic60", "classic75", "multistage"):
        tp = sum(r[k] for r in pos); fp = sum(r[k] for r in neg)
        out["methods"][k] = {"tp": tp, "fn": len(pos) - tp, "fp": fp,
                             "recall_pct": round(100 * tp / len(pos), 1),
                             "precision_pct": round(100 * tp / max(1, tp + fp), 1)}
    return out


def run_set(name: str, queries: list[Image.Image]) -> dict:
    ev = evaluate(queries)
    summary = summarise(ev["rows"])
    summary["query_keypoints"] = [len(M.extract_features(q)[0]) for q in queries]
    summary["timing_ms"] = {"per_candidate_decision": round(ev["per_decision_ms"], 2),
                            "per_candidate_profile": round(ev["candidate_profile_ms"], 2)}
    summary["thresholds"] = {"MIN_INLIERS": M.MIN_INLIERS,
                             "MIN_INLIER_FRACTION": M.MIN_INLIER_FRACTION,
                             "HASH_AGREE_THRESHOLD": M.HASH_AGREE_THRESHOLD}
    print(f"=== {name} ===")
    print(json.dumps({k: summary[k] for k in ("positives", "negatives", "query_keypoints",
                                              "methods", "inliers", "timing_ms")}, indent=1))
    return summary


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    sets = {"synthetic_protected_seeds": run_set("synthetic", synthetic_queries())}
    try:
        sets["natural_photo_windows"] = run_set("natural", natural_queries())
    except ImportError:
        print("scikit-learn not installed: skipping the natural-photo set")
    sets["main_corpus_mild_edits"] = corpus_eval()
    print(json.dumps(sets["main_corpus_mild_edits"], indent=1))
    (RESULTS / "matcher_eval.json").write_text(json.dumps(sets, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
