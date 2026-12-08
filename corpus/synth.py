"""Deterministic synthetic image generator for the authorized test corpus.

Assignment section 9 requires synthetic or consented images. Everything this
project searches is produced here from a seeded PRNG, so no real person's
photograph is ever involved, and the whole dataset is reproducible from a
single integer seed.

Two families of transform are provided:

``benign_*``
    Operations that preserve the depicted content (rescale, re-encode,
    watermark, crop, brightness). These create *near-duplicates* that should
    still clear the 60% perceptual-similarity threshold.

``manipulate_*``
    Operations that splice content from a second image into the first, the way
    a face-swap or object-removal edit would. These leave genuine, measurable
    forensic traces - local noise-variance discontinuity, blur inconsistency
    and double-JPEG blocking mismatch - which is what the deepfake classifier
    is trained to pick up.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

__all__ = [
    "SceneParams",
    "ARCHETYPES",
    "render_scene",
    "benign_rescale",
    "benign_recompress",
    "benign_watermark",
    "benign_crop",
    "benign_brightness",
    "manipulate_splice",
    "manipulate_smooth_region",
    "to_jpeg_bytes",
    "to_png_bytes",
    "BENIGN_TRANSFORMS",
]

DEFAULT_SIZE = (512, 384)


# ---------------------------------------------------------------------------
# Scene synthesis
# ---------------------------------------------------------------------------
#: Distinct compositional archetypes. Using several structurally different
#: layouts (rather than one template with jittered parameters) is what keeps
#: the perceptual hashes of *unrelated* images far apart: a DCT hash encodes
#: low-frequency layout, so a corpus of near-identical compositions would make
#: every image look ~55% similar to every other and render the 60% threshold
#: useless. See docs/DATASET.md for the measured separation.
ARCHETYPES = ("landscape", "portrait", "geometric", "radial", "bands", "blobs")


@dataclass(frozen=True)
class SceneParams:
    """Everything that makes one scene distinct, derived from a seed."""

    seed: int
    width: int = DEFAULT_SIZE[0]
    height: int = DEFAULT_SIZE[1]
    archetype: str | None = None   # None -> chosen from the seed


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    i = int(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    i %= 6
    r, g, b = [
        (v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)
    ][i]
    return int(r * 255), int(g * 255), int(b * 255)


def _rand_rgb(rng: np.random.Generator, s=(0.2, 0.8), v=(0.25, 0.95)):
    return _hsv_to_rgb(float(rng.uniform(0, 1)),
                       float(rng.uniform(*s)), float(rng.uniform(*v)))


def _draw_face(draw: ImageDraw.ImageDraw, rng: np.random.Generator,
               cx: int, cy: int, fw: int, fh: int) -> None:
    """Draw a portrait-like subject: oval, two eyes, a mouth arc.

    A face-shaped region gives the splice manipulations a meaningful target
    and gives the scene internal mid-frequency structure.
    """
    skin = _hsv_to_rgb(float(rng.uniform(0.03, 0.11)),
                       float(rng.uniform(0.30, 0.62)),
                       float(rng.uniform(0.55, 0.95)))
    draw.ellipse([cx - fw // 2, cy - fh // 2, cx + fw // 2, cy + fh // 2],
                 fill=skin + (255,))
    eye_dy = cy - fh // 8
    eye_dx = fw // 4
    er = max(2, fw // 12)
    for ex in (cx - eye_dx, cx + eye_dx):
        draw.ellipse([ex - er, eye_dy - er, ex + er, eye_dy + er],
                     fill=(248, 248, 250, 255))
        draw.ellipse([ex - er // 2, eye_dy - er // 2,
                      ex + er // 2, eye_dy + er // 2], fill=(30, 30, 40, 255))
    mw = max(3, fw // 3)
    draw.arc([cx - mw, cy + fh // 10, cx + mw, cy + fh // 3],
             start=10, end=170, fill=(120, 60, 60, 255), width=max(2, fw // 18))


def _scene_landscape(img, draw, rng, w, h):
    """Sky gradient, horizon, sun, hills, small distant subject."""
    top = np.array(_rand_rgb(rng, (0.25, 0.7), (0.70, 0.98)), dtype=np.float64)
    bot = np.array(_rand_rgb(rng, (0.15, 0.55), (0.40, 0.85)), dtype=np.float64)
    ramp = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None, None]
    canvas = np.repeat(top[None, None, :] * (1 - ramp)
                       + bot[None, None, :] * ramp, w, axis=1)
    horizon = int(h * float(rng.uniform(0.35, 0.80)))
    ground = np.array(_rand_rgb(rng, (0.3, 0.75), (0.20, 0.60)), dtype=np.float64)
    gramp = np.linspace(0.7, 1.3, h - horizon, dtype=np.float64)[:, None, None]
    canvas[horizon:, :, :] = np.clip(ground[None, None, :] * gramp, 0, 255)
    img.paste(Image.fromarray(canvas.astype(np.uint8), "RGB"), (0, 0))

    sx, sy = int(rng.uniform(0.05, 0.95) * w), int(rng.uniform(0.05, 0.5) * max(1, horizon))
    srad = int(rng.uniform(0.03, 0.12) * w)
    for k in range(6, 0, -1):
        r = max(1, srad * k // 2)
        draw.ellipse([sx - r, sy - r, sx + r, sy + r],
                     fill=(255, 250, 225, int(26 + 150 / k)))
    for _ in range(int(rng.integers(2, 8))):
        bw, bh = int(rng.uniform(0.08, 0.50) * w), int(rng.uniform(0.05, 0.40) * h)
        bx = int(rng.uniform(-0.10, 0.98) * w)
        col = _rand_rgb(rng)
        if rng.random() < 0.5:
            draw.ellipse([bx, horizon - bh, bx + bw, horizon + bh // 3], fill=col + (215,))
        else:
            draw.rectangle([bx, horizon - bh, bx + bw, horizon + 4], fill=col + (228,))
    if rng.random() < 0.75:
        fw = int(rng.uniform(0.08, 0.20) * w)
        _draw_face(draw, rng, int(rng.uniform(0.15, 0.85) * w),
                   int(rng.uniform(0.60, 0.90) * h), fw, int(fw * 1.3))


def _scene_portrait(img, draw, rng, w, h):
    """Close-up subject filling the frame on a flat studio backdrop."""
    bg = _rand_rgb(rng, (0.05, 0.5), (0.25, 0.9))
    img.paste(Image.new("RGB", (w, h), bg), (0, 0))
    if rng.random() < 0.6:   # backdrop sweep
        for i in range(h):
            f = i / h
            draw.line([(0, i), (w, i)],
                      fill=tuple(int(c * (0.7 + 0.5 * f)) for c in bg) + (255,))
    fw = int(rng.uniform(0.42, 0.78) * w)
    _draw_face(draw, rng, int(rng.uniform(0.35, 0.65) * w),
               int(rng.uniform(0.42, 0.62) * h), fw, int(fw * rng.uniform(1.1, 1.4)))
    # shoulders
    sw = int(fw * rng.uniform(1.3, 1.9))
    sy = int(rng.uniform(0.80, 0.98) * h)
    draw.ellipse([w // 2 - sw // 2, sy, w // 2 + sw // 2, sy + h // 2],
                 fill=_rand_rgb(rng) + (255,))


def _scene_geometric(img, draw, rng, w, h):
    """Architectural / indoor look: a mosaic of rectangles."""
    img.paste(Image.new("RGB", (w, h), _rand_rgb(rng, (0.05, 0.4), (0.15, 0.6))), (0, 0))
    cols, rows = int(rng.integers(3, 9)), int(rng.integers(2, 7))
    base_h = float(rng.uniform(0, 1))
    for cxi in range(cols):
        for ryi in range(rows):
            if rng.random() < 0.22:
                continue
            x0, y0 = cxi * w // cols, ryi * h // rows
            x1, y1 = (cxi + 1) * w // cols, (ryi + 1) * h // rows
            pad = int(rng.uniform(0, 0.12) * (x1 - x0))
            hue = (base_h + rng.uniform(-0.18, 0.18)) % 1.0
            col = _hsv_to_rgb(hue, float(rng.uniform(0.15, 0.85)),
                              float(rng.uniform(0.2, 0.98)))
            draw.rectangle([x0 + pad, y0 + pad, x1 - pad, y1 - pad], fill=col + (255,))
    if rng.random() < 0.4:
        fw = int(rng.uniform(0.12, 0.26) * w)
        _draw_face(draw, rng, int(rng.uniform(0.2, 0.8) * w),
                   int(rng.uniform(0.3, 0.8) * h), fw, int(fw * 1.3))


def _scene_radial(img, draw, rng, w, h):
    """Concentric rings / radial burst centred off-axis."""
    img.paste(Image.new("RGB", (w, h), _rand_rgb(rng, (0.1, 0.6), (0.1, 0.5))), (0, 0))
    cx, cy = int(rng.uniform(0.15, 0.85) * w), int(rng.uniform(0.15, 0.85) * h)
    rings = int(rng.integers(5, 16))
    maxr = int(max(w, h) * rng.uniform(0.6, 1.2))
    base_h = float(rng.uniform(0, 1))
    for i in range(rings, 0, -1):
        r = maxr * i // rings
        hue = (base_h + 0.5 * i / rings) % 1.0
        col = _hsv_to_rgb(hue, float(rng.uniform(0.3, 0.9)),
                          float(rng.uniform(0.3, 0.98)))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col + (255,))
    if rng.random() < 0.35:
        fw = int(rng.uniform(0.14, 0.3) * w)
        _draw_face(draw, rng, cx, cy, fw, int(fw * 1.3))


def _scene_bands(img, draw, rng, w, h):
    """Bold diagonal or vertical colour bands."""
    img.paste(Image.new("RGB", (w, h), _rand_rgb(rng)), (0, 0))
    n = int(rng.integers(3, 12))
    diag = rng.random() < 0.6
    skew = float(rng.uniform(-1.4, 1.4))
    base_h = float(rng.uniform(0, 1))
    span = w + abs(int(skew * h))
    for i in range(n + 1):
        x0 = -abs(int(skew * h)) + i * span // n
        x1 = -abs(int(skew * h)) + (i + 1) * span // n
        col = _hsv_to_rgb((base_h + 0.45 * i / max(1, n)) % 1.0,
                          float(rng.uniform(0.2, 0.9)),
                          float(rng.uniform(0.25, 0.98)))
        if diag:
            draw.polygon([(x0, 0), (x1, 0),
                          (x1 + int(skew * h), h), (x0 + int(skew * h), h)],
                         fill=col + (255,))
        else:
            draw.rectangle([x0, 0, x1, h], fill=col + (255,))
    if rng.random() < 0.35:
        fw = int(rng.uniform(0.15, 0.32) * w)
        _draw_face(draw, rng, int(rng.uniform(0.25, 0.75) * w),
                   int(rng.uniform(0.35, 0.75) * h), fw, int(fw * 1.3))


def _scene_blobs(img, draw, rng, w, h):
    """Large organic blobs scattered on a flat field."""
    img.paste(Image.new("RGB", (w, h), _rand_rgb(rng, (0.05, 0.5), (0.2, 0.85))), (0, 0))
    for _ in range(int(rng.integers(3, 11))):
        bw = int(rng.uniform(0.12, 0.55) * w)
        bh = int(rng.uniform(0.12, 0.55) * h)
        bx = int(rng.uniform(-0.1, 0.95) * w)
        by = int(rng.uniform(-0.1, 0.95) * h)
        draw.ellipse([bx, by, bx + bw, by + bh],
                     fill=_rand_rgb(rng) + (int(rng.integers(170, 256)),))
    if rng.random() < 0.4:
        fw = int(rng.uniform(0.15, 0.32) * w)
        _draw_face(draw, rng, int(rng.uniform(0.25, 0.75) * w),
                   int(rng.uniform(0.3, 0.8) * h), fw, int(fw * 1.3))


_SCENE_BUILDERS = {
    "landscape": _scene_landscape,
    "portrait": _scene_portrait,
    "geometric": _scene_geometric,
    "radial": _scene_radial,
    "bands": _scene_bands,
    "blobs": _scene_blobs,
}


def _lighting_field(rng: np.random.Generator, h: int, w: int,
                    strength: float = 0.55) -> np.ndarray:
    """A smooth random multiplicative luminance field.

    This exists for a specific, measurable reason. A 64-bit DCT perceptual
    hash reads only the top-left 8x8 low-frequency DCT block, i.e. the coarse
    light/dark layout of the frame. A corpus built from a handful of
    compositional templates keeps reusing the same few coarse layouts
    ("bright sky above, dark ground below", "bright centre"), so *unrelated*
    images collide: measured false-positive rate was 10.1% at the mandated 60%
    threshold.

    Multiplying each scene by its own random low-frequency illumination field
    randomises precisely the coefficients the hash samples, which pushes
    unrelated-pair similarity down towards the statistical floor for a 64-bit
    hash while leaving the image a plausible photograph with uneven lighting.
    Benign transforms are applied *after* this field is baked in, so
    near-duplicate similarity is unaffected.
    """
    gh, gw = int(rng.integers(3, 7)), int(rng.integers(3, 7))
    coarse = rng.uniform(1.0 - strength, 1.0 + strength, size=(gh, gw))
    field = Image.fromarray(
        (np.clip(coarse, 0.05, 2.0) * 127.5).astype(np.uint8), "L"
    ).resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(field, dtype=np.float64)[:, :, None] / 127.5


def render_scene(params: SceneParams) -> Image.Image:
    """Render a deterministic pseudo-photograph.

    The scene carries strong low-frequency structure because that is what a
    DCT perceptual hash encodes. The archetype is chosen from the seed so the
    corpus spans several genuinely different compositions.
    """
    rng = np.random.default_rng(params.seed)
    w, h = params.width, params.height
    archetype = params.archetype or ARCHETYPES[int(rng.integers(0, len(ARCHETYPES)))]
    if archetype not in _SCENE_BUILDERS:
        raise ValueError(f"Unknown archetype {archetype!r}")

    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    _SCENE_BUILDERS[archetype](img, draw, rng, w, h)

    # ---- random framing: flips and quarter turns ----------------------
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.25:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    arr = np.asarray(img, dtype=np.float64)

    # ---- per-scene illumination field (decorrelates the DCT hash) -----
    arr *= _lighting_field(rng, h, w)

    # ---- mild sensor noise + a soft vignette --------------------------
    arr += rng.normal(0.0, 2.2, arr.shape)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    arr *= (1.0 - 0.18 * np.clip(rr, 0, 1.4) ** 2)[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------
def to_jpeg_bytes(img: Image.Image, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, subsampling=2)
    return buf.getvalue()


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG", optimize=False)
    return buf.getvalue()


def _reencode(img: Image.Image, quality: int) -> Image.Image:
    with Image.open(io.BytesIO(to_jpeg_bytes(img, quality))) as out:
        out.load()
        return out.convert("RGB")


# ---------------------------------------------------------------------------
# Benign (content-preserving) transforms -> near-duplicates
# ---------------------------------------------------------------------------
def benign_rescale(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    factor = float(rng.uniform(0.45, 0.8))
    small = img.resize((max(32, int(img.width * factor)),
                        max(32, int(img.height * factor))),
                       Image.Resampling.LANCZOS)
    return small.resize(img.size, Image.Resampling.LANCZOS)


def benign_recompress(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    return _reencode(img, int(rng.integers(32, 62)))


def benign_watermark(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out, "RGBA")
    text = "(c) REPOSTED"
    x = int(rng.uniform(0.05, 0.45) * out.width)
    y = int(rng.uniform(0.05, 0.9) * out.height)
    draw.rectangle([x - 6, y - 4, x + 130, y + 18], fill=(0, 0, 0, 70))
    draw.text((x, y), text, fill=(255, 255, 255, 190))
    return out


def benign_crop(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    # A small border crop: content is intact, framing shifts slightly.
    m = float(rng.uniform(0.03, 0.08))
    box = (int(img.width * m), int(img.height * m),
           int(img.width * (1 - m)), int(img.height * (1 - m)))
    return img.crop(box).resize(img.size, Image.Resampling.LANCZOS)


def benign_brightness(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    out = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.82, 1.18)))
    return ImageEnhance.Color(out).enhance(float(rng.uniform(0.85, 1.15)))


BENIGN_TRANSFORMS = (
    ("rescaled", benign_rescale),
    ("recompressed", benign_recompress),
    ("watermarked", benign_watermark),
    ("cropped", benign_crop),
    ("brightness_shifted", benign_brightness),
)


# ---------------------------------------------------------------------------
# Manipulations -> forensically detectable edits
# ---------------------------------------------------------------------------
def manipulate_splice(img: Image.Image, donor: Image.Image,
                      rng: np.random.Generator) -> Image.Image:
    """Paste a resampled, re-compressed patch of ``donor`` over ``img``.

    This mirrors a face-swap pipeline and leaves three real traces:

    1. **Noise-variance discontinuity** - the patch is downscaled then upscaled,
       which destroys its high-frequency sensor noise relative to the host.
    2. **Blur inconsistency** - the patch boundary is feathered.
    3. **Double-JPEG mismatch** - the patch carries a second quantisation
       history that does not align with the host's 8x8 block grid.
    """
    out = img.copy().convert("RGB")
    w, h = out.size

    # Target the subject region (lower-centre), as a face edit would.
    pw = int(rng.uniform(0.18, 0.34) * w)
    ph = int(rng.uniform(0.20, 0.38) * h)
    px = int(rng.uniform(0.28, 0.72) * w) - pw // 2
    py = int(rng.uniform(0.50, 0.78) * h) - ph // 2
    px, py = max(0, min(px, w - pw)), max(0, min(py, h - ph))

    # Pull the donor patch from a random place, then resample it hard.
    dx = int(rng.uniform(0, max(1, donor.width - pw)))
    dy = int(rng.uniform(0, max(1, donor.height - ph)))
    patch = donor.convert("RGB").crop((dx, dy, dx + pw, dy + ph))
    shrink = float(rng.uniform(0.35, 0.62))
    patch = patch.resize((max(8, int(pw * shrink)), max(8, int(ph * shrink))),
                         Image.Resampling.BILINEAR)
    patch = patch.resize((pw, ph), Image.Resampling.BICUBIC)
    patch = _reencode(patch, int(rng.integers(55, 80)))   # second JPEG history

    # Elliptical feathered mask so the seam is soft, like a real composite.
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).ellipse(
        [int(pw * 0.04), int(ph * 0.04), int(pw * 0.96), int(ph * 0.96)],
        fill=255,
    )
    mask = mask.filter(ImageFilter.GaussianBlur(float(rng.uniform(1.8, 4.5))))

    # Slight colour mismatch, as unmatched lighting would produce.
    patch = ImageEnhance.Brightness(patch).enhance(float(rng.uniform(0.86, 1.16)))
    out.paste(patch, (px, py), mask)

    # Whole-image re-encode: the host is now doubly compressed too, but on a
    # different grid offset from the patch.
    return _reencode(out, int(rng.integers(68, 90)))


def manipulate_smooth_region(img: Image.Image,
                             rng: np.random.Generator) -> Image.Image:
    """Object-removal / beautification style edit: locally denoise + clone.

    Produces a region whose noise floor is far below the rest of the frame -
    the classic "retouched" signature.
    """
    out = img.copy().convert("RGB")
    w, h = out.size
    pw = int(rng.uniform(0.22, 0.42) * w)
    ph = int(rng.uniform(0.22, 0.42) * h)
    px = int(rng.uniform(0.1, 0.9) * (w - pw))
    py = int(rng.uniform(0.35, 0.9) * (h - ph))

    region = out.crop((px, py, px + pw, py + ph))
    region = region.filter(ImageFilter.GaussianBlur(float(rng.uniform(1.4, 3.0))))
    region = ImageEnhance.Sharpness(region).enhance(float(rng.uniform(1.6, 2.6)))

    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [2, 2, pw - 3, ph - 3], radius=max(4, pw // 8), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(float(rng.uniform(2.0, 5.0))))
    out.paste(region, (px, py), mask)
    return _reencode(out, int(rng.integers(70, 92)))
