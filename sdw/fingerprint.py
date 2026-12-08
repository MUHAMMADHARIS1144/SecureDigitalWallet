"""Image fingerprinting: SHA-256 (exact) and DCT perceptual hash (visual).

Assignment section 3 requires both an exact byte-level fingerprint and a
perceptual fingerprint; section 4 fixes the similarity formula:

    similarity = 100 * (1 - Hamming distance / 64)

This module is deliberately dependency-light (Pillow + NumPy + SciPy) because
it is imported by the MPI workers, which run in separate processes.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.fft import dctn

from sdw.config import PHASH_BITS

#: Working resolution for the DCT. 32x32 is the canonical pHash choice: large
#: enough that the top-left 8x8 DCT block carries real low-frequency structure,
#: small enough to stay cheap.
_DCT_SIZE = 32
_LOWFREQ = 8  # 8 * 8 == 64 bits

Image.MAX_IMAGE_PIXELS = 50_000_000  # decompression-bomb guard

__all__ = [
    "Fingerprint",
    "sha256_bytes",
    "sha256_file",
    "phash_from_image",
    "phash_from_file",
    "hamming_distance",
    "similarity_percent",
    "fingerprint_file",
    "fingerprint_bytes",
    "phash_to_hex",
    "phash_from_hex",
]


# --------------------------------------------------------------------------
# SHA-256
# --------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Streaming hex SHA-256 of a file, so large images never load fully."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Perceptual hash (DCT-II, "pHash")
# --------------------------------------------------------------------------
def phash_from_image(img: Image.Image) -> int:
    """Return a 64-bit DCT perceptual hash as a Python int.

    Pipeline:
      1. convert to 8-bit greyscale (drops colour, keeps luminance structure)
      2. resize to 32x32 with Lanczos resampling
      3. 2-D DCT-II over the whole 32x32 block
      4. keep the top-left 8x8 low-frequency coefficients
      5. threshold against the *median of the 63 non-DC coefficients* - the DC
         term is excluded because it only encodes mean brightness and would
         otherwise bias the median
      6. pack row-major into 64 bits, bit 63 first

    Because step 5 uses a median, exactly half the bits are set for most
    images, which keeps the Hamming distance between unrelated images near 32
    (i.e. ~50% similarity) and leaves 60% as a meaningful threshold.
    """
    grey = img.convert("L").resize((_DCT_SIZE, _DCT_SIZE), Image.Resampling.LANCZOS)
    pixels = np.asarray(grey, dtype=np.float64)

    # DCT-II along both axes with orthonormal scaling (matches scipy default
    # norm=None * manual scaling; 'ortho' keeps magnitudes resolution-stable).
    coeffs = dctn(pixels, type=2, norm="ortho")
    low = coeffs[:_LOWFREQ, :_LOWFREQ].flatten()

    median = float(np.median(low[1:]))  # exclude DC (index 0)

    bits = 0
    for i, value in enumerate(low):
        if float(value) > median:
            bits |= 1 << (PHASH_BITS - 1 - i)
    return bits


def phash_from_file(path: str | Path) -> int:
    with Image.open(path) as img:
        img.load()
        return phash_from_image(img)


def phash_to_hex(value: int) -> str:
    """16-character zero-padded hex form, suitable for the database."""
    return f"{value & ((1 << PHASH_BITS) - 1):016x}"


def phash_from_hex(text: str) -> int:
    return int(text, 16)


# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------
def hamming_distance(a: int, b: int) -> int:
    """Number of differing bits between two perceptual hashes."""
    return int(a ^ b).bit_count()


def similarity_percent(a: int, b: int) -> float:
    """Assignment formula: 100 * (1 - Hamming / 64), clamped to [0, 100]."""
    dist = hamming_distance(a, b)
    return max(0.0, min(100.0, 100.0 * (1.0 - dist / PHASH_BITS)))


# --------------------------------------------------------------------------
# Combined fingerprint record
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Fingerprint:
    """Everything derived from one image at registration time."""

    sha256: str
    phash: int
    width: int
    height: int
    pillow_format: str
    mode: str
    size_bytes: int

    @property
    def phash_hex(self) -> str:
        return phash_to_hex(self.phash)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phash"] = self.phash_hex
        return data


def _fingerprint_from_image(img: Image.Image, data: bytes) -> Fingerprint:
    return Fingerprint(
        sha256=sha256_bytes(data),
        phash=phash_from_image(img),
        width=img.width,
        height=img.height,
        pillow_format=(img.format or "RAW"),
        mode=img.mode,
        size_bytes=len(data),
    )


def fingerprint_bytes(data: bytes) -> Fingerprint:
    """Fingerprint an in-memory image (used by the upload path)."""
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        return _fingerprint_from_image(img, data)


def fingerprint_file(path: str | Path) -> Fingerprint:
    """Fingerprint an image on disk (used by the MPI workers)."""
    raw = Path(path).read_bytes()
    return fingerprint_bytes(raw)
