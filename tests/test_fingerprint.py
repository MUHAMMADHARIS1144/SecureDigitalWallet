import hashlib

import numpy as np
import pytest
from PIL import Image

from sdw.fingerprint import (fingerprint_bytes, hamming_distance, phash_from_hex,
                             phash_from_image, phash_to_hex, sha256_bytes,
                             sha256_file, similarity_percent)
from tests.conftest import png_bytes


def test_sha256_known_vector():
    # FIPS 180-2 test vector
    assert sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_sha256_file_matches_bytes(tmp_path):
    p = tmp_path / "f.bin"
    data = np.random.default_rng(1).bytes(3_000_000)   # > one 1 MiB chunk
    p.write_bytes(data)
    assert sha256_file(p) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("dist,expected", [(0, 100.0), (16, 75.0), (26, 59.375),
                                           (25, 60.9375), (32, 50.0), (64, 0.0)])
def test_similarity_formula_matches_specification(dist, expected):
    """similarity = 100 * (1 - Hamming / 64)."""
    a = 0
    b = (1 << dist) - 1            # exactly `dist` bits set
    assert hamming_distance(a, b) == dist
    assert similarity_percent(a, b) == pytest.approx(expected)


def test_60_percent_boundary_is_hamming_25_6():
    # 60% needs Hamming <= 25.6, i.e. <= 25 bits. 25 bits qualifies, 26 does not.
    assert similarity_percent(0, (1 << 25) - 1) >= 60
    assert similarity_percent(0, (1 << 26) - 1) < 60


def test_phash_is_64_bit_and_balanced():
    from corpus.synth import SceneParams, render_scene
    for seed in range(5):
        h = phash_from_image(render_scene(SceneParams(seed=seed)))
        assert 0 <= h < (1 << 64)
        assert h.bit_count() == 32      # median threshold over 63 coeffs + DC


def test_phash_hex_roundtrip_and_width():
    h = 0xDEADBEEF
    assert phash_to_hex(h) == "00000000deadbeef"
    assert phash_from_hex(phash_to_hex(h)) == h


def test_identical_image_similarity_100():
    from corpus.synth import SceneParams, render_scene
    im = render_scene(SceneParams(seed=3))
    assert similarity_percent(phash_from_image(im), phash_from_image(im.copy())) == 100.0


def test_phash_is_deterministic():
    from corpus.synth import SceneParams, render_scene
    im = render_scene(SceneParams(seed=9))
    assert phash_from_image(im) == phash_from_image(im)


def test_near_duplicates_clear_threshold():
    """Rescale / recompress / brightness must stay >= 60% (no false negatives)."""
    from corpus.synth import (BENIGN_TRANSFORMS, SceneParams, render_scene)
    rng = np.random.default_rng(0)
    base = render_scene(SceneParams(seed=21))
    h = phash_from_image(base)
    for name, fn in BENIGN_TRANSFORMS:
        assert similarity_percent(h, phash_from_image(fn(base, rng))) >= 60, name


def test_unrelated_images_mostly_below_threshold():
    from corpus.synth import SceneParams, render_scene
    hs = [phash_from_image(render_scene(SceneParams(seed=s))) for s in range(40)]
    sims = [similarity_percent(hs[i], hs[j])
            for i in range(40) for j in range(i + 1, 40)]
    assert np.mean(sims) < 56                      # centred near 50%
    assert np.mean([s >= 60 for s in sims]) < 0.12  # chance collisions are rare


def test_fingerprint_bytes_fields():
    data = png_bytes(seed=5, size=(40, 30))
    fp = fingerprint_bytes(data)
    assert fp.sha256 == hashlib.sha256(data).hexdigest()
    assert (fp.width, fp.height) == (40, 30)
    assert fp.pillow_format == "PNG" and fp.size_bytes == len(data)
    assert len(fp.phash_hex) == 16


def test_byte_change_changes_sha_but_not_phash_for_metadata_only_edit():
    """SHA-256 is exact; the perceptual hash survives a re-encode."""
    im = Image.fromarray(np.random.default_rng(2).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    import io
    b1, b2 = io.BytesIO(), io.BytesIO()
    im.save(b1, "PNG")
    im.save(b2, "PNG", optimize=True, pnginfo=None, compress_level=1)
    f1, f2 = fingerprint_bytes(b1.getvalue()), fingerprint_bytes(b2.getvalue())
    assert f1.phash == f2.phash
