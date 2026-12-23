"""Multi-stage matcher: hash ensemble, orientation handling, SIFT + RANSAC."""
import numpy as np
import pytest
from PIL import Image, ImageOps

from sdw import matching as M
from sdw_mpi.protocol import confidence_band


def textured(seed: int, size=(480, 360)) -> Image.Image:
    """Smooth multi-scale noise: plenty of SIFT keypoints, fully deterministic."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size[1], size[0]), dtype=np.float64)
    for octave, amp in ((8, 1.0), (16, 0.7), (32, 0.5), (64, 0.3)):
        small = rng.normal(size=(size[1] // octave + 2, size[0] // octave + 2))
        up = np.asarray(Image.fromarray(small.astype(np.float32), mode="F")
                        .resize(size, Image.Resampling.BICUBIC))
        acc += amp * up
    acc = (acc - acc.min()) / (acc.max() - acc.min())
    rgb = np.stack([acc, np.roll(acc, 40, 0), np.roll(acc, 90, 1)], axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


@pytest.fixture(scope="module")
def query():
    img = textured(1)
    return img, M.QueryProfile.from_image(img)


def decide(qprof, cand_img, exact=False):
    return M.decide(qprof, M.CandidateProfile.from_image(cand_img), exact)


def test_hash_shapes_and_width():
    b = M.hash_bundle(textured(2))
    assert b.shape == (2, 32) and b.dtype == np.uint8          # 2 x 256 bits
    assert M.variant_bundles(textured(2)).shape == (8, 2, 32)


def test_identical_image_scores_100_on_both_hashes(query):
    img, q = query
    sp, sd, variant = M.hash_similarity(q.variants, M.hash_bundle(img))
    assert sp == sd == 100.0 and variant == 0


@pytest.mark.parametrize("op", [ImageOps.mirror, ImageOps.flip,
                                lambda i: i.transpose(Image.Transpose.ROTATE_90),
                                lambda i: i.transpose(Image.Transpose.ROTATE_270)])
def test_flipped_and_rotated_copies_match_by_hash(query, op):
    img, q = query
    sp, sd, _ = M.hash_similarity(q.variants, M.hash_bundle(op(img)))
    assert min(sp, sd) > 95.0


def test_unrelated_images_score_near_chance(query):
    _, q = query
    scores = []
    for s in range(10, 30):
        sp, sd, _ = M.hash_similarity(q.variants, M.hash_bundle(textured(s)))
        scores.append(min(sp, sd))
    # 256-bit hashes of unrelated images sit near 50 %; 8 orientations push the
    # best-of-8 a little higher but nowhere near the 60 % rule.
    assert max(scores) < 60.0


def test_cropped_copy_is_found_by_geometry_not_hash(query):
    img, q = query
    w, h = img.size
    crop = img.crop((int(.25 * w), int(.2 * h), int(.85 * w), int(.8 * h)))
    d = decide(q, crop)
    assert d.qualifies and d.method == "GEOMETRIC"
    assert d.inliers >= M.MIN_INLIERS


def test_mirrored_and_cropped_copy_is_found(query):
    img, q = query
    w, h = img.size
    d = decide(q, ImageOps.mirror(img).crop((int(.1 * w), int(.1 * h), int(.8 * w), int(.9 * h))))
    assert d.qualifies


def test_unrelated_texture_is_rejected(query):
    _, q = query
    for s in range(40, 52):
        d = decide(q, textured(s))
        assert not d.qualifies and d.method == "NONE", f"seed {s}: {d}"


def test_geometry_is_skipped_for_texture_poor_query():
    flat = Image.new("RGB", (480, 360), (120, 130, 140))
    q = M.QueryProfile.from_image(flat)
    assert len(q.feature_sets[0][1]) < M.MIN_QUERY_FEATURES
    d = decide(q, textured(3))
    assert d.method != "GEOMETRIC"


def test_exact_match_always_qualifies(query):
    img, q = query
    d = M.decide(q, M.CandidateProfile.from_image(textured(77)), exact=True)
    assert d.qualifies and d.method == "EXACT" and d.score == 100.0


def test_ransac_is_deterministic(query):
    img, q = query
    w, h = img.size
    crop = img.crop((20, 20, w - 60, h - 40))
    first = decide(q, crop)
    assert all(decide(q, crop).inliers == first.inliers for _ in range(3))


def test_query_profile_roundtrip(query):
    _, q = query
    r = M.unpack_query_profile(M.pack_query_profile(q))
    assert np.array_equal(r.variants, q.variants)
    for (a, b), (c, d) in zip(q.feature_sets, r.feature_sets):
        assert np.array_equal(a, c) and np.array_equal(b, d)


def test_bands_reflect_the_evidence():
    assert confidence_band(100, True, "EXACT") == "EXACT"
    assert confidence_band(85, False, "GEOMETRIC", inliers=80) == "STRONG"
    assert confidence_band(70, False, "GEOMETRIC", inliers=16) == "MODERATE"
    assert confidence_band(88, False, "HASH") == "STRONG"
    assert confidence_band(72, False, "HASH") == "MODERATE"
    assert confidence_band(61, False, "HASH") == "WEAK"
    assert confidence_band(80, False) == "MODERATE"            # legacy rule unchanged
