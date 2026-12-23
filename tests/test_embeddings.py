"""Optional deep-embedding module: skipped when torch/weights are unavailable."""
import numpy as np
import pytest
from PIL import ImageOps

from sdw import embeddings as EM
from tests.test_matching import textured

pytestmark = pytest.mark.skipif(not EM.available(), reason="torch/transformers/weights not installed")


def test_embeddings_are_unit_vectors():
    v = EM.embed([textured(1), textured(2)])
    assert v.shape == (2, EM.DIM)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)


def test_mirrored_copy_is_closer_than_unrelated_image():
    img = textured(1)
    q = EM.query_variants(img)
    same = EM.similarity(q, EM.embed([ImageOps.mirror(img)])[0])
    other = EM.similarity(q, EM.embed([textured(9)])[0])
    assert same > 95.0 and same > other
