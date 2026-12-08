import numpy as np
import pytest
import torch

from sdw.config import CORPUS_MANIFEST, MODEL_WEIGHTS_PATH
from sdw_cuda.detector import (CLASS_LIKELY_GENUINE, CLASS_LIKELY_MANIPULATED,
                               CLASS_UNCERTAIN, CLASS_UNSUPPORTED,
                               DeepfakeDetector, DetectorUnavailable,
                               UNCERTAIN_MARGIN)

pytestmark = pytest.mark.skipif(not MODEL_WEIGHTS_PATH.exists(),
                                reason="classifier weights not trained")


@pytest.fixture(scope="module")
def det():
    return DeepfakeDetector(threshold=50)


def _paths(corpus, manipulated, n):
    root = CORPUS_MANIFEST.parent / "data"
    sel = [c for c in corpus["candidates"] if c["is_manipulated"] == manipulated
           and c["format"] == "JPEG"][:n]
    return [root / c["relpath"] for c in sel]


def test_score_is_0_to_100_with_model_name_and_threshold(det, corpus):
    out = det.analyse_paths(_paths(corpus, True, 4))
    for d in out:
        assert 0.0 <= d.likelihood <= 100.0
        assert d.model_name == "SDW-ForensicCNN" and d.threshold_used == 50
        assert d.classification in {CLASS_LIKELY_MANIPULATED, CLASS_LIKELY_GENUINE,
                                    CLASS_UNCERTAIN}


def test_threshold_is_configurable(corpus):
    p = _paths(corpus, True, 3)
    for thr in (20, 80):
        d = DeepfakeDetector(threshold=thr)
        assert all(x.threshold_used == thr for x in d.analyse_paths(p))


def test_classification_follows_threshold_and_uncertain_band(det):
    thr = det.threshold
    assert det._classify(thr + UNCERTAIN_MARGIN + 1) == CLASS_LIKELY_MANIPULATED
    assert det._classify(thr - UNCERTAIN_MARGIN - 1) == CLASS_LIKELY_GENUINE
    assert det._classify(thr) == CLASS_UNCERTAIN
    assert det._classify(thr + UNCERTAIN_MARGIN) == CLASS_UNCERTAIN


def test_unsupported_images_are_explicit_not_fatal(det, corpus, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"this is not an image")
    tiny = tmp_path / "tiny.png"
    from PIL import Image
    Image.new("RGB", (4, 4)).save(tiny)
    good = _paths(corpus, False, 1)[0]
    out = det.analyse_paths([bad, good, tiny, tmp_path / "missing.png"])
    assert len(out) == 4
    assert out[0].classification == CLASS_UNSUPPORTED and out[0].likelihood is None
    assert out[1].likelihood is not None             # one bad file didn't abort
    assert out[2].classification == CLASS_UNSUPPORTED
    assert out[3].classification == CLASS_UNSUPPORTED
    assert "could not be decoded" in out[0].notes


def test_backend_is_reported_honestly(det):
    s = det.backend_summary
    if torch.cuda.is_available():
        assert s["compute_backend"] == "cuda" and s["device_name"]
    else:
        assert s["compute_backend"] == "cpu-fallback"
        assert s["device_name"] is None
        assert "No NVIDIA GPU" in s["limitation_note"]
        assert s["preprocess_backend"] == "numpy-fallback"


@pytest.mark.skipif(torch.cuda.is_available(), reason="GPU present")
def test_forcing_cuda_without_gpu_raises():
    with pytest.raises(DetectorUnavailable, match="No NVIDIA GPU"):
        DeepfakeDetector(force_backend="cuda")


def test_missing_weights_gives_actionable_error(tmp_path):
    with pytest.raises(DetectorUnavailable, match="train-detector"):
        DeepfakeDetector(weights_path=tmp_path / "nope.pt")


def test_timing_fields_recorded(det, corpus):
    d = det.analyse_paths(_paths(corpus, False, 2))[0]
    assert d.preprocess_ms > 0 and d.inference_ms > 0
    assert d.h2d_ms >= 0 and d.d2h_ms >= 0


def test_scores_are_deterministic(det, corpus):
    p = _paths(corpus, True, 3)
    a = [x.likelihood for x in det.analyse_paths(p)]
    b = [x.likelihood for x in det.analyse_paths(p)]
    assert a == b


def test_manipulated_scores_exceed_genuine_on_unseen_corpus(det, corpus):
    """Held-out check on corpus images the model never trained on.

    Uses AUC (threshold-free) so the assertion measures ranking quality, not a
    cherry-picked cut-off. The corpus seeds are disjoint from training seeds.
    """
    man = [d.likelihood for d in det.analyse_paths(_paths(corpus, True, 40))]
    gen = [d.likelihood for d in det.analyse_paths(_paths(corpus, False, 40))]
    auc = np.mean([(m > g) + 0.5 * (m == g) for m in man for g in gen])
    assert auc > 0.75, f"AUC {auc:.3f}"


def test_provenance_documented():
    import json
    from sdw.config import MODEL_PROVENANCE_PATH
    prov = json.loads(MODEL_PROVENANCE_PATH.read_text())
    for key in ("model_name", "provenance", "training_data", "input_requirements",
                "metrics", "limitations", "output_semantics"):
        assert key in prov
    assert "NOT a measurement of the percentage" in prov["output_semantics"]
    assert prov["training_data"]["classes"]["genuine"] == \
        prov["training_data"]["classes"]["manipulated"]
