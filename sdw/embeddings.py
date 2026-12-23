"""Deep image embeddings (optional matching stage).

A self-supervised vision transformer (DINOv2-small, 22 M parameters) turns an
image into a 384-d unit vector. Copies that were cropped, recoloured or
re-framed land close together in this space where bit-level hashes drift
apart. Similarity is the cosine between vectors.

The model weights are NOT part of this repository. They are downloaded from the
Hugging Face hub on first use (or loaded from ``SDW_EMBED_MODEL_DIR``). If
``torch``/``transformers`` or the weights are unavailable, ``available()`` is
False and the rest of the application simply skips this stage.

Runs on CUDA when a GPU is present, otherwise on CPU. No GPU was available
when this was developed, so only CPU timings are measured.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
from PIL import Image

MODEL_NAME = os.environ.get("SDW_EMBED_MODEL", "facebook/dinov2-small")
DIM = 384
INPUT_SIZE = 224

_state: dict = {}


def _load():
    if "model" in _state:
        return _state
    import torch
    from transformers import AutoModel
    src = os.environ.get("SDW_EMBED_MODEL_DIR") or MODEL_NAME
    model = AutoModel.from_pretrained(src).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    torch.set_grad_enabled(False)
    _state.update(model=model, device=device, torch=torch)
    return _state


def available() -> bool:
    try:
        _load()
        return True
    except Exception:                                   # noqa: BLE001
        return False


def device() -> str:
    return _load()["device"]


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _prep(img: Image.Image) -> np.ndarray:
    # Squash to a square rather than centre-crop: a centre crop would throw
    # away the very borders a cropped copy is missing.
    im = img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return a.transpose(2, 0, 1)


def embed(images: Sequence[Image.Image], batch: int = 16) -> np.ndarray:
    """(N, 384) float32, L2-normalised."""
    st = _load()
    torch, model, dev = st["torch"], st["model"], st["device"]
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.stack([_prep(im) for im in images[i:i + batch]])).to(dev)
        h = model(pixel_values=x).last_hidden_state
        v = h[:, 0]
        out.append(torch.nn.functional.normalize(v, dim=1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)


def query_variants(img: Image.Image) -> np.ndarray:
    """Embeddings of the 8 flips/rotations (the encoder is not flip-invariant)."""
    ims = []
    for k in range(4):
        r = img.rotate(90 * k, expand=True)
        ims += [r, r.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    return embed(ims)


def similarity(query_variants_: np.ndarray, cand: np.ndarray) -> float:
    """Best cosine over the query's 8 orientations, as a percentage."""
    return float(100.0 * (query_variants_ @ cand).max())
