"""Train the SecureDigitalWallet deepfake classifier locally.

Why the model is trained here rather than downloaded
----------------------------------------------------
The assignment asks for "a pretrained image deepfake classifier with
documented provenance and input requirements". Provenance is the operative
word: rather than pulling an opaque checkpoint, this script *is* the
provenance. It generates a labelled dataset from a recorded seed, trains the
network in ``sdw_cuda/model.py``, evaluates it on a held-out split and on an
independent test set, and writes every one of those facts into
``models/sdw_deepfake_cnn_v1.provenance.json`` next to the weights.

Anyone can therefore reproduce the exact weights with::

    python manage.py train-detector

An externally supplied checkpoint can be used instead - set
``SDW_DEEPFAKE_MODEL``; see ``sdw_cuda/MODEL_PROVENANCE.md``.

Honest statement of scope
-------------------------
This is a *baseline forensic splice/retouch detector trained on synthetic
data*. It detects the manipulation families present in its training set
(region splicing with resampling and a second JPEG history, and local
smoothing/sharpening). It is NOT a general-purpose deepfake detector, it has
never seen a GAN or diffusion-generated face, and it must not be presented as
evidence of authenticity. Its score is a model output, not a measurement of
the fraction of manipulated pixels. See docs/LIMITATIONS.md.

Data separation
---------------
Training scenes use seed range ``seed + 2_000_000 ...``; the candidate corpus
uses ``seed + 100_000`` (protected images) and ``seed + 500_000`` (unrelated
candidates). The ranges do not overlap, so the corpus used for evaluation in
docs/BENCHMARKS.md is genuinely unseen data.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corpus.synth import (                                        # noqa: E402
    BENIGN_TRANSFORMS, SceneParams, manipulate_smooth_region,
    manipulate_splice, render_scene,
)
from sdw.config import (                                          # noqa: E402
    FORENSIC_GRID, MODEL_INPUT_SIZE, MODEL_NORM_MEAN, MODEL_NORM_STD,
    MODEL_PROVENANCE_PATH, MODEL_WEIGHTS_PATH,
)
from sdw_cuda.preprocess import forensic_features                      # noqa: E402
from sdw_cuda.model import (                                      # noqa: E402
    CLASS_NAMES, MODEL_NAME, MODEL_VERSION, SDWForensicCNN,
)

TRAIN_SEED_BASE = 2_000_000


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
def _to_input_array(img: Image.Image) -> np.ndarray:
    """Resize to the model input size and return HWC uint8."""
    return np.asarray(
        img.convert("RGB").resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
                                  Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _featurise(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(resized_rgb_u8, forensic_map)`` for one image.

    The forensic map is computed from the FULL-RESOLUTION pixels, before the
    resize that produces the RGB input, because resizing destroys the signal
    (see sdw_cuda/model.py). Training uses the NumPy twin of the CUDA kernels,
    which tests/test_cuda_kernel.py proves numerically equal.
    """
    native = np.asarray(img.convert("RGB"), dtype=np.uint8)
    fmap, _ = forensic_features(native, FORENSIC_GRID, backend="cpu")
    return _to_input_array(img), fmap


def _store_like_deployment(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply the encode every image receives before the detector sees it.

    Uploaded photos and corpus candidates are stored as JPEG (quality ~72-93,
    4:2:0 chroma) or PNG. Training on un-encoded in-memory pixels while
    deploying on real JPEG files is a train/deploy skew: the first version of
    this model scored AUC 0.68 on corpus files because "no JPEG history" had
    become a cue for the manipulated class. Applying the SAME final encode to
    BOTH classes, at the same rate, removes that shortcut. ~10% of examples
    skip it (PNG path), again equally for both classes.
    """
    import io
    if rng.random() < 0.10:
        return img.convert("RGB")
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=int(rng.integers(72, 94)),
                            subsampling=2)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out


def generate_dataset(n_pairs: int, seed: int, quiet: bool = False
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ``n_pairs`` genuine + ``n_pairs`` manipulated examples.

    Each pair starts from the same scene, so the two classes are matched on
    content and the network cannot win by memorising scene statistics. The
    genuine member also passes through a benign transform (rescale, re-encode,
    crop, ...) so that "has been re-encoded" is not a shortcut for
    "manipulated" - a mistake that would make the detector useless on
    re-posted images.

    Returns ``(rgb_u8 [N,128,128,3], fmaps [N,2,G,G], labels [N])``.
    """
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    fs: list[np.ndarray] = []
    ys: list[int] = []
    t0 = time.perf_counter()

    for i in range(n_pairs):
        base = render_scene(SceneParams(seed=TRAIN_SEED_BASE + seed + i))

        # ---- class 0: genuine (content untouched, but re-encoded) ------
        name, tfn = BENIGN_TRANSFORMS[int(rng.integers(0, len(BENIGN_TRANSFORMS)))]
        x, f = _featurise(_store_like_deployment(tfn(base, rng), rng))
        xs.append(x); fs.append(f); ys.append(0)

        # ---- class 1: manipulated --------------------------------------
        if rng.random() < 0.6:
            donor = render_scene(
                SceneParams(seed=TRAIN_SEED_BASE + seed + 900_000 + i))
            edited = manipulate_splice(base, donor, rng)
        else:
            edited = manipulate_smooth_region(base, rng)
        x, f = _featurise(_store_like_deployment(edited, rng))
        xs.append(x); fs.append(f); ys.append(1)

        if not quiet and (i + 1) % 200 == 0:
            print(f"    generated {(i + 1) * 2}/{n_pairs * 2} images "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)

    return np.stack(xs), np.stack(fs), np.asarray(ys, dtype=np.int64)


def normalise(batch_u8: np.ndarray) -> torch.Tensor:
    """HWC uint8 batch -> normalised NCHW float32 tensor.

    Matches ``resize_normalize_kernel`` exactly for already-sized input: the
    kernel's bilinear stage is the identity when input and output sizes agree,
    leaving only the /255 and (x-mean)/std steps performed here.
    """
    x = torch.from_numpy(batch_u8).float().div_(255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(MODEL_NORM_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(MODEL_NORM_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def fmap_tensor(fmaps: np.ndarray) -> torch.Tensor:
    """(N,2,G,G) float32 -> tensor."""
    return torch.from_numpy(np.ascontiguousarray(fmaps)).float()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def evaluate(model: nn.Module, x_u8: np.ndarray, f: np.ndarray, y: np.ndarray,
             device: torch.device, batch_size: int = 64) -> dict:
    model.eval()
    probs = np.zeros(len(y), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            xb = normalise(x_u8[i:i + batch_size]).to(device)
            fb = fmap_tensor(f[i:i + batch_size]).to(device)
            p = torch.softmax(model(xb, fb), dim=1)[:, 1]
            probs[i:i + batch_size] = p.cpu().numpy()
    pred = (probs >= 0.5).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    return {
        "n": n,
        "accuracy": round(100.0 * (tp + tn) / n, 2) if n else 0.0,
        "precision": round(100.0 * tp / (tp + fp), 2) if (tp + fp) else 0.0,
        "recall": round(100.0 * tp / (tp + fn), 2) if (tp + fn) else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "mean_score_genuine": round(float(probs[y == 0].mean() * 100), 2) if (y == 0).any() else None,
        "mean_score_manipulated": round(float(probs[y == 1].mean() * 100), 2) if (y == 1).any() else None,
    }


def train(n_pairs: int = 1100, epochs: int = 12, batch_size: int = 32,
          lr: float = 6e-4, seed: int = 20260426, threads: int | None = None,
          quiet: bool = False) -> dict:
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = (torch.cuda.get_device_name(0) if device.type == "cuda"
                else f"CPU ({torch.get_num_threads()} threads)")
    if not quiet:
        print(f"  device: {dev_name}")
        print(f"  generating {n_pairs * 2} training images "
              f"({n_pairs} matched genuine/manipulated pairs) ...")

    x_all, f_all, y_all = generate_dataset(n_pairs, seed, quiet=quiet)

    # Stratified 80/10/10 split, shuffled by pair so a scene never appears in
    # two splits (each pair occupies consecutive indices 2i, 2i+1).
    rng = np.random.default_rng(seed + 1)
    pair_order = rng.permutation(n_pairs)
    n_train = int(n_pairs * 0.8)
    n_val = int(n_pairs * 0.1)

    def pair_idx(pairs):
        return np.concatenate([[2 * p, 2 * p + 1] for p in pairs]).astype(int)

    tr = pair_idx(pair_order[:n_train])
    va = pair_idx(pair_order[n_train:n_train + n_val])
    te = pair_idx(pair_order[n_train + n_val:])

    x_tr, f_tr, y_tr = x_all[tr], f_all[tr], y_all[tr]
    x_va, f_va, y_va = x_all[va], f_all[va], y_all[va]
    x_te, f_te, y_te = x_all[te], f_all[te], y_all[te]

    model = SDWForensicCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * max(1, len(y_tr) // batch_size + 1))
    lossf = nn.CrossEntropyLoss()

    if not quiet:
        print(f"  parameters: {model.num_parameters():,}")
        print(f"  split: train={len(y_tr)} val={len(y_va)} test={len(y_te)}")
        print(f"  {'epoch':>6} {'loss':>8} {'train%':>8} {'val%':>8} {'secs':>7}")

    history = []
    best_val = -1.0
    best_state = None
    t_train0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(y_tr))
        running = 0.0
        nb = 0
        t_ep = time.perf_counter()
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = normalise(x_tr[idx]).to(device)
            fb = fmap_tensor(f_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb, fb), yb)
            loss.backward()
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            running += float(loss.item())
            nb += 1
        tr_m = evaluate(model, x_tr, f_tr, y_tr, device)
        va_m = evaluate(model, x_va, f_va, y_va, device)
        history.append({"epoch": ep, "loss": round(running / max(1, nb), 4),
                        "train_accuracy": tr_m["accuracy"],
                        "val_accuracy": va_m["accuracy"]})
        if not quiet:
            print(f"  {ep:>6} {running / max(1, nb):>8.4f} "
                  f"{tr_m['accuracy']:>8.2f} {va_m['accuracy']:>8.2f} "
                  f"{time.perf_counter() - t_ep:>7.1f}")
        if va_m["accuracy"] > best_val:
            best_val = va_m["accuracy"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t_train0
    if best_state is not None:
        model.load_state_dict(best_state)

    final = {
        "train": evaluate(model, x_tr, f_tr, y_tr, device),
        "validation": evaluate(model, x_va, f_va, y_va, device),
        "test": evaluate(model, x_te, f_te, y_te, device),
    }

    # ----------------------------------------------------------- save
    MODEL_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "class_names": list(CLASS_NAMES),
        "state_dict": model.state_dict(),
        "input_size": MODEL_INPUT_SIZE,
        "forensic_grid": FORENSIC_GRID,
        "norm_mean": list(MODEL_NORM_MEAN),
        "norm_std": list(MODEL_NORM_STD),
    }, MODEL_WEIGHTS_PATH)

    provenance = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "architecture": "SDWForensicCNN (two-input: resized RGB + native-resolution forensic feature map: residual log-variance + high/mid-frequency ratio)",
        "parameters": model.num_parameters(),
        "class_names": list(CLASS_NAMES),
        "weights_file": MODEL_WEIGHTS_PATH.name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "trained_on_device": dev_name,
        "train_seconds": round(train_seconds, 1),
        "framework": f"PyTorch {torch.__version__}",
        "provenance": (
            "Trained locally and from scratch by sdw_cuda/train_detector.py. "
            "No external checkpoint, no pretrained weights, no downloaded "
            "data. Fully reproducible from the recorded seed."
        ),
        "training_data": {
            "source": "corpus/synth.py procedural scene generator",
            "images": int(len(y_all)),
            "matched_pairs": n_pairs,
            "classes": {"genuine": int((y_all == 0).sum()),
                        "manipulated": int((y_all == 1).sum())},
            "manipulations": [
                "manipulate_splice: donor region downscaled then upscaled, "
                "re-encoded as JPEG, feathered elliptical mask, brightness "
                "mismatch, whole-image re-encode",
                "manipulate_smooth_region: local Gaussian blur plus "
                "sharpening under a feathered rounded mask, whole-image "
                "re-encode",
            ],
            "genuine_class_note": (
                "Genuine examples also pass through a benign transform "
                "(rescale / re-encode / crop / watermark / brightness) so "
                "re-encoding alone is not a cue for the manipulated class. "
                "Every example (both classes) then receives the deployment "
                "storage encode (JPEG q72-93, 4:2:0, or PNG for ~10%). "
                "History: v1.1 trained without this step and reached AUC 0.68 "
                "on JPEG corpus files despite 88% held-out accuracy "
                "(train/deploy skew). v1.2 fixed the skew but the single "
                "variance channel then reached only ~61% held-out; v1.3 adds "
                "the high/mid-frequency ratio channel (downsample2x_kernel)."
            ),
            "seed": seed,
            "scene_seed_range": f"{TRAIN_SEED_BASE + seed} ...",
            "disjoint_from_corpus": (
                "Training scenes use seeds from 2,000,000+; the evaluation "
                "corpus uses 100,000+ and 500,000+. No overlap."
            ),
            "split": {"train": len(y_tr), "validation": len(y_va),
                      "test": len(y_te),
                      "note": "split by scene pair, so no scene spans splits"},
        },
        "input_requirements": {
            "inputs": {
                "x": {"shape": [3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
                      "description": "resized, normalised RGB"},
                "fmap": {"shape": [2, FORENSIC_GRID, FORENSIC_GRID],
                         "description": "channel 0: log1p block variance of the "
                         "3x3 Laplacian residual of BT.601 luminance; channel "
                         "1: channel 0 minus the same statistic of the 2x "
                         "box-downsampled plane. Both computed at NATIVE "
                         "resolution before resizing"},
            },
            "dtype": "float32",
            "layout": "CHW, RGB channel order",
            "normalisation_mean": list(MODEL_NORM_MEAN),
            "normalisation_std": list(MODEL_NORM_STD),
            "preprocessing": (
                "Bilinear resize to 128x128 then per-channel standardisation, "
                "performed by sdw_cuda/preprocess.py "
                "resize_normalize_kernel on GPU, or its verified NumPy twin "
                "on CPU."
            ),
        },
        "hyperparameters": {
            "epochs": epochs, "batch_size": batch_size, "max_lr": lr,
            "optimiser": "AdamW(weight_decay=1e-4)",
            "schedule": "OneCycleLR",
            "loss": "CrossEntropyLoss",
            "model_selection": "best validation accuracy across epochs",
        },
        "metrics": final,
        "history": history,
        "output_semantics": (
            "Score = 100 * P(manipulated). It is a model output, NOT a "
            "measurement of the percentage of manipulated pixels and NOT "
            "proof of authenticity."
        ),
        "limitations": [
            "Trained exclusively on synthetic procedural scenes; real "
            "photographs differ in noise and compression statistics.",
            "Covers splice and local-retouch manipulation families only.",
            "Has never seen GAN or diffusion-generated faces, so it should "
            "not be relied on for modern generative deepfakes.",
            "Not calibrated: the score is not a probability of guilt and the "
            "default 50% threshold is a configurable project default.",
            "A low score is not evidence that an image is authentic.",
        ],
    }
    MODEL_PROVENANCE_PATH.write_text(json.dumps(provenance, indent=1),
                                     encoding="utf-8")

    if not quiet:
        print(f"\n  held-out test: {final['test']}")
        print(f"  weights    -> {MODEL_WEIGHTS_PATH}")
        print(f"  provenance -> {MODEL_PROVENANCE_PATH}")
    return provenance


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the deepfake classifier.")
    ap.add_argument("--pairs", type=int, default=1100,
                    help="matched genuine/manipulated scene pairs (default 1100)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=20260426)
    ap.add_argument("--threads", type=int, default=None,
                    help="torch CPU thread count")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    train(n_pairs=args.pairs, epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, seed=args.seed, threads=args.threads, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
