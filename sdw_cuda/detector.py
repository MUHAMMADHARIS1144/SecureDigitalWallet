"""Deepfake detection pipeline: CUDA preprocessing + classifier inference.

Assignment section 5 requires, for every qualifying candidate:

* a deepfake likelihood score from 0-100%,
* the model name,
* a configurable classification threshold,
* explicit handling of unsupported images and uncertain results.

It also requires that preprocessing run in a custom CUDA kernel and that
inference run on an NVIDIA GPU through a CUDA-enabled framework.

GPU vs CPU
----------
``DeepfakeDetector`` selects its backend at construction:

* a visible CUDA device -> ``resize_normalize_kernel`` on the GPU and
  ``model.to('cuda')`` for inference; ``compute_backend == "cuda"``.
* no CUDA device -> the verified NumPy twin of the kernel and CPU inference;
  ``compute_backend == "cpu-fallback"``.

The backend is recorded on every detection row and surfaced in the UI and in
the evidence PDF, so a reader can always tell which path produced a number.
The assignment states CPU-only inference does not satisfy the GPU
requirement; this project therefore implements the GPU path in full and
reports honestly when no GPU was present at run time instead of claiming GPU
results it did not produce.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from sdw.config import (
    DEEPFAKE_THRESHOLD, FORENSIC_GRID, MODEL_INPUT_SIZE, MODEL_NORM_MEAN, MODEL_NORM_STD,
    MODEL_PROVENANCE_PATH, MODEL_WEIGHTS_PATH,
)
from sdw_cuda.preprocess import (
    PreprocessTiming, cuda_available, device_report, forensic_features,
    preprocess_batch,
)

__all__ = [
    "DeepfakeDetector", "Detection", "CLASS_LIKELY_MANIPULATED",
    "CLASS_LIKELY_GENUINE", "CLASS_UNCERTAIN", "CLASS_UNSUPPORTED",
    "DetectorUnavailable",
]

CLASS_LIKELY_MANIPULATED = "LIKELY_MANIPULATED"
CLASS_LIKELY_GENUINE = "LIKELY_GENUINE"
CLASS_UNCERTAIN = "UNCERTAIN"
CLASS_UNSUPPORTED = "UNSUPPORTED"

#: Half-width of the band around the threshold inside which a result is
#: reported as UNCERTAIN rather than as a decision (section 5: "Handle
#: unsupported images and uncertain results explicitly").
UNCERTAIN_MARGIN = 7.5


class DetectorUnavailable(RuntimeError):
    """Raised when no classifier weights can be loaded."""


@dataclass
class Detection:
    """One candidate's deepfake analysis result."""

    model_name: str
    model_version: str
    likelihood: float | None            # 0-100, None when UNSUPPORTED
    classification: str
    threshold_used: int
    compute_backend: str                # cuda | cpu-fallback
    preprocess_backend: str             # cuda-kernel | numpy-fallback
    device_name: str | None = None
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    h2d_ms: float = 0.0
    d2h_ms: float = 0.0
    residual_energy: float | None = None
    notes: str = ""
    grid: tuple[int, int] | None = None
    block: tuple[int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DeepfakeDetector:
    """Loads the classifier once and scores batches of images."""

    def __init__(self, weights_path: str | Path | None = None,
                 threshold: int = DEEPFAKE_THRESHOLD,
                 force_backend: str | None = None) -> None:
        import torch

        from sdw_cuda.model import MODEL_NAME, MODEL_VERSION, SDWForensicCNN

        self._torch = torch
        self.threshold = int(threshold)

        env_path = os.environ.get("SDW_DEEPFAKE_MODEL", "").strip()
        path = Path(weights_path or env_path or MODEL_WEIGHTS_PATH)
        if not path.exists():
            raise DetectorUnavailable(
                f"Classifier weights not found at {path}. Train them with:\n"
                "    python manage.py train-detector"
            )

        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.model_name = blob.get("model_name", MODEL_NAME)
        self.model_version = blob.get("model_version", MODEL_VERSION)
        self.input_size = int(blob.get("input_size", MODEL_INPUT_SIZE))
        self.forensic_grid = int(blob.get("forensic_grid", FORENSIC_GRID))
        self.norm_mean = tuple(blob.get("norm_mean", MODEL_NORM_MEAN))
        self.norm_std = tuple(blob.get("norm_std", MODEL_NORM_STD))

        self.model = SDWForensicCNN()
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()

        # ---- backend selection ----------------------------------------
        if force_backend == "cpu":
            self.use_cuda = False
        elif force_backend == "cuda":
            if not torch.cuda.is_available():
                raise DetectorUnavailable(
                    "force_backend='cuda' but torch.cuda.is_available() is "
                    "False. No NVIDIA GPU is visible to this process."
                )
            self.use_cuda = True
        else:
            self.use_cuda = bool(torch.cuda.is_available())

        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        self.model.to(self.device)

        if self.use_cuda:
            self.device_name = torch.cuda.get_device_name(0)
            self.compute_backend = "cuda"
        else:
            self.device_name = None
            self.compute_backend = "cpu-fallback"

        # Preprocessing backend is decided independently: numba.cuda may be
        # present without torch CUDA, and vice versa.
        self.preprocess_backend = (
            "cuda-kernel" if (self.use_cuda and cuda_available())
            else "numpy-fallback"
        )
        self._preprocess_arg = "cuda" if self.preprocess_backend == "cuda-kernel" else "cpu"

        self.provenance: dict[str, Any] = {}
        if MODEL_PROVENANCE_PATH.exists():
            import json

            try:
                self.provenance = json.loads(
                    MODEL_PROVENANCE_PATH.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                self.provenance = {}

    # ------------------------------------------------------------------
    @property
    def backend_summary(self) -> dict[str, Any]:
        """Describe the active execution path, for the UI and the report."""
        rep = device_report()
        return {
            "compute_backend": self.compute_backend,
            "preprocess_backend": self.preprocess_backend,
            "device_name": self.device_name,
            "torch_cuda_available": bool(self._torch.cuda.is_available()),
            "torch_version": self._torch.__version__,
            "torch_cuda_build": self._torch.version.cuda,
            "numba_cuda_available": rep.get("available", False),
            "gpu_details": rep,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "threshold": self.threshold,
            "limitation_note": (
                None if self.use_cuda else
                "No NVIDIA GPU was visible at run time. Preprocessing used "
                "the verified NumPy twin of the CUDA kernel and inference "
                "ran on the CPU. Scores are identical; timings are CPU "
                "timings and must not be read as GPU performance."
            ),
        }

    # ------------------------------------------------------------------
    def _classify(self, score: float) -> str:
        """Map a 0-100 score to a label, with an explicit uncertain band."""
        if abs(score - self.threshold) <= UNCERTAIN_MARGIN:
            return CLASS_UNCERTAIN
        return (CLASS_LIKELY_MANIPULATED if score >= self.threshold
                else CLASS_LIKELY_GENUINE)

    @staticmethod
    def _load_image(path: str | Path) -> np.ndarray:
        with Image.open(path) as img:
            img.load()
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    # ------------------------------------------------------------------
    def analyse_paths(self, paths: Sequence[str | Path],
                      with_residual: bool = True) -> list[Detection]:
        """Score a batch of image files.

        Unreadable or undecodable files yield an ``UNSUPPORTED`` detection
        with ``likelihood=None`` rather than raising, so one bad candidate
        never aborts a scan.
        """
        loaded: list[np.ndarray] = []
        keep: list[int] = []
        results: list[Detection | None] = [None] * len(paths)

        for i, p in enumerate(paths):
            try:
                arr = self._load_image(p)
                if arr.ndim != 3 or arr.shape[2] != 3 or min(arr.shape[:2]) < 8:
                    raise ValueError(
                        f"unexpected array shape {arr.shape}; need HxWx3 with "
                        "both sides >= 8 px")
                loaded.append(arr)
                keep.append(i)
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                results[i] = Detection(
                    model_name=self.model_name,
                    model_version=self.model_version,
                    likelihood=None,
                    classification=CLASS_UNSUPPORTED,
                    threshold_used=self.threshold,
                    compute_backend=self.compute_backend,
                    preprocess_backend=self.preprocess_backend,
                    device_name=self.device_name,
                    notes=f"Image could not be decoded for analysis: {exc}",
                )

        if loaded:
            dets = self._analyse_arrays(loaded, with_residual=with_residual)
            for slot, det in zip(keep, dets):
                results[slot] = det

        return [r for r in results if r is not None]

    # ------------------------------------------------------------------
    def _analyse_arrays(self, images: list[np.ndarray],
                        with_residual: bool = True) -> list[Detection]:
        torch = self._torch

        # ---- stage 1: CUDA preprocessing kernels (or their NumPy twins) --
        # (a) resize + normalise  -> (N,3,128,128) classifier RGB input
        batch, timing, _ = preprocess_batch(
            images, out_size=self.input_size,
            mean=self.norm_mean, std=self.norm_std,
            backend=self._preprocess_arg, with_residual=False,
        )
        # (b) native-resolution forensic map, BEFORE any downsampling. This
        #     is the high-pass + shared-memory-reduction kernel pair.
        t_map0 = time.perf_counter()
        maps = np.empty((len(images), 2, self.forensic_grid, self.forensic_grid),
                        dtype=np.float32)
        map_backend = timing.backend
        for i, img in enumerate(images):
            maps[i], map_backend = forensic_features(
                img, self.forensic_grid, backend=self._preprocess_arg)
        map_ms = (time.perf_counter() - t_map0) * 1000.0
        timing.kernel_ms = round(timing.kernel_ms + map_ms, 4)
        timing.total_ms = round(timing.total_ms + map_ms, 4)
        residual = maps[:, 0].reshape(len(images), -1).mean(axis=1)

        # ---- stage 2: classifier inference ---------------------------
        t0 = time.perf_counter()
        with torch.no_grad():
            x = torch.from_numpy(batch).to(self.device)
            f = torch.from_numpy(maps).to(self.device)
            logits = self.model(x, f)
            probs = torch.softmax(logits, dim=1)[:, 1]
            if self.use_cuda:
                # Kernel launches are asynchronous; fence before timing.
                torch.cuda.synchronize()
            scores = (probs.detach().cpu().numpy() * 100.0)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        n = len(images)
        per_img = (lambda v: round(v / n, 4)) if n else (lambda v: 0.0)

        out: list[Detection] = []
        for i in range(n):
            score = float(round(float(scores[i]), 2))
            out.append(Detection(
                model_name=self.model_name,
                model_version=self.model_version,
                likelihood=score,
                classification=self._classify(score),
                threshold_used=self.threshold,
                compute_backend=self.compute_backend,
                preprocess_backend=timing.backend,
                device_name=self.device_name or timing.device_name,
                preprocess_ms=per_img(timing.kernel_ms),
                inference_ms=per_img(infer_ms),
                h2d_ms=per_img(timing.h2d_ms),
                d2h_ms=per_img(timing.d2h_ms),
                residual_energy=(round(float(residual[i]), 4)
                                 if residual is not None else None),
                grid=timing.grid,
                block=timing.block,
                notes=timing.note,
                extra={
                    "batch_size": n,
                    "threads_launched": timing.threads_launched,
                    "preprocess_total_ms": timing.total_ms,
                    "inference_total_ms": round(infer_ms, 4),
                    "uncertain_margin": UNCERTAIN_MARGIN,
                },
            ))
        return out

    # ------------------------------------------------------------------
    def benchmark(self, images: list[np.ndarray], repeats: int = 3
                  ) -> dict[str, Any]:
        """Time the CPU and (when present) GPU paths on identical images.

        Section 8 asks for a CPU-vs-CUDA comparison on the same images
        including transfer costs. Only backends that actually exist on this
        machine are measured; a missing GPU is reported as missing.
        """
        torch = self._torch
        report: dict[str, Any] = {
            "images": len(images),
            "repeats": repeats,
            "input_size": self.input_size,
            "cpu": None,
            "cuda": None,
            "gpu_available": bool(torch.cuda.is_available()),
            "device_report": device_report(),
        }

        def _time(backend: str, torch_device: str) -> dict[str, Any]:
            model = self.model.to(torch.device(torch_device))
            pre_ms, inf_ms, h2d, d2h, tot = [], [], [], [], []
            for _ in range(repeats):
                t_all = time.perf_counter()
                batch, timing, _ = preprocess_batch(
                    images, out_size=self.input_size, mean=self.norm_mean,
                    std=self.norm_std, backend=backend, with_residual=False)
                t_m = time.perf_counter()
                maps = np.stack([forensic_features(im, self.forensic_grid,
                                              backend=backend)[0]
                                 for im in images])
                timing.kernel_ms += (time.perf_counter() - t_m) * 1000.0
                t0 = time.perf_counter()
                with torch.no_grad():
                    x = torch.from_numpy(batch).to(torch.device(torch_device))
                    f = torch.from_numpy(maps).to(
                        torch.device(torch_device))
                    model(x, f)
                    if torch_device == "cuda":
                        torch.cuda.synchronize()
                inf_ms.append((time.perf_counter() - t0) * 1000.0)
                pre_ms.append(timing.kernel_ms)
                h2d.append(timing.h2d_ms)
                d2h.append(timing.d2h_ms)
                tot.append((time.perf_counter() - t_all) * 1000.0)
            med = lambda xs: round(float(np.median(xs)), 4)      # noqa: E731
            return {
                "preprocess_ms": med(pre_ms),
                "inference_ms": med(inf_ms),
                "h2d_ms": med(h2d),
                "d2h_ms": med(d2h),
                "total_ms": med(tot),
                "per_image_ms": round(float(np.median(tot)) / max(1, len(images)), 4),
                "grid": timing.grid,
                "block": timing.block,
            }

        report["cpu"] = _time("cpu", "cpu")
        if torch.cuda.is_available():                 # pragma: no cover - GPU
            report["cuda"] = _time("cuda", "cuda")
            c, g = report["cpu"]["total_ms"], report["cuda"]["total_ms"]
            report["speedup_total"] = round(c / g, 3) if g else None
            report["speedup_preprocess"] = (
                round(report["cpu"]["preprocess_ms"]
                      / report["cuda"]["preprocess_ms"], 3)
                if report["cuda"]["preprocess_ms"] else None)
        else:
            report["note"] = (
                "No NVIDIA GPU is visible, so no GPU timing was taken. The "
                "CUDA code path is implemented and its kernels are verified "
                "against the CPU twin, but this machine cannot produce GPU "
                "performance numbers and none are reported."
            )
        # restore
        self.model.to(self.device)
        return report
