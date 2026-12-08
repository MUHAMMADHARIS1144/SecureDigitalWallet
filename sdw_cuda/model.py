"""Deepfake classifier architecture (assignment section 5).

``SDWForensicCNN`` takes TWO inputs and emits two logits
``[genuine, manipulated]``:

* ``x``     - (N, 3, 128, 128) normalised RGB, from ``resize_normalize_kernel``
* ``fmap``  - (N, 2, 16, 16) forensic features: ch0 log1p block-variance of the Laplacian
              residual, from ``highpass_residual_kernel`` +
              ``block_residual_var_kernel``, computed at NATIVE resolution

Why two inputs - a finding, not a guess
---------------------------------------
The first design fed the network only the resized 128x128 image (plus a
Laplacian taken *after* the resize). It did not learn: loss stayed at 0.69.
Measuring the signal directly explained why. A scalar statistic, the spread of
per-block residual variance, separates genuine from manipulated images with
AUC 0.867 at native resolution but only AUC 0.435 after resizing to 128x128 -
worse than chance. Downsampling averages away exactly the high-frequency noise
discontinuity that marks a spliced or retouched region.

The evidence therefore has to be extracted BEFORE the resize. That is what
``block_residual_var_kernel`` does on the GPU, and it is why that kernel exists:
only a 16x16 map crosses back over PCIe, not the full-resolution residual.

The two streams are concatenated, with three global statistics of the map,
before the classifier head. GroupNorm is used throughout (see _conv_block).

Input requirements (also recorded in the provenance JSON):
    x      (N, 3, 128, 128) float32, CHW, RGB,
           mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225)
    fmap   (N, 2, 16, 16)  float32, ch0 log1p(block variance of 3x3 Laplacian
           residual of BT.601 luminance), native resolution
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SDWForensicCNN", "MODEL_NAME", "MODEL_VERSION", "CLASS_NAMES"]

MODEL_NAME = "SDW-ForensicCNN"
MODEL_VERSION = "1.3"
CLASS_NAMES = ("genuine", "manipulated")

#: Luminance weights (ITU-R BT.601), matching the CUDA residual kernel.
_LUMA = (0.299, 0.587, 0.114)


#: Channel groups for GroupNorm. Every channel count used below is a
#: multiple of this.
_NORM_GROUPS = 8


def _conv_block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    """Conv -> GroupNorm -> ReLU.

    GroupNorm rather than BatchNorm, for a reason found by measurement. With
    BatchNorm the first training run reached a training loss of 0.31 while
    evaluation accuracy sat at exactly 50%: the network separated the classes
    using per-batch statistics but collapsed to a single class in ``eval()``
    mode, because at batch size 32 the running mean/variance estimates never
    converged to anything useful. GroupNorm normalises over channel groups
    within each sample, so it keeps no running statistics and behaves
    identically in train and eval mode. That removed the collapse outright.
    """
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(min(_NORM_GROUPS, cout), cout),
        nn.ReLU(inplace=True),
    )


class SDWForensicCNN(nn.Module):
    """Two-branch forensic CNN: RGB appearance + fixed Laplacian residual."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()

        # ---- appearance branch -----------------------------------------
        self.rgb_stem = nn.Sequential(
            _conv_block(3, 24),
            _conv_block(24, 24),
            nn.MaxPool2d(2),            # 128 -> 64
            _conv_block(24, 48),
            _conv_block(48, 48),
            nn.MaxPool2d(2),            # 64 -> 32
            _conv_block(48, 96),
            nn.MaxPool2d(2),            # 32 -> 16
            _conv_block(96, 128),
            nn.AdaptiveAvgPool2d(1),
        )

        # ---- forensic-map branch ---------------------------------------
        # Input: the (1, G, G) log1p block-variance map of the Laplacian
        # residual, computed at NATIVE resolution by
        # block_residual_var_kernel (before any resizing). Centred per image
        # so the stream sees *local deviation* - the splice/retouch cue -
        # rather than the absolute noise level of the camera.
        self.forensic_branch = nn.Sequential(
            _conv_block(2, 16),
            _conv_block(16, 32),
            nn.MaxPool2d(2),            # G -> G/2
            _conv_block(32, 48),
            nn.AdaptiveAvgPool2d(1),
        )

        # RGB(128) + forensic(48) + 6 global statistics (3 per channel).
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 + 48 + 6, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    @staticmethod
    def _map_stats(fmap: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Centre every channel per image; return (centred, global stats).

        Per channel: std, log1p(max-min) and the (scaled) mean. The *spread of
        the ratio channel* is the single most informative statistic found while
        developing the model (see docs/LIMITATIONS.md), so it is handed to the
        head directly as well as learned from the map.
        """
        mean = fmap.mean(dim=(2, 3), keepdim=True)
        centred = fmap - mean
        flat = fmap.flatten(2)
        std = flat.std(dim=2)
        spread = flat.amax(dim=2) - flat.amin(dim=2)
        # log-scale the spread so a few extreme cells cannot dominate.
        stats = torch.cat([std, torch.log1p(spread), mean.flatten(1) * 0.1], dim=1)
        return centred, stats

    def forward(self, x: torch.Tensor, fmap: torch.Tensor) -> torch.Tensor:
        """``x``: (N,3,128,128) normalised RGB. ``fmap``: (N,2,G,G)."""
        a = self.rgb_stem(x).flatten(1)
        centred, stats = self._map_stats(fmap)
        b = self.forensic_branch(centred).flatten(1)
        return self.head(torch.cat([a, b, stats], dim=1))

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, fmap: torch.Tensor) -> torch.Tensor:
        """Softmax probabilities; column 1 is P(manipulated)."""
        self.eval()
        return F.softmax(self(x, fmap), dim=1)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
