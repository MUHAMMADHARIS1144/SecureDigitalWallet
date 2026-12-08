"""Custom CUDA preprocessing kernels (assignment section 5).

Four kernels are implemented with ``numba.cuda``, which compiles Python to PTX
through NVVM and launches it on the device - the same kernel source also
exists as hand-written CUDA C in ``preprocess_kernel.cu`` for reference and
for ``nvcc`` builds.

Kernel 1 - ``resize_normalize_kernel``
    Bilinear resize of an arbitrary HxW RGB image to the classifier's fixed
    input resolution, followed by per-channel mean/std normalisation, writing
    directly into the CHW layout PyTorch expects. One thread computes one
    output pixel and all three of its channels.

Kernel 2 - ``highpass_residual_kernel``
    A 3x3 Laplacian high-pass residual over the luminance plane. The local
    energy of this residual is a classic image-forensics cue: a spliced or
    retouched region has a visibly different noise floor from its host frame.
    One thread computes one output pixel from a 3x3 neighbourhood.

Kernel 3 - ``block_residual_var_kernel``
    Variance of the residual inside each cell of a GxG grid, one CUDA block
    per cell, using a shared-memory tree reduction.

Kernel 4 - ``downsample2x_kernel``
    2x2 box mean of the luminance plane. Running kernels 2 and 3 on the
    half-size plane gives the same statistic one octave lower; the difference
    is the content-adaptive high/mid-frequency ratio channel.

Launch configuration
--------------------
The per-pixel kernels use a 2-D block of ``16 x 16 = 256`` threads, which is a multiple
of the 32-thread warp and leaves room for several resident blocks per SM. The
grid is sized to cover the output with a ceiling division, and every kernel
starts with an explicit bounds guard because the last row/column of blocks is
usually partially out of range::

    threads_per_block = (16, 16)
    blocks_per_grid   = (ceil(out_w / 16), ceil(out_h / 16))

For the 128x128 classifier input that is an 8x8 grid = 64 blocks = 16,384
threads, one per output pixel.

Memory movement is explicit: ``cuda.to_device`` performs the host-to-device
copy, ``copy_to_host`` the device-to-host copy, and ``cuda.synchronize()``
fences the stream before any timing is read, because kernel launches are
asynchronous and an unsynchronised timer measures only the launch overhead.

CPU fallback
------------
When no CUDA device is present, :func:`preprocess_batch` transparently runs
:func:`resize_normalize_cpu`, a NumPy implementation of the *same* arithmetic.
The two paths are verified to agree to within 1e-5 by
``tests/test_cuda_kernel.py`` (under ``NUMBA_ENABLE_CUDASIM=1`` on
GPU-less machines), so results do not change with the backend - only speed.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, asdict
from typing import Any, Sequence

import numpy as np
from numba import cuda
from numba import float32 as numba_f4

from sdw.config import (
    FORENSIC_GRID, MODEL_INPUT_SIZE, MODEL_NORM_MEAN, MODEL_NORM_STD,
)

__all__ = [
    "THREADS_PER_BLOCK",
    "REDUCE_BLOCK",
    "block_residual_var_kernel",
    "block_residual_var_cpu",
    "forensic_map",
    "forensic_features",
    "downsample2x_kernel",
    "downsample2x_cpu",
    "luminance",
    "resize_normalize_kernel",
    "highpass_residual_kernel",
    "resize_normalize_cpu",
    "highpass_residual_cpu",
    "preprocess_batch",
    "PreprocessTiming",
    "cuda_available",
    "device_report",
    "grid_for",
]

#: 16x16 = 256 threads per block (8 warps).
THREADS_PER_BLOCK = (16, 16)

#: Luminance weights (ITU-R BT.601), shared by the residual kernels.
_LUMA = (0.299, 0.587, 0.114)

_SIM = os.environ.get("NUMBA_ENABLE_CUDASIM", "") == "1"


def grid_for(out_w: int, out_h: int,
             block: tuple[int, int] = THREADS_PER_BLOCK) -> tuple[int, int]:
    """Ceiling-division grid that covers an ``out_h x out_w`` output."""
    return (math.ceil(out_w / block[0]), math.ceil(out_h / block[1]))


def cuda_available() -> bool:
    """True when a real CUDA device (or the simulator) can run a kernel."""
    try:
        return bool(cuda.is_available())
    except Exception:                                  # pragma: no cover
        return False


def device_report() -> dict[str, Any]:
    """Describe the GPU, for the 'GPU device evidence' the assignment wants."""
    if _SIM:
        return {
            "available": True,
            "simulated": True,
            "name": "NUMBA_ENABLE_CUDASIM (kernel simulator, CPU-executed)",
            "note": ("The kernel source really executes, but sequentially on "
                     "the CPU. No GPU timing claim can be made from this."),
        }
    if not cuda_available():
        return {
            "available": False,
            "simulated": False,
            "name": None,
            "note": "No CUDA device visible to this process.",
        }
    try:                                               # pragma: no cover - needs GPU
        dev = cuda.get_current_device()
        free_b, total_b = cuda.current_context().get_memory_info()
        return {
            "available": True,
            "simulated": False,
            "name": dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name),
            "compute_capability": "%d.%d" % dev.compute_capability,
            "multiprocessors": dev.MULTIPROCESSOR_COUNT,
            "max_threads_per_block": dev.MAX_THREADS_PER_BLOCK,
            "warp_size": dev.WARP_SIZE,
            "memory_total_mib": round(total_b / 1048576, 1),
            "memory_free_mib": round(free_b / 1048576, 1),
            "driver_version": cuda.cudadrv.driver.driver.get_version(),
        }
    except Exception as exc:                           # pragma: no cover
        return {"available": False, "simulated": False, "name": None,
                "note": f"Device query failed: {exc}"}


# ===========================================================================
# Kernel 1: bilinear resize + per-channel normalisation
# ===========================================================================
@cuda.jit(cache=False)
def resize_normalize_kernel(src, dst, mean, std):
    """One thread -> one output pixel (all 3 channels).

    ``src`` is ``(H, W, 3)`` uint8 on the device (HWC, as decoded).
    ``dst`` is ``(3, out_h, out_w)`` float32 on the device (CHW, for PyTorch).

    Uses half-pixel-centre alignment, matching
    ``align_corners=False`` in PyTorch / ``INTER_LINEAR`` in OpenCV:

        src_coord = (dst_coord + 0.5) * scale - 0.5
    """
    x, y = cuda.grid(2)

    out_h = dst.shape[1]
    out_w = dst.shape[2]
    # Bounds guard: the final block row/column usually overhangs the output.
    if x >= out_w or y >= out_h:
        return

    src_h = src.shape[0]
    src_w = src.shape[1]

    scale_y = src_h / out_h
    scale_x = src_w / out_w

    fy = (y + 0.5) * scale_y - 0.5
    fx = (x + 0.5) * scale_x - 0.5

    y0 = int(math.floor(fy))
    x0 = int(math.floor(fx))
    wy = fy - y0
    wx = fx - x0

    y1 = y0 + 1
    x1 = x0 + 1

    # Clamp to the edge (replicate border), after the weights are computed so
    # interpolation stays continuous at the boundary.
    if y0 < 0:
        y0 = 0
    if y0 > src_h - 1:
        y0 = src_h - 1
    if y1 < 0:
        y1 = 0
    if y1 > src_h - 1:
        y1 = src_h - 1
    if x0 < 0:
        x0 = 0
    if x0 > src_w - 1:
        x0 = src_w - 1
    if x1 < 0:
        x1 = 0
    if x1 > src_w - 1:
        x1 = src_w - 1

    for c in range(3):
        v00 = float(src[y0, x0, c])
        v01 = float(src[y0, x1, c])
        v10 = float(src[y1, x0, c])
        v11 = float(src[y1, x1, c])
        top = v00 + (v01 - v00) * wx
        bot = v10 + (v11 - v10) * wx
        value = top + (bot - top) * wy
        # Scale to [0,1] then standardise with the model's channel statistics.
        dst[c, y, x] = (value / 255.0 - mean[c]) / std[c]


# ===========================================================================
# Kernel 2: 3x3 Laplacian high-pass residual (forensic noise cue)
# ===========================================================================
@cuda.jit(cache=False)
def highpass_residual_kernel(gray, out):
    """One thread -> one output pixel, from a 3x3 neighbourhood.

    Applies the discrete Laplacian

        [ 0 -1  0 ]
        [-1  4 -1 ]
        [ 0 -1  0 ]

    to a float32 luminance plane with replicate borders. The result
    suppresses image content and leaves sensor noise plus edge energy, which
    is where splice boundaries and retouched regions show up.
    """
    x, y = cuda.grid(2)
    h = gray.shape[0]
    w = gray.shape[1]
    if x >= w or y >= h:
        return

    ym = y - 1 if y > 0 else 0
    yp = y + 1 if y < h - 1 else h - 1
    xm = x - 1 if x > 0 else 0
    xp = x + 1 if x < w - 1 else w - 1

    centre = gray[y, x]
    out[y, x] = (4.0 * centre
                 - gray[ym, x] - gray[yp, x]
                 - gray[y, xm] - gray[y, xp])


# ===========================================================================
# Kernel 4: 2x2 box downsample of the luminance plane
# ===========================================================================
@cuda.jit(cache=False)
def downsample2x_kernel(gray, out):
    """One thread -> one output pixel: the mean of a 2x2 input block.

    Feeds the *ratio* forensic channel. Residual (high-frequency) energy is
    dominated by scene content, so on its own it cannot separate a smoothed or
    resampled patch from a naturally smooth region. Comparing it with the
    same statistic one octave lower (this kernel, then kernel 2 and 3 again)
    cancels most of the content term: a resampled patch has *less*
    high-frequency energy relative to its mid-frequency energy than its host.
    ``out`` must be ``(h // 2, w // 2)``; an odd trailing row/column is dropped.
    """
    x, y = cuda.grid(2)
    oh = out.shape[0]
    ow = out.shape[1]
    if x >= ow or y >= oh:
        return
    out[y, x] = 0.25 * (gray[2 * y, 2 * x] + gray[2 * y + 1, 2 * x]
                        + gray[2 * y, 2 * x + 1] + gray[2 * y + 1, 2 * x + 1])


# ===========================================================================
# Kernel 3: block-wise residual variance (shared-memory parallel reduction)
# ===========================================================================
#: Threads per block for kernel 3. Must be a power of two and must match
#: _REDUCE_SHARED below, because CUDA shared-memory arrays need a
#: compile-time constant size.
REDUCE_BLOCK = (16, 16)
_REDUCE_SHARED = 256


@cuda.jit(cache=False)
def block_residual_var_kernel(res, out):
    """Variance of the residual inside each cell of a GH x GW grid.

    Launch with **one CUDA block per output grid cell**::

        grid  = (GW, GH)          # = out.shape[1], out.shape[0]
        block = REDUCE_BLOCK      # 16 x 16 = 256 threads

    Each block's 256 threads stride over all pixels of their cell,
    accumulating a private sum and sum-of-squares, then cooperate through
    shared memory in a tree reduction to produce one variance value. This is
    a genuine parallel reduction: ``log2(256) = 8`` reduction steps with a
    ``syncthreads`` barrier between each.

    Why this kernel exists
    ----------------------
    Measured early in development on this project's corpus (before the
    JPEG-consistent retraining, see docs/BENCHMARKS.md section 4), the
    splice/retouch signal was strong at native resolution (block-variance AUC
    0.86) and *destroyed* by resizing to the classifier's 128x128 input (AUC
    0.44 - worse than chance). Resizing
    averages away exactly the high-frequency noise discontinuity that marks an
    edited region. So the detector cannot work from resized pixels alone: it
    needs this statistic computed *before* any downsampling. Reducing at
    native resolution on the device also avoids shipping the full-size
    residual back over PCIe - only the tiny GH x GW map is copied to the host.
    """
    gx = cuda.blockIdx.x
    gy = cuda.blockIdx.y
    grid_w = cuda.gridDim.x
    grid_h = cuda.gridDim.y

    if gy >= out.shape[0] or gx >= out.shape[1]:
        return

    h = res.shape[0]
    w = res.shape[1]

    # Cell bounds. Integer arithmetic spreads any remainder across cells so
    # every pixel belongs to exactly one cell.
    y0 = gy * h // grid_h
    y1 = (gy + 1) * h // grid_h
    x0 = gx * w // grid_w
    x1 = (gx + 1) * w // grid_w

    cell_w = x1 - x0
    cell_h = y1 - y0
    npix = cell_w * cell_h

    tid = cuda.threadIdx.y * cuda.blockDim.x + cuda.threadIdx.x
    nthreads = cuda.blockDim.x * cuda.blockDim.y

    s_sum = cuda.shared.array(_REDUCE_SHARED, numba_f4)
    s_sqs = cuda.shared.array(_REDUCE_SHARED, numba_f4)

    local_sum = numba_f4(0.0)
    local_sqs = numba_f4(0.0)

    if npix > 0:
        i = tid
        while i < npix:
            yy = y0 + i // cell_w
            xx = x0 + i % cell_w
            v = res[yy, xx]
            local_sum += v
            local_sqs += v * v
            i += nthreads

    s_sum[tid] = local_sum
    s_sqs[tid] = local_sqs
    cuda.syncthreads()

    # Tree reduction over the 256 partial sums.
    stride = nthreads // 2
    while stride > 0:
        if tid < stride:
            s_sum[tid] += s_sum[tid + stride]
            s_sqs[tid] += s_sqs[tid + stride]
        cuda.syncthreads()
        stride //= 2

    if tid == 0:
        if npix > 0:
            n = numba_f4(npix)
            mean = s_sum[0] / n
            var = s_sqs[0] / n - mean * mean
            out[gy, gx] = var if var > 0.0 else numba_f4(0.0)
        else:
            out[gy, gx] = numba_f4(0.0)


def downsample2x_cpu(gray: np.ndarray) -> np.ndarray:
    """Vectorised NumPy twin of :func:`downsample2x_kernel`."""
    h, w = (gray.shape[0] // 2) * 2, (gray.shape[1] // 2) * 2
    g = gray[:h, :w].astype(np.float32)
    return np.ascontiguousarray(0.25 * (g[0::2, 0::2] + g[1::2, 0::2]
                                        + g[0::2, 1::2] + g[1::2, 1::2]))


def block_residual_var_cpu(res: np.ndarray, grid: int) -> np.ndarray:
    """Vectorised NumPy twin of :func:`block_residual_var_kernel`."""
    h, w = res.shape
    ys = (np.arange(grid + 1) * h) // grid
    xs = (np.arange(grid + 1) * w) // grid
    out = np.zeros((grid, grid), dtype=np.float32)
    r64 = res.astype(np.float64)
    for i in range(grid):
        for j in range(grid):
            blk = r64[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if blk.size:
                out[i, j] = max(0.0, float(blk.var()))
    return out


def luminance(src_u8: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luminance plane, matching the CUDA kernels."""
    return np.ascontiguousarray(
        src_u8.astype(np.float32) @ np.asarray(_LUMA, dtype=np.float32))


def forensic_map(src_u8: np.ndarray, grid: int = FORENSIC_GRID,
                 backend: str = "auto") -> tuple[np.ndarray, str]:
    """Native-resolution ``log1p`` block-variance map of the residual.

    Returns ``(map, backend_used)`` where ``map`` is ``(grid, grid)`` float32.
    ``log1p`` compresses the heavy-tailed variance distribution into a range a
    small network can train on.
    """
    gray = luminance(src_u8)
    use_cuda = (backend == "cuda") or (backend == "auto" and cuda_available())

    if not use_cuda:
        var = block_residual_var_cpu(highpass_residual_cpu(gray), grid)
        return np.log1p(var).astype(np.float32), "numpy-fallback"

    d_gray = cuda.to_device(gray)
    d_res = cuda.device_array(gray.shape, dtype=np.float32)
    highpass_residual_kernel[grid_for(gray.shape[1], gray.shape[0]),
                             THREADS_PER_BLOCK](d_gray, d_res)
    d_var = cuda.device_array((grid, grid), dtype=np.float32)
    # One CUDA block per output cell.
    block_residual_var_kernel[(grid, grid), REDUCE_BLOCK](d_res, d_var)
    cuda.synchronize()
    return np.log1p(d_var.copy_to_host()).astype(np.float32), "cuda-kernel"


def forensic_features(src_u8: np.ndarray, grid: int = FORENSIC_GRID,
                      backend: str = "auto") -> tuple[np.ndarray, str]:
    """Two-channel native-resolution forensic feature map, ``(2, grid, grid)``.

    channel 0  ``log1p(var(Laplacian residual))`` per cell (kernels 2 + 3)
    channel 1  channel 0 minus the same statistic of the 2x box-downsampled
               plane (kernels 4, 2, 3): a content-adaptive high/mid-frequency
               energy ratio in log space.

    Returns ``(features float32, backend_used)``.
    """
    gray = luminance(src_u8)
    use_cuda = (backend == "cuda") or (backend == "auto" and cuda_available())

    if not use_cuda:
        full = np.log1p(block_residual_var_cpu(highpass_residual_cpu(gray), grid))
        half_g = downsample2x_cpu(gray)
        half = np.log1p(block_residual_var_cpu(highpass_residual_cpu(half_g), grid))
        return np.stack([full, full - half]).astype(np.float32), "numpy-fallback"

    d_gray = cuda.to_device(gray)
    d_res = cuda.device_array(gray.shape, dtype=np.float32)
    highpass_residual_kernel[grid_for(gray.shape[1], gray.shape[0]),
                             THREADS_PER_BLOCK](d_gray, d_res)
    d_full = cuda.device_array((grid, grid), dtype=np.float32)
    block_residual_var_kernel[(grid, grid), REDUCE_BLOCK](d_res, d_full)

    hh, hw = gray.shape[0] // 2, gray.shape[1] // 2
    d_half_g = cuda.device_array((hh, hw), dtype=np.float32)
    downsample2x_kernel[grid_for(hw, hh), THREADS_PER_BLOCK](d_gray, d_half_g)
    d_half_res = cuda.device_array((hh, hw), dtype=np.float32)
    highpass_residual_kernel[grid_for(hw, hh), THREADS_PER_BLOCK](d_half_g, d_half_res)
    d_half = cuda.device_array((grid, grid), dtype=np.float32)
    block_residual_var_kernel[(grid, grid), REDUCE_BLOCK](d_half_res, d_half)
    cuda.synchronize()
    full = np.log1p(d_full.copy_to_host())
    half = np.log1p(d_half.copy_to_host())
    return np.stack([full, full - half]).astype(np.float32), "cuda-kernel"


# ===========================================================================
# NumPy CPU fallbacks - identical arithmetic
# ===========================================================================
def resize_normalize_cpu(src: np.ndarray, out_h: int, out_w: int,
                         mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Vectorised NumPy twin of :func:`resize_normalize_kernel`."""
    src_h, src_w = src.shape[0], src.shape[1]
    scale_y = src_h / out_h
    scale_x = src_w / out_w

    fy = (np.arange(out_h, dtype=np.float64) + 0.5) * scale_y - 0.5
    fx = (np.arange(out_w, dtype=np.float64) + 0.5) * scale_x - 0.5

    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    wy = (fy - y0)[:, None]
    wx = (fx - x0)[None, :]

    y1 = np.clip(y0 + 1, 0, src_h - 1)
    x1 = np.clip(x0 + 1, 0, src_w - 1)
    y0 = np.clip(y0, 0, src_h - 1)
    x0 = np.clip(x0, 0, src_w - 1)

    s = src.astype(np.float64)
    v00 = s[np.ix_(y0, x0)]
    v01 = s[np.ix_(y0, x1)]
    v10 = s[np.ix_(y1, x0)]
    v11 = s[np.ix_(y1, x1)]

    top = v00 + (v01 - v00) * wx[:, :, None]
    bot = v10 + (v11 - v10) * wx[:, :, None]
    value = top + (bot - top) * wy[:, :, None]

    mean_a = np.asarray(mean, dtype=np.float64).reshape(1, 1, 3)
    std_a = np.asarray(std, dtype=np.float64).reshape(1, 1, 3)
    norm = (value / 255.0 - mean_a) / std_a
    return np.ascontiguousarray(norm.transpose(2, 0, 1).astype(np.float32))


def highpass_residual_cpu(gray: np.ndarray) -> np.ndarray:
    """Vectorised NumPy twin of :func:`highpass_residual_kernel`."""
    g = gray.astype(np.float32)
    up = np.vstack([g[:1], g[:-1]])
    down = np.vstack([g[1:], g[-1:]])
    left = np.hstack([g[:, :1], g[:, :-1]])
    right = np.hstack([g[:, 1:], g[:, -1:]])
    return 4.0 * g - up - down - left - right


# ===========================================================================
# Batch driver with explicit transfers, synchronisation and timing
# ===========================================================================
@dataclass
class PreprocessTiming:
    """Measured cost of one preprocessing batch."""

    backend: str                 # "cuda-kernel" | "numpy-fallback"
    device_name: str | None
    images: int
    h2d_ms: float = 0.0          # host -> device copy
    kernel_ms: float = 0.0       # kernel execution (after synchronize)
    d2h_ms: float = 0.0          # device -> host copy
    total_ms: float = 0.0
    grid: tuple[int, int] | None = None
    block: tuple[int, int] | None = None
    threads_launched: int = 0
    simulated: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def preprocess_batch(images: Sequence[np.ndarray],
                     out_size: int = MODEL_INPUT_SIZE,
                     mean: Sequence[float] = MODEL_NORM_MEAN,
                     std: Sequence[float] = MODEL_NORM_STD,
                     backend: str = "auto",
                     with_residual: bool = False,
                     ) -> tuple[np.ndarray, PreprocessTiming, np.ndarray | None]:
    """Preprocess a batch of HWC uint8 RGB images to a normalised CHW tensor.

    Parameters
    ----------
    backend
        ``"auto"``   use CUDA when a device is visible, else NumPy
        ``"cuda"``   force CUDA; raises RuntimeError if unavailable
        ``"cpu"``    force the NumPy fallback (used for CPU-vs-GPU timing)

    Returns
    ``(batch, timing, residual_energy)`` where ``batch`` has shape
    ``(N, 3, out_size, out_size)`` float32, and ``residual_energy`` is a
    length-``N`` float32 array of mean |Laplacian| per image when
    ``with_residual`` is set, else ``None``.
    """
    if backend not in {"auto", "cuda", "cpu"}:
        raise ValueError("backend must be 'auto', 'cuda' or 'cpu'")

    use_cuda = (backend == "cuda") or (backend == "auto" and cuda_available())
    if backend == "cuda" and not cuda_available():
        raise RuntimeError(
            "backend='cuda' was requested but no CUDA device is visible. "
            "Install an NVIDIA driver + CUDA toolkit, or use backend='cpu'."
        )

    n = len(images)
    mean_a = np.asarray(mean, dtype=np.float32)
    std_a = np.asarray(std, dtype=np.float32)
    out = np.empty((n, 3, out_size, out_size), dtype=np.float32)
    residual = np.empty(n, dtype=np.float32) if with_residual else None
    block = THREADS_PER_BLOCK
    grid = grid_for(out_size, out_size, block)

    if not use_cuda:
        t0 = time.perf_counter()
        for i, img in enumerate(images):
            out[i] = resize_normalize_cpu(img, out_size, out_size, mean, std)
            if with_residual:
                gray = img.astype(np.float32) @ np.array(
                    [0.299, 0.587, 0.114], dtype=np.float32)
                residual[i] = float(np.abs(highpass_residual_cpu(gray)).mean())
        total = (time.perf_counter() - t0) * 1000.0
        return out, PreprocessTiming(
            backend="numpy-fallback", device_name=None, images=n,
            kernel_ms=round(total, 4), total_ms=round(total, 4),
            grid=None, block=None, threads_launched=0,
            note=("No CUDA device available; ran the NumPy twin of the "
                  "kernel. Identical numerics, no GPU parallelism."),
        ), residual

    # ---------------------------- CUDA path ----------------------------
    dev = device_report()
    h2d = kern = d2h = 0.0
    t_all0 = time.perf_counter()

    d_mean = cuda.to_device(mean_a)
    d_std = cuda.to_device(std_a)

    for i, img in enumerate(images):
        src = np.ascontiguousarray(img, dtype=np.uint8)

        # ---- host -> device ----
        t0 = time.perf_counter()
        d_src = cuda.to_device(src)
        d_dst = cuda.device_array((3, out_size, out_size), dtype=np.float32)
        cuda.synchronize()
        h2d += time.perf_counter() - t0

        # ---- kernel launch ----
        t0 = time.perf_counter()
        resize_normalize_kernel[grid, block](d_src, d_dst, d_mean, d_std)
        # Launches are asynchronous: without this fence the timer would
        # measure only the enqueue cost, not the execution.
        cuda.synchronize()
        kern += time.perf_counter() - t0

        if with_residual:
            gray = (src.astype(np.float32)
                    @ np.array([0.299, 0.587, 0.114], dtype=np.float32))
            d_gray = cuda.to_device(np.ascontiguousarray(gray))
            d_res = cuda.device_array(gray.shape, dtype=np.float32)
            g2 = grid_for(gray.shape[1], gray.shape[0], block)
            t0 = time.perf_counter()
            highpass_residual_kernel[g2, block](d_gray, d_res)
            cuda.synchronize()
            kern += time.perf_counter() - t0
            residual[i] = float(np.abs(d_res.copy_to_host()).mean())

        # ---- device -> host ----
        t0 = time.perf_counter()
        out[i] = d_dst.copy_to_host()
        cuda.synchronize()
        d2h += time.perf_counter() - t0

    total = (time.perf_counter() - t_all0) * 1000.0
    return out, PreprocessTiming(
        backend="cuda-kernel",
        device_name=dev.get("name"),
        images=n,
        h2d_ms=round(h2d * 1000.0, 4),
        kernel_ms=round(kern * 1000.0, 4),
        d2h_ms=round(d2h * 1000.0, 4),
        total_ms=round(total, 4),
        grid=grid, block=block,
        threads_launched=grid[0] * grid[1] * block[0] * block[1],
        simulated=bool(dev.get("simulated")),
        note=("Real GPU execution." if not dev.get("simulated") else
              "Executed under NUMBA_ENABLE_CUDASIM: kernel logic is real, "
              "timings are NOT GPU timings."),
    ), residual
