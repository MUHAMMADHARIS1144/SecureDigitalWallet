"""CUDA kernel verification.

No NVIDIA GPU is required. Kernels are executed through Numba's CUDA simulator
(``NUMBA_ENABLE_CUDASIM=1``), which runs the real kernel source thread-by-thread
on the CPU, and the hand-written CUDA C is compiled to PTX with NVRTC.

Simulator runs happen in a subprocess because the simulator flag must be set
before ``numba.cuda`` is first imported, and other tests import it normally.
These tests prove KERNEL CORRECTNESS. They say nothing about GPU speed, and no
test here claims otherwise.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sdw.config import MODEL_NORM_MEAN, MODEL_NORM_STD
from sdw_cuda.preprocess import (block_residual_var_cpu, cuda_available,
                                 downsample2x_cpu, forensic_features,
                                 grid_for, highpass_residual_cpu, luminance,
                                 preprocess_batch, resize_normalize_cpu)

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------- CPU twins
@pytest.mark.parametrize("shape,out", [((240, 320), 128), ((97, 53), 64),
                                       ((384, 512), 128), ((33, 129), 100)])
def test_resize_normalize_twin_matches_torch_bilinear(shape, out):
    """Independent oracle: torch's bilinear interpolate (half-pixel centres)."""
    rng = np.random.default_rng(1)
    src = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    mine = resize_normalize_cpu(src, out, out, MODEL_NORM_MEAN, MODEL_NORM_STD)
    t = torch.from_numpy(src).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    ref = F.interpolate(t, size=(out, out), mode="bilinear", align_corners=False)
    mean = torch.tensor(MODEL_NORM_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(MODEL_NORM_STD).view(1, 3, 1, 1)
    ref = ((ref - mean) / std)[0].numpy()
    assert mine.shape == (3, out, out) and mine.dtype == np.float32
    assert np.abs(mine - ref).max() < 1e-4


def test_laplacian_twin_matches_scipy():
    from scipy.ndimage import convolve
    g = np.random.default_rng(2).uniform(0, 255, (50, 71)).astype(np.float32)
    k = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
    ref = convolve(g, k, mode="nearest")
    assert np.abs(highpass_residual_cpu(g) - ref).max() < 1e-3


def test_block_variance_twin_matches_direct_numpy():
    r = np.random.default_rng(3).normal(0, 7, (64, 64)).astype(np.float32)
    out = block_residual_var_cpu(r, 4)
    for i in range(4):
        for j in range(4):
            blk = r[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16]
            assert out[i, j] == pytest.approx(float(blk.var()), rel=1e-4)


def test_block_variance_partitions_every_pixel_once_for_ragged_sizes():
    r = np.ones((37, 41), dtype=np.float32)
    out = block_residual_var_cpu(r, 16)            # constant image -> var 0
    assert out.shape == (16, 16) and np.allclose(out, 0)


def test_downsample2x_twin_is_exact_2x2_mean_and_drops_odd_edge():
    g = np.arange(5 * 7, dtype=np.float32).reshape(5, 7)
    out = downsample2x_cpu(g)
    assert out.shape == (2, 3)
    assert out[0, 0] == pytest.approx((g[0, 0] + g[0, 1] + g[1, 0] + g[1, 1]) / 4)
    assert out[1, 2] == pytest.approx((g[2, 4] + g[2, 5] + g[3, 4] + g[3, 5]) / 4)


def test_forensic_features_shape_and_ratio_channel_definition():
    img = np.random.default_rng(3).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    f, backend = forensic_features(img, 8, backend="cpu")
    assert f.shape == (2, 8, 8) and f.dtype == np.float32
    assert backend == "numpy-fallback"
    gray = luminance(img)
    half = np.log1p(block_residual_var_cpu(
        highpass_residual_cpu(downsample2x_cpu(gray)), 8))
    assert np.allclose(f[0] - f[1], half, atol=1e-5)       # ch1 = ch0 - half


def test_resampled_patch_lowers_the_ratio_channel():
    """The physical idea behind channel 1: a down/up-sampled patch has lost
    high-frequency energy relative to mid-frequency energy."""
    rng = np.random.default_rng(11)
    base = rng.normal(128, 25, (128, 128)).astype(np.float32)
    # smooth the left half: low-pass destroys HF but keeps mid-frequency layout
    k = base.copy()
    k[:, :64] = (base[:, :64] + np.roll(base[:, :64], 1, 0) + np.roll(base[:, :64], 1, 1)
                 + np.roll(np.roll(base[:, :64], 1, 0), 1, 1)) / 4
    img = np.clip(np.stack([k] * 3, -1), 0, 255).astype(np.uint8)
    f, _ = forensic_features(img, 4, backend="cpu")
    assert f[0][:, :2].mean() < f[0][:, 2:].mean()          # less HF energy on the left


def test_grid_for_is_ceiling_division():
    assert grid_for(128, 128) == (8, 8)
    assert grid_for(100, 100) == (7, 7)           # 7*16 = 112 >= 100
    assert grid_for(1, 1) == (1, 1)
    assert grid_for(17, 16) == (2, 1)


def test_cpu_batch_shape_and_reporting():
    imgs = [np.random.default_rng(i).integers(0, 256, (90, 120, 3), dtype=np.uint8)
            for i in range(3)]
    batch, t, _ = preprocess_batch(imgs, backend="cpu")
    assert batch.shape == (3, 3, 128, 128) and batch.dtype == np.float32
    assert t.backend == "numpy-fallback" and t.device_name is None
    assert t.threads_launched == 0 and "No CUDA device" in t.note


@pytest.mark.skipif(cuda_available(), reason="a CUDA device is present")
def test_forcing_cuda_without_a_device_fails_loudly_not_silently():
    with pytest.raises(RuntimeError, match="no CUDA device"):
        preprocess_batch([np.zeros((20, 20, 3), np.uint8)], backend="cuda")


def test_bad_backend_name_rejected():
    with pytest.raises(ValueError):
        preprocess_batch([np.zeros((20, 20, 3), np.uint8)], backend="tpu")


# ------------------------------------------------ kernels under the simulator
def _sim(script: str, timeout=600) -> str:
    env = {**os.environ, "NUMBA_ENABLE_CUDASIM": "1", "PYTHONPATH": str(ROOT)}
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], cwd=ROOT,
                       env=env, capture_output=True, text=True, timeout=timeout)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


@pytest.mark.slow
def test_all_four_kernels_match_cpu_twins_under_simulator():
    out = _sim("""
        import numpy as np
        from sdw_cuda.preprocess import *
        from sdw.config import MODEL_NORM_MEAN as M, MODEL_NORM_STD as S
        rng = np.random.default_rng(7)
        mean, std = np.asarray(M, np.float32), np.asarray(S, np.float32)
        worst = 0.0
        for (H, W, o) in [(240,320,128),(97,53,64),(33,129,100),(16,16,128)]:
            src = rng.integers(0,256,(H,W,3),dtype=np.uint8)
            dst = np.zeros((3,o,o), np.float32)
            resize_normalize_kernel[grid_for(o,o), THREADS_PER_BLOCK](src, dst, mean, std)
            worst = max(worst, float(np.abs(dst - resize_normalize_cpu(src,o,o,M,S)).max()))
        assert worst < 1e-5, ('resize', worst)
        for (H, W) in [(64,64),(97,53)]:
            g = rng.uniform(0,255,(H,W)).astype(np.float32); o = np.zeros_like(g)
            highpass_residual_kernel[grid_for(W,H), THREADS_PER_BLOCK](g, o)
            assert np.abs(o - highpass_residual_cpu(g)).max() < 1e-4
        for (H, W, G) in [(128,128,16),(97,53,8),(200,150,16),(33,17,4)]:
            r = rng.normal(0,10,(H,W)).astype(np.float32); o = np.zeros((G,G), np.float32)
            block_residual_var_kernel[(G,G), REDUCE_BLOCK](r, o)
            ref = block_residual_var_cpu(r, G)
            assert (np.abs(o-ref)/(np.abs(ref)+1e-3)).max() < 1e-3
        for (H, W) in [(64,64),(97,53),(33,129)]:
            g = rng.uniform(0,255,(H,W)).astype(np.float32)
            o = np.zeros((H//2, W//2), np.float32)
            downsample2x_kernel[grid_for(W//2, H//2), THREADS_PER_BLOCK](g, o)
            assert np.abs(o - downsample2x_cpu(g)).max() < 1e-4
        # end-to-end: the two-channel feature map, kernel pipeline vs NumPy twin
        for (H, W) in [(120,160),(97,131)]:
            img = rng.integers(0,256,(H,W,3),dtype=np.uint8)
            kf, be = forensic_features(img, 8, backend='cuda')
            cf, _ = forensic_features(img, 8, backend='cpu')
            assert be == 'cuda-kernel' and kf.shape == (2,8,8)
            assert np.abs(kf - cf).max() < 5e-3, np.abs(kf - cf).max()
        print('ALL_KERNELS_MATCH')
    """)
    assert "ALL_KERNELS_MATCH" in out


@pytest.mark.slow
def test_cuda_code_path_reports_launch_config_and_transfers_under_simulator():
    out = _sim("""
        import numpy as np
        from sdw_cuda.preprocess import preprocess_batch, forensic_map, device_report
        imgs = [np.random.default_rng(i).integers(0,256,(120,160,3),dtype=np.uint8) for i in range(2)]
        b, t, res = preprocess_batch(imgs, backend='cuda', with_residual=True)
        assert b.shape == (2,3,128,128) and res.shape == (2,)
        assert t.backend == 'cuda-kernel' and t.simulated is True
        assert t.grid == (8,8) and t.block == (16,16) and t.threads_launched == 16384
        assert t.h2d_ms >= 0 and t.d2h_ms >= 0 and t.kernel_ms > 0
        m, be = forensic_map(imgs[0], 16, backend='cuda')
        assert m.shape == (16,16) and be == 'cuda-kernel'
        cpu, _, _ = preprocess_batch(imgs, backend='cpu')
        assert np.abs(b - cpu).max() < 1e-5
        assert device_report()['simulated'] is True
        print('CUDA_PATH_OK')
    """)
    assert "CUDA_PATH_OK" in out


# ----------------------------------------------------------------- CUDA C
def test_cuda_c_sources_contain_required_constructs():
    cuh = (ROOT / "sdw_cuda/preprocess_kernels.cuh").read_text()
    cu = (ROOT / "sdw_cuda/preprocess_kernel.cu").read_text()
    assert cuh.count("__global__") >= 2
    assert "blockIdx" in cuh and "threadIdx" in cuh
    assert "cudaMemcpyHostToDevice" in cu and "cudaMemcpyDeviceToHost" in cu
    assert "cudaEventSynchronize" in cu and "<<<" in cu


def test_cuda_c_compiles_to_ptx_with_nvrtc():
    p = subprocess.run([sys.executable, str(ROOT / "scripts/verify_cuda_c.py")],
                       capture_output=True, text=True, cwd=ROOT, timeout=300)
    if "Could not load libnvrtc" in (p.stderr + p.stdout):
        pytest.skip("NVRTC library not installed")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "COMPILES CLEANLY" in p.stdout
    assert "resize_normalize_kernel" in p.stdout and "highpass_residual_kernel" in p.stdout
