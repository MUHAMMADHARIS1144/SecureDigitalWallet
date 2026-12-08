"""Compile the hand-written CUDA C kernels to PTX with NVRTC.

Why this script exists
----------------------
``sdw_cuda/preprocess_kernels.cuh`` is hand-written CUDA C. Proving it is
*valid* CUDA normally means running ``nvcc``, which is not part of any pip
wheel. NVRTC - NVIDIA's runtime compiler, shipped inside the
``nvidia-cuda-nvrtc`` wheel that PyTorch already pulls in - compiles CUDA C
device code to PTX **without nvcc and without a GPU**, because compilation
targets a virtual architecture rather than a physical card.

So this gives real evidence that the CUDA C compiles and that the generated
PTX contains every kernel, on a machine with no NVIDIA hardware at all. It
does not and cannot prove the kernels *run* fast - that needs a GPU.

Usage::

    python scripts/verify_cuda_c.py [--arch compute_75] [--save-ptx]
"""
from __future__ import annotations

import argparse
import ctypes
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "sdw_cuda" / "preprocess_kernels.cuh"
EXPECTED_KERNELS = ("resize_normalize_kernel", "highpass_residual_kernel",
                    "downsample2x_kernel", "block_residual_var_kernel")


def _load_nvrtc() -> ctypes.CDLL:
    """Find libnvrtc from the installed NVIDIA wheels, or the system."""
    candidates: list[Path] = []
    for site in sys.path:
        base = Path(site)
        if not base.is_dir():
            continue
        for pattern in ("nvidia/*/lib/libnvrtc.so*",
                        "nvidia/*/*/lib/libnvrtc.so*",
                        "triton/backends/nvidia/lib/libnvrtc.so*"):
            candidates.extend(base.glob(pattern))
    for name in ("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"):
        candidates.append(Path(name))

    errors: list[str] = []
    for cand in candidates:
        if cand.name.endswith(".alt.so"):
            continue
        try:
            return ctypes.CDLL(str(cand))
        except OSError as exc:
            errors.append(f"{cand}: {exc}")
    raise SystemExit(
        "Could not load libnvrtc. Install it with:\n"
        "    pip install nvidia-cuda-nvrtc-cu12\n"
        "Tried:\n  " + "\n  ".join(errors[-6:])
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="compute_75",
                    help="virtual architecture to target (default compute_75)")
    ap.add_argument("--save-ptx", action="store_true",
                    help="write the PTX to sdw_cuda/build/")
    args = ap.parse_args(argv)

    if not HEADER.exists():
        print(f"missing {HEADER}", file=sys.stderr)
        return 1

    nvrtc = _load_nvrtc()
    nvrtc.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int)] * 2
    major, minor = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    print(f"NVRTC version       : {major.value}.{minor.value}")
    print(f"source              : {HEADER.relative_to(ROOT)}")
    print(f"target architecture : {args.arch}")

    source = HEADER.read_text(encoding="utf-8").encode("utf-8")

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source,
                                  b"preprocess_kernels.cu", 0, None, None)
    if rc != 0:
        print(f"nvrtcCreateProgram failed with code {rc}", file=sys.stderr)
        return 1

    opts = [f"--gpu-architecture={args.arch}".encode()]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)

    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    log = ""
    if log_size.value > 1:
        buf = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode("utf-8", "replace").strip()

    if rc != 0:
        print("\nCOMPILATION FAILED\n" + (log or "(no log)"), file=sys.stderr)
        return 1
    if log:
        print("\ncompiler log:\n" + log)

    ptx_size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
    ptx_buf = ctypes.create_string_buffer(ptx_size.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    ptx = ptx_buf.value.decode("utf-8", "replace")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    print(f"\nPTX generated       : {len(ptx):,} bytes")
    # Entry points carry Itanium C++ mangling, e.g.
    #   _Z23resize_normalize_kernelPKhPfiiiiPKfS3_
    # so match on the mangled-name substring rather than the bare symbol.
    entries = re.findall(r"\.entry\s+([_A-Za-z0-9]+)", ptx)
    missing = [k for k in EXPECTED_KERNELS
               if not any(k in e for e in entries)]
    for k in EXPECTED_KERNELS:
        hit = next((e for e in entries if k in e), None)
        print(f"  {k:26s} {'MISSING' if hit is None else 'present as ' + hit}")

    if args.save_ptx:
        out = ROOT / "sdw_cuda" / "build" / "preprocess_kernels.ptx"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(ptx, encoding="utf-8")
        print(f"\nPTX written to {out.relative_to(ROOT)}")

    if missing:
        print("\nFAILED: expected kernels absent from the PTX", file=sys.stderr)
        return 1
    print(f"\nCUDA C COMPILES CLEANLY - all {len(EXPECTED_KERNELS)} kernels present in the PTX.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
