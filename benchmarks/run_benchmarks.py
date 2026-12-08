"""PDC performance evaluation (assignment section 8).

Everything reported is MEASURED by this script on the machine it runs on. No
figure is estimated, extrapolated or copied. Writes JSON + PNG into
``benchmarks/results/``.

Experiments
-----------
1. MPI strong scaling: same authorized candidate set and same matching
   algorithm at 1, 2, 4 (and optionally 8) ranks, >= 3 trials each, median
   wall-clock measured with MPI_Wtime INCLUDING result collection (Gatherv,
   deduplication and result write on rank 0).
2. Correctness: exact / near / manipulated / unrelated / no-match /
   missing-metadata cases scored against corpus ground truth, with the false
   positives and false negatives the assignment asks to be reported.
3. CPU vs CUDA preprocessing + inference on identical images, with transfer
   costs. A GPU path is timed ONLY if an NVIDIA GPU is present; otherwise the
   report says so and contains no GPU numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sdw.config import BENCH_RESULTS_DIR, CORPUS_MANIFEST                # noqa: E402
from sdw.sources import resolve_scope                                    # noqa: E402
from sdw_mpi.protocol import JobSpec, write_job                          # noqa: E402

OUT = BENCH_RESULTS_DIR


# ---------------------------------------------------------------------------
def _env_info() -> dict:
    try:
        from mpi4py import MPI
        lib = MPI.Get_library_version().strip().splitlines()[0].strip()
    except Exception:                                    # noqa: BLE001
        lib = "unavailable"
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu_model": cpu or platform.processor(), "cpu_count": os.cpu_count(),
            "platform": platform.platform(), "python": platform.python_version(),
            "mpi_library": lib}


def _run_mpi(ranks: int, seed_index: int, repeat: int, tmp: Path, tag: str,
             threshold: int = 60, mode="GENERAL", categories=None,
             source_ids=None, query=None) -> tuple[dict, float]:
    m = json.loads(CORPUS_MANIFEST.read_text())
    seed = query or m["protected_seeds"][seed_index]
    scope = resolve_scope(mode, categories, source_ids)
    job, res = tmp / f"{tag}.job.json", tmp / f"{tag}.res.json"
    write_job(JobSpec(scan_uid=tag, query_sha256=seed["sha256"],
                      query_phash_hex=seed["phash"],
                      manifest_path=str(CORPUS_MANIFEST),
                      source_ids=scope["source_ids"], similarity_threshold=threshold,
                      result_path=str(res), progress_dir=str(tmp / f"{tag}.prog"),
                      scan_mode=mode, work_repeat=repeat), job)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    import time
    t0 = time.perf_counter()
    p = subprocess.run(["mpirun", "--allow-run-as-root", "--oversubscribe", "-n",
                        str(ranks), sys.executable, "-m", "sdw_mpi.search_worker",
                        str(job)], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=1800)
    external = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1500:])
    return json.loads(res.read_text()), external


# ---------------------------------------------------------------------------
# 1. MPI scaling
# ---------------------------------------------------------------------------
def bench_mpi(ranks_list, trials, repeats, tmp) -> dict:
    cpu_n = os.cpu_count() or 1
    experiments = []
    for repeat in repeats:
        rows = []
        for p in ranks_list:
            walls, comp, comm, imb, ext, rank_trials = [], [], [], [], [], []
            last = None
            _run_mpi(p, 0, repeat, tmp, f"warm{p}r{repeat}")          # warm-up, discarded
            for t in range(trials):
                res, external = _run_mpi(p, 0, repeat, tmp, f"b{p}r{repeat}t{t}")
                tm = res["timing"]
                walls.append(tm["total_wall_s"])
                comp.append(tm["compute_max_s"])
                # critical-path communication: the slowest rank's collectives
                comm.append(max(s["bcast_s"] + s["scatter_s"] + s["gather_s"]
                                for s in res["rank_stats"]))
                imb.append(tm["load_imbalance"])
                ext.append(external)
                rank_trials.append([st["compute_s"] for st in res["rank_stats"]])
                last = res
            rows.append({
                "ranks": p, "trials": trials,
                "wall_s_all": [round(w, 6) for w in walls],
                "median_wall_s": statistics.median(walls),
                "median_compute_max_s": statistics.median(comp),
                "median_comm_s": statistics.median(comm),
                "median_load_imbalance": statistics.median(imb),
                "median_end_to_end_incl_launch_s": statistics.median(ext),
                "assigned_per_rank": last["assigned_per_rank"],
                "rank_compute_s": [float(np.median([t[i] for t in rank_trials]))
                                   for i in range(p)],
                "rank_compute_s_trials": rank_trials,
                "matches": last["matches_found"],
                "oversubscribed": p > cpu_n,
            })
        t1 = rows[0]["median_wall_s"]
        for r in rows:
            r["speedup"] = t1 / r["median_wall_s"]
            r["efficiency_pct"] = 100.0 * r["speedup"] / r["ranks"]
            r["comm_pct"] = 100.0 * r["median_comm_s"] / r["median_wall_s"]
            # Karp-Flatt experimentally determined serial fraction
            r["karp_flatt"] = (None if r["ranks"] == 1 else
                               (1 / r["speedup"] - 1 / r["ranks"]) / (1 - 1 / r["ranks"]))
        # all rank counts must agree on the answer
        assert len({r["matches"] for r in rows}) == 1, "rank counts disagree"
        experiments.append({"work_repeat": repeat, "candidates": last["candidates_total"],
                            "results": rows})
        print(f"  repeat x{repeat}: " + "  ".join(
            f"p={r['ranks']} T={r['median_wall_s']:.3f}s S={r['speedup']:.2f} "
            f"E={r['efficiency_pct']:.0f}%" for r in rows), flush=True)
    return {"environment": _env_info(), "trials": trials, "ranks": ranks_list,
            "experiments": experiments,
            "timing_definition": (
                "T = MPI_Wtime from job start (after MPI_Init) to the end of "
                "result assembly on rank 0: manifest load, MPI_Bcast, "
                "MPI_Scatterv, local compute, MPI_Gatherv, deduplication and "
                "the result-file write. 'end_to_end_incl_launch' additionally "
                "includes mpirun + Python interpreter start-up."),
            "dataset_note": ("Identical authorized candidate set and identical "
                             "matching algorithm for every rank count.")}


# ---------------------------------------------------------------------------
# 2. Correctness
# ---------------------------------------------------------------------------
def bench_correctness(tmp) -> dict:
    from sdw.exif_forensics import extract_exif
    from sdw.fingerprint import fingerprint_file
    from sdw.sources import get_source
    m = json.loads(CORPUS_MANIFEST.read_text())
    cands = {c["candidate_id"]: c for c in m["candidates"]}
    scope = resolve_scope("GENERAL")
    searched = set(scope["source_ids"])
    in_scope = [c for c in m["candidates"] if c["source_id"] in searched]

    tp = fn = fp = tn = 0
    per_label: dict[str, dict] = {}
    fn_list, flagged_meta = [], {"no_exif": 0, "gps": 0, "inconsistent": 0, "clean": 0}
    band_stats = {b: [0, 0] for b in ("EXACT", "STRONG", "MODERATE", "WEAK")}
    sims = {"EXACT_COPY": [], "NEAR_DUPLICATE_GENUINE": [],
            "NEAR_DUPLICATE_MANIPULATED": [], "UNRELATED": []}
    root = CORPUS_MANIFEST.parent / "data"

    for i, seed in enumerate(m["protected_seeds"]):
        res, _ = _run_mpi(4, i, 1, tmp, f"corr{i}")
        found = {}
        for mt in res["matches"]:
            found[mt["candidate_id"]] = mt
            for a in mt["also_seen_at"]:
                found[a["candidate_id"]] = dict(mt, candidate_id=a["candidate_id"])
        for c in in_scope:
            truth = c["derived_from_seed_index"] == i
            hit = c["candidate_id"] in found
            if truth and hit: tp += 1
            elif truth: fn += 1; fn_list.append(c["candidate_id"])
            elif hit: fp += 1
            else: tn += 1
            if hit:
                b = found[c["candidate_id"]]["confidence_band"]
                band_stats[b][0 if truth else 1] += 1
            lab = c["ground_truth"] if truth or c["ground_truth"] != "UNRELATED" else "UNRELATED"
            if truth or c["derived_from_seed_index"] is None:
                sims[c["ground_truth"]].append(
                    found[c["candidate_id"]]["similarity"] if hit else None)
            d = per_label.setdefault(c["ground_truth"], {"hit": 0, "total": 0})
            if truth or c["derived_from_seed_index"] is None:
                d["total"] += 1; d["hit"] += int(hit)
        if i == 0:                                  # metadata cases over matched items
            for mt in res["matches"]:
                r = extract_exif(root / mt["relpath"])
                if not r.has_exif: flagged_meta["no_exif"] += 1
                elif r.gps_present: flagged_meta["gps"] += 1
                elif any("INCONSISTENT" in f for f in r.flags): flagged_meta["inconsistent"] += 1
                else: flagged_meta["clean"] += 1

    # no-match case: a query that is in no corpus image, strict threshold
    from corpus.synth import SceneParams, render_scene
    import io
    img = render_scene(SceneParams(seed=777_000_001))
    buf = io.BytesIO(); img.save(buf, "PNG")
    qp = tmp / "nomatch.png"; qp.write_bytes(buf.getvalue())
    fpq = fingerprint_file(qp)
    nm, _ = _run_mpi(4, 0, 1, tmp, "nomatch", threshold=90,
                     query={"sha256": fpq.sha256, "phash": fpq.phash_hex})
    nm60, _ = _run_mpi(4, 0, 1, tmp, "nomatch60", threshold=60,
                       query={"sha256": fpq.sha256, "phash": fpq.phash_hex})

    n_dec = tp + fn + fp + tn
    return {
        "threshold": 60, "decisions": n_dec, "sources_searched": len(searched),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall_pct": round(100 * tp / max(1, tp + fn), 2),
        "precision_pct": round(100 * tp / max(1, tp + fp), 2),
        "fp_rate_pct": round(100 * fp / max(1, fp + tn), 2),
        "false_negative_ids": fn_list,
        "theoretical_chance_collision_pct_balanced_64bit": 3.967,
        "bands_true_false": {k: {"true": v[0], "false": v[1]} for k, v in band_stats.items()},
        "per_case_recall": {k: round(100 * v["hit"] / max(1, v["total"]), 1)
                            for k, v in per_label.items() if k != "UNRELATED"},
        "similarity_by_case": {k: ({"n": len(v), "min": min(x for x in v if x is not None),
                                    "mean": round(statistics.mean(x for x in v if x is not None), 2),
                                    "max": max(x for x in v if x is not None)}
                                   if any(x is not None for x in v) else None)
                               for k, v in sims.items() if k != "UNRELATED"},
        "no_match_case": {"query": "synthetic scene absent from the corpus",
                          "matches_at_90pct": nm["matches_found"],
                          "matches_at_60pct": nm60["matches_found"],
                          "note": ("At the 60% rule an absent image still yields "
                                   "chance-collision false positives, which is "
                                   "exactly the false-positive behaviour reported "
                                   "above; at 90% the result is a clean no-match.")},
        "metadata_cases_on_matches_seed1": flagged_meta,
        "note": ("Unavailable/offline sources are excluded from scope, so "
                 "candidates planted there are neither hits nor misses."),
    }


def bench_deepfake(corpus_limit: int = 240) -> dict:
    """Detector quality on corpus images (disjoint from training scenes)."""
    from sdw_cuda.detector import DeepfakeDetector
    m = json.loads(CORPUS_MANIFEST.read_text())
    root = CORPUS_MANIFEST.parent / "data"
    det = DeepfakeDetector()
    cs = [c for c in m["candidates"]][:corpus_limit]
    out = det.analyse_paths([root / c["relpath"] for c in cs], with_residual=False)
    man = [o.likelihood for c, o in zip(cs, out) if c["is_manipulated"] and o.likelihood is not None]
    gen = [o.likelihood for c, o in zip(cs, out) if not c["is_manipulated"] and o.likelihood is not None]
    auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in man for b in gen]))
    thr = det.threshold
    cls = {"LIKELY_MANIPULATED": 0, "LIKELY_GENUINE": 0, "UNCERTAIN": 0, "UNSUPPORTED": 0}
    tp = fp = tn = fn = 0
    for c, o in zip(cs, out):
        cls[o.classification] += 1
        if o.classification in ("LIKELY_MANIPULATED", "LIKELY_GENUINE"):
            pred = o.classification == "LIKELY_MANIPULATED"
            if pred and c["is_manipulated"]: tp += 1
            elif pred: fp += 1
            elif c["is_manipulated"]: fn += 1
            else: tn += 1
    return {"images": len(cs), "manipulated": len(man), "genuine": len(gen),
            "threshold": thr, "auc": round(auc, 4), "classification_counts": cls,
            "decided": {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                        "accuracy_pct": round(100 * (tp + tn) / max(1, tp + tn + fp + fn), 2)},
            "mean_score_manipulated": round(statistics.mean(man), 2),
            "mean_score_genuine": round(statistics.mean(gen), 2),
            "backend": det.compute_backend,
            "note": ("Genuine class includes benign re-posts (rescale, recompress, "
                     "crop, watermark, brightness) so re-encoding is not a cue. "
                     "Synthetic data only; not evidence of real-world accuracy.")}


# ---------------------------------------------------------------------------
# 3. CPU vs CUDA
# ---------------------------------------------------------------------------
def bench_cuda(n_images: int = 32, repeats: int = 5) -> dict:
    from PIL import Image
    from sdw_cuda.detector import DeepfakeDetector
    from sdw_cuda.preprocess import device_report
    m = json.loads(CORPUS_MANIFEST.read_text())
    root = CORPUS_MANIFEST.parent / "data"
    imgs = []
    for c in m["candidates"]:
        if c["format"] == "JPEG" and c["width"] == 512:
            with Image.open(root / c["relpath"]) as im:
                imgs.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
        if len(imgs) >= n_images:
            break
    det = DeepfakeDetector()
    rep = det.benchmark(imgs, repeats=repeats)
    rep["environment"] = _env_info()
    rep["image_size"] = list(imgs[0].shape)
    rep["device_report"] = device_report()
    import torch
    rep["torch"] = {"version": torch.__version__, "cuda_available": torch.cuda.is_available(),
                    "cuda_build": torch.version.cuda}
    return rep


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8.5)


def make_graphs(mpi: dict, gpu: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    exps = mpi["experiments"]

    # --- scaling: speedup + efficiency, one panel each ------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150)
    ps = [r["ranks"] for r in exps[0]["results"]]
    axes[0].plot(ps, ps, color="#9a9a9a", linestyle=(0, (4, 3)), linewidth=1.4)
    axes[0].annotate("ideal S = p", (5.4, 5.4), xytext=(-6, 8),
                     textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)
    colours = [C_BLUE, C_ORANGE]
    # Direct labels at the right-hand end. The series can end close together,
    # so the higher one is always labelled above its point and the lower one
    # below it; this keeps the labels from colliding whatever the data are.
    last_s = [e["results"][-1]["speedup"] for e in exps]
    last_e = [e["results"][-1]["efficiency_pct"] for e in exps]
    for k, (e, col) in enumerate(zip(exps, colours)):
        s = [r["speedup"] for r in e["results"]]
        eff = [r["efficiency_pct"] for r in e["results"]]
        lab = f"compute x{e['work_repeat']}" if e["work_repeat"] > 1 else "as shipped (x1)"
        axes[0].plot(ps, s, marker="o", color=col, linewidth=2, markersize=6,
                     markeredgecolor="white", markeredgewidth=1.5)
        above = last_s[k] >= max(last_s)
        axes[0].annotate(f"{lab}: {s[-1]:.2f}x", (ps[-1], s[-1]),
                         xytext=(8, 9 if above else -14), textcoords="offset points",
                         fontsize=8.5, color=INK)
        axes[1].plot(ps, eff, marker="o", color=col, linewidth=2, markersize=6,
                     markeredgecolor="white", markeredgewidth=1.5)
        above_e = last_e[k] >= max(last_e)
        axes[1].annotate(f"x{e['work_repeat']}: {eff[-1]:.0f}%",
                         (ps[-1], eff[-1]), xytext=(8, 7 if above_e else -13),
                         textcoords="offset points", fontsize=8.5, color=INK)
    _style(axes[0], "Speedup  S = T1 / Tp", "MPI ranks p", "speedup")
    _style(axes[1], "Parallel efficiency  E = S / p", "MPI ranks p", "efficiency (%)")
    axes[1].axhline(100, color="#9a9a9a", linestyle=(0, (4, 3)), linewidth=1.2)
    axes[1].set_ylim(0, 110)
    for ax in axes:
        ax.set_xticks(ps); ax.set_xlim(0.7, ps[-1] * 1.9)
    cpu_n = mpi["environment"]["cpu_count"]
    fig.text(0.01, 0.005, f"Median of {mpi['trials']} trials, {cpu_n} CPU cores. "
             f"Ranks above {cpu_n} are oversubscribed.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "mpi_scaling.png", facecolor="white"); plt.close(fig)

    # --- communication overhead ----------------------------------------
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    e0 = exps[0]["results"]
    w = [r["median_wall_s"] * 1000 for r in e0]
    c = [r["median_comm_s"] * 1000 for r in e0]
    xs = np.arange(len(ps))
    ax.bar(xs - 0.2, w, 0.38, color=C_BLUE)
    ax.bar(xs + 0.2, c, 0.38, color=C_ORANGE)
    for x, a, b in zip(xs, w, c):
        ax.annotate(f"{a:.0f}", (x - 0.2, a), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
        ax.annotate(f"{b:.1f}", (x + 0.2, b), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([f"p = {r['ranks']}" + ("\n(oversubscribed)" if r["oversubscribed"] else "")
                           for r in e0])
    _style(ax, "Wall time vs communication (critical path)", "", "milliseconds")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_BLUE),
                       plt.Rectangle((0, 0), 1, 1, color=C_ORANGE)],
              labels=["total wall T (MPI_Wtime)", "Bcast + Scatterv + Gatherv"],
              frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "communication.png", facecolor="white"); plt.close(fig)

    # --- load balance ---------------------------------------------------
    sel = [r for r in e0 if r["ranks"] in (4, 8)] or [e0[-1]]
    fig, axes = plt.subplots(1, len(sel), figsize=(4.8 * len(sel), 3.6), dpi=150, squeeze=False)
    for ax, r in zip(axes[0], sel):
        t = [x * 1000 for x in r["rank_compute_s"]]
        ax.bar(range(len(t)), t, color=C_BLUE, width=0.62)
        for i, (v, n) in enumerate(zip(t, r["assigned_per_rank"])):
            ax.annotate(f"{v:.0f}", (i, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK)
        ax.axhline(np.mean(t), color="#9a9a9a", linestyle=(0, (4, 3)), linewidth=1.2)
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels([f"rank {i}\nn={n}" for i, n in enumerate(r["assigned_per_rank"])],
                           fontsize=7.5)
        over = " - oversubscribed" if r["oversubscribed"] else ""
        _style(ax, f"Median per-rank compute, p = {r['ranks']}{over}\n"
                   f"(max/mean imbalance {r['median_load_imbalance']:.2f})", "", "milliseconds")
    fig.tight_layout(); fig.savefig(OUT / "load_balance.png", facecolor="white"); plt.close(fig)

    # --- CPU vs CUDA ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    cpu = gpu["cpu"]
    parts = [("preprocess", cpu["preprocess_ms"]), ("inference", cpu["inference_ms"])]
    bottom = 0
    cols = [C_BLUE, C_ORANGE]
    for (name, v), col in zip(parts, cols):
        ax.bar([0], [v], 0.5, bottom=bottom, color=col, edgecolor="white", linewidth=2)
        ax.annotate(f"{name} {v:.0f} ms", (0, bottom + v / 2), ha="center", va="center",
                    fontsize=8.5, color="white" if col == C_BLUE else INK)
        bottom += v
    ax.annotate(f"{bottom:.0f} ms", (0, bottom), xytext=(0, 3), textcoords="offset points",
                ha="center", fontsize=8.5, color=INK)
    if gpu.get("cuda"):
        g = gpu["cuda"]
        b2 = 0
        for (name, v), col in zip([("H2D", g["h2d_ms"]), ("preprocess", g["preprocess_ms"]),
                                   ("inference", g["inference_ms"]), ("D2H", g["d2h_ms"])],
                                  [C_AQUA, C_BLUE, C_ORANGE, "#9a9a9a"]):
            ax.bar([1], [v], 0.5, bottom=b2, color=col, edgecolor="white", linewidth=2)
            b2 += v
        ax.set_xticks([0, 1]); ax.set_xticklabels(["CPU (NumPy twin)", "CUDA"])
    else:
        ax.bar([1], [0], 0.5)
        ax.annotate("not measured:\nno NVIDIA GPU\nvisible to this host", (1, bottom * 0.5),
                    ha="center", va="center", fontsize=9, color=MUTED)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["CPU (NumPy twin)", "CUDA"])
    _style(ax, f"Batch of {gpu['images']} images: CPU vs CUDA", "", "milliseconds (median)")
    fig.tight_layout(); fig.savefig(OUT / "cuda_vs_cpu.png", facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=0,
                    help="single work-repeat factor instead of the default [1, 4]")
    ap.add_argument("--ranks", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--parts", nargs="*", default=["mpi", "cuda", "correctness"],
                    choices=["mpi", "cuda", "correctness"],
                    help="run a subset (each part writes its own JSON); graphs are "
                         "rebuilt whenever the MPI and CUDA JSON files both exist")
    a = ap.parse_args(argv)
    if a.trials < 3:
        print("the assignment requires at least 3 trials per configuration")
        return 2
    if not CORPUS_MANIFEST.exists():
        print("build the corpus first: python manage.py build-corpus")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    repeats = [a.repeat] if a.repeat else [1, 4]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if "mpi" in a.parts:
            print("== MPI strong scaling ==", flush=True)
            mpi = bench_mpi(a.ranks, a.trials, repeats, tmp)
            cpu_n = mpi["environment"]["cpu_count"]
            mpi["caveat"] = (
                f"Measured on {cpu_n} CPU core(s). Rank counts above {cpu_n} are "
                "oversubscribed and cannot speed up compute. 'compute x4' repeats "
                "the per-candidate fingerprint 4 times to lengthen the compute "
                "phase relative to fixed costs; it changes the workload size, not "
                "the algorithm, and is reported alongside the as-shipped x1 run.")
            (OUT / "mpi_benchmark_all.json").write_text(json.dumps(mpi, indent=1))
            # flat view of the as-shipped experiment for the web page
            flat = dict(mpi); flat["results"] = mpi["experiments"][0]["results"]
            flat["workload"] = {"candidates": mpi["experiments"][0]["candidates"],
                                "work_repeat": repeats[0]}
            (OUT / "mpi_benchmark.json").write_text(json.dumps(flat, indent=1))
        if "correctness" in a.parts:
            print("== correctness ==", flush=True)
            corr = bench_correctness(tmp)
            corr["deepfake_detector"] = bench_deepfake()
            (OUT / "correctness.json").write_text(json.dumps(corr, indent=1))
            print(f"  recall {corr['recall_pct']}%  precision {corr['precision_pct']}%  "
                  f"FP {corr['fp']}  FN {corr['fn']}  AUC {corr['deepfake_detector']['auc']}")

    if "cuda" in a.parts:
        print("== CPU vs CUDA ==", flush=True)
        gpu = bench_cuda()
        (OUT / "cuda_benchmark.json").write_text(json.dumps(gpu, indent=1))
        print("  cpu:", gpu["cpu"], "| cuda:", gpu["cuda"] or "NOT MEASURED (no GPU)")

    if (OUT / "mpi_benchmark_all.json").exists() and (OUT / "cuda_benchmark.json").exists():
        make_graphs(json.loads((OUT / "mpi_benchmark_all.json").read_text()),
                    json.loads((OUT / "cuda_benchmark.json").read_text()))
    print("results ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
