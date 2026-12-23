"""Real MPI execution: these tests spawn mpirun and read back its results."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sdw.config import CORPUS_MANIFEST
from sdw.sources import resolve_scope
from sdw_mpi.protocol import (JobSpec, confidence_band, read_progress, write_job)
from sdw_mpi.search_worker import block_partition, scoped_candidates

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------- partitioning
@pytest.mark.parametrize("n", [0, 1, 3, 7, 100, 437, 600])
@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_partition_covers_everything_exactly_once(n, p):
    counts, displs = block_partition(n, p)
    assert counts.sum() == n and len(counts) == p
    assert counts.max() - counts.min() <= 1             # balanced to one item
    covered = np.concatenate([np.arange(d, d + c) for c, d in zip(counts, displs)]
                             ) if n else np.array([])
    assert sorted(covered.tolist()) == list(range(n))   # no gap, no overlap


def test_confidence_bands():
    assert confidence_band(100, True) == "EXACT"
    assert confidence_band(95, False) == "STRONG"
    assert confidence_band(80, False) == "MODERATE"
    assert confidence_band(62.5, False) == "WEAK"


def test_scope_filter_excludes_other_sources(corpus):
    only = scoped_candidates(corpus, ["dk_ti_leakfeed"])
    assert only and {c["source_id"] for c in only} == {"dk_ti_leakfeed"}


# ----------------------------------------------------------- real mpirun
def run_scan(tmp_path, ranks, mode="GENERAL", seed_index=0, threshold=60,
             categories=None, source_ids=None, tag=""):
    m = json.loads(CORPUS_MANIFEST.read_text())
    seed = m["protected_seeds"][seed_index]
    scope = resolve_scope(mode, categories, source_ids)
    job = tmp_path / f"job{tag}{ranks}.json"
    result = tmp_path / f"res{tag}{ranks}.json"
    write_job(JobSpec(scan_uid="T", query_sha256=seed["sha256"],
                      query_phash_hex=seed["phash"],
                      manifest_path=str(CORPUS_MANIFEST),
                      source_ids=scope["source_ids"],
                      similarity_threshold=threshold, result_path=str(result),
                      progress_dir=str(tmp_path / f"prog{tag}{ranks}"),
                      scan_mode=mode), job)
    proc = subprocess.run(
        ["mpirun", "--allow-run-as-root", "--oversubscribe", "-n", str(ranks),
         sys.executable, "-m", "sdw_mpi.search_worker", str(job)],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode == 0, proc.stderr
    return json.loads(result.read_text()), scope, tmp_path / f"prog{tag}{ranks}"


@pytest.mark.mpi
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_each_rank_count_runs_and_reports(tmp_path, corpus, ranks):
    res, _, prog = run_scan(tmp_path, ranks)
    assert res["mpi_ranks"] == ranks
    assert "Open MPI" in res["mpi_library"] or "MPI" in res["mpi_library"]
    assert len(res["rank_stats"]) == ranks
    assert sum(res["assigned_per_rank"]) == res["candidates_total"]
    assert res["candidates_scanned"] == res["candidates_total"]
    assert {s["rank"] for s in res["rank_stats"]} == set(range(ranks))
    # progress files: one per rank, all complete
    assert len(read_progress(prog)["ranks"]) == ranks
    assert read_progress(prog)["percent"] == 100.0


@pytest.mark.mpi
def test_results_identical_regardless_of_rank_count(tmp_path, corpus):
    """The distributed algorithm must be deterministic: same answer at 1/2/4."""
    sets = []
    for r in (1, 2, 4):
        res, _, _ = run_scan(tmp_path, r)
        sets.append({(m["candidate_id"], m["similarity"], m["exact_match"])
                     for m in res["matches"]})
    assert sets[0] == sets[1] == sets[2] and sets[0]


@pytest.mark.mpi
def test_workers_really_ran_in_separate_processes(tmp_path, corpus):
    res, _, _ = run_scan(tmp_path, 4)
    pids = {s["pid"] for s in res["rank_stats"]}
    assert len(pids) == 4                          # four distinct OS processes
    computed_by = {m["computed_by_rank"] for m in res["matches"]}
    assert len(computed_by) > 1                    # matches came from >1 rank


@pytest.mark.mpi
def test_exact_match_found_and_ranked_first(tmp_path, corpus):
    for i in range(len(corpus["protected_seeds"])):
        res, _, _ = run_scan(tmp_path, 2, seed_index=i, tag=f"s{i}")
        exact = [m for m in res["matches"] if m["exact_match"]]
        assert exact, f"seed {i}: exact copy not found"
        assert exact[0]["similarity"] == 100.0 and exact[0]["confidence_band"] == "EXACT"
        assert res["matches"][0]["exact_match"]
        assert exact[0]["candidate_sha256"] == corpus["protected_seeds"][i]["sha256"]


@pytest.mark.mpi
def test_no_false_negatives_on_true_derivatives(tmp_path, corpus):
    """Every genuine/manipulated derivative on a *searched* source is found."""
    from sdw.sources import get_source
    for i, seed in enumerate(corpus["protected_seeds"]):
        res, _, _ = run_scan(tmp_path, 4, seed_index=i, tag=f"fn{i}")
        found = {m["candidate_id"] for m in res["matches"]}
        found |= {a["candidate_id"] for m in res["matches"] for a in m["also_seen_at"]}
        want = {c["candidate_id"] for c in corpus["candidates"]
                if c["derived_from_seed_index"] == i
                and get_source(c["source_id"]).is_available}
        assert want <= found, f"seed {i} missed {sorted(want - found)}"


@pytest.mark.mpi
def test_unrelated_images_do_not_exact_match(tmp_path, corpus):
    res, _, _ = run_scan(tmp_path, 2)
    for m in res["matches"]:
        if m["ground_truth"] == "UNRELATED":
            # An unrelated image can never be a byte-identical copy, and any
            # chance perceptual collision must stay below the STRONG band.
            assert not m["exact_match"]
            assert m["similarity"] < 90


@pytest.mark.mpi
def test_unavailable_source_candidates_never_reported(tmp_path, corpus):
    res, scope, _ = run_scan(tmp_path, 4)
    offline = {u["source_id"] for u in scope["unavailable"]}
    assert offline
    seen = {m["source_id"] for m in res["matches"]}
    seen |= {a["source_id"] for m in res["matches"] for a in m["also_seen_at"]}
    assert seen.isdisjoint(offline)
    # ... even though candidates exist on those sources
    assert any(c["source_id"] in offline for c in corpus["candidates"])


@pytest.mark.mpi
def test_custom_scan_restricts_workers_to_selected_scope(tmp_path, corpus):
    res, scope, _ = run_scan(tmp_path, 4, "CUSTOM", categories=["dark_web"])
    assert set(res["source_ids"]) == set(scope["source_ids"])
    assert res["candidates_total"] < len(corpus["candidates"])
    for m in res["matches"]:
        assert m["source_category"] == "dark_web"
        for a in m["also_seen_at"]:
            assert a["source_category"] == "dark_web"
    # a General scan finds strictly more than the restricted one
    gen, _, _ = run_scan(tmp_path, 4, tag="g")
    assert gen["matches_found"] > res["matches_found"]


@pytest.mark.mpi
def test_general_scan_hits_all_four_categories(tmp_path, corpus):
    res, _, _ = run_scan(tmp_path, 4)
    cats = {m["source_category"] for m in res["matches"]}
    assert cats == {"surface_web", "social_media", "deep_web", "dark_web"}


@pytest.mark.mpi
def test_threshold_is_applied(tmp_path, corpus):
    lo, _, _ = run_scan(tmp_path, 2, threshold=60, tag="lo")
    hi, _, _ = run_scan(tmp_path, 2, threshold=90, tag="hi")
    assert hi["matches_found"] < lo["matches_found"]
    assert all(m["similarity"] >= 90 or m["exact_match"] for m in hi["matches"])
    assert all(m["similarity"] >= 60 or m["exact_match"] for m in lo["matches"])


@pytest.mark.mpi
def test_timing_and_loadbalance_fields(tmp_path, corpus):
    res, _, _ = run_scan(tmp_path, 4)
    t = res["timing"]
    assert t["total_wall_s"] > 0 and t["compute_max_s"] >= t["compute_min_s"] > 0
    assert t["load_imbalance"] >= 1.0
    for s in res["rank_stats"]:
        assert s["compute_s"] > 0 and s["bcast_s"] >= 0 and s["gather_s"] >= 0


@pytest.mark.mpi
def test_duplicate_content_is_deduplicated(tmp_path, corpus):
    res, _, _ = run_scan(tmp_path, 2)
    shas = [m["candidate_sha256"] for m in res["matches"]]
    assert len(shas) == len(set(shas))
    assert res["matches_found"] == res["matches_before_dedup"] - res["duplicates_collapsed"]


@pytest.mark.mpi
def test_bad_job_file_exits_nonzero(tmp_path):
    proc = subprocess.run(
        ["mpirun", "--allow-run-as-root", "--oversubscribe", "-n", "2", sys.executable,
         "-m", "sdw_mpi.search_worker", str(tmp_path / "missing.json")],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode != 0


# ----------------------------------------------------------- multistage matcher
def run_multistage(tmp_path, ranks, seed_index=0, tag="m"):
    """Same as run_scan but with the multistage matcher and a broadcast profile."""
    from PIL import Image
    from sdw import matching

    m = json.loads(CORPUS_MANIFEST.read_text())
    seed = m["protected_seeds"][seed_index]
    scope = resolve_scope("GENERAL", None, None)
    with Image.open(ROOT / seed["path"]) as im:
        im.load()
        prof = tmp_path / f"profile{seed_index}.npz"
        prof.write_bytes(matching.pack_query_profile(matching.QueryProfile.from_image(im)))
    job = tmp_path / f"job{tag}{ranks}.json"
    result = tmp_path / f"res{tag}{ranks}.json"
    write_job(JobSpec(scan_uid="T", query_sha256=seed["sha256"],
                      query_phash_hex=seed["phash"],
                      manifest_path=str(CORPUS_MANIFEST),
                      source_ids=scope["source_ids"], similarity_threshold=60,
                      result_path=str(result),
                      progress_dir=str(tmp_path / f"prog{tag}{ranks}"),
                      matcher="multistage", query_profile_path=str(prof)), job)
    proc = subprocess.run(
        ["mpirun", "--allow-run-as-root", "--oversubscribe", "-n", str(ranks),
         sys.executable, "-m", "sdw_mpi.search_worker", str(job)],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode == 0, proc.stderr
    return json.loads(result.read_text())


@pytest.mark.mpi
def test_multistage_identical_across_rank_counts(tmp_path, corpus):
    """Profile broadcast + SIFT/RANSAC must not make results rank-dependent."""
    sets = []
    for r in (1, 2, 4):
        res = run_multistage(tmp_path, r)
        assert res["matcher"] == "multistage"
        sets.append({(x["candidate_id"], x["similarity"], x["match_method"], x["inliers"])
                     for x in res["matches"]})
    assert sets[0] == sets[1] == sets[2] and sets[0]


@pytest.mark.mpi
def test_multistage_finds_exact_first_and_reports_evidence(tmp_path, corpus):
    res = run_multistage(tmp_path, 2, seed_index=1, tag="e")
    first = res["matches"][0]
    assert first["exact_match"] and first["match_method"] == "EXACT"
    assert first["confidence_band"] == "EXACT"
    assert all(x["match_method"] in ("EXACT", "GEOMETRIC", "HASH") for x in res["matches"])
    assert all(x["confidence_band"] in ("EXACT", "STRONG", "MODERATE", "WEAK")
               for x in res["matches"])


@pytest.mark.mpi
def test_multistage_keeps_true_derivatives_found_by_classic(tmp_path, corpus):
    """The new matcher must not lose genuine derivatives the classic rule found
    at >= 75 % (the band where the classic rule had no false positives)."""
    classic, _, _ = run_scan(tmp_path, 2, seed_index=0, tag="c")
    multi = run_multistage(tmp_path, 2, seed_index=0, tag="n")
    strong_classic = {m["candidate_id"] for m in classic["matches"]
                      if m["similarity"] >= 75.0 and m["ground_truth"] != "UNRELATED"}
    found = {m["candidate_id"] for m in multi["matches"]}
    missed = strong_classic - found
    assert len(missed) <= max(1, len(strong_classic) // 10), missed
