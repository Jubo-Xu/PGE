"""Tests for experiments/analyze/acceptance_sweep.py on small temporary runs
of the real data/ instances.

Run from the repo root:
    python -m pytest -q experiments/tests/test_acceptance_sweep.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "analyze"))
from lib.instance import Instance                                     # noqa: E402
from lib.samples import Samples                                       # noqa: E402
from lib.pge_runner import PGEConfig, PGERun                          # noqa: E402
from lib.decoders import DecodeConfig, DecodeRun                      # noqa: E402
import acceptance_sweep as sw                                         # noqa: E402

SEED = 3
INF = float("inf")


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(scope="module")
def result_root(tmp_path_factory):
    return tmp_path_factory.mktemp("result")


def _runs(name, runs_root, shots, decoders, pge=True):
    """Small runs in the shared temporary root, created once and reused."""
    inst = Instance.load(name)
    samples = Samples.get(inst, SEED, shots, runs_root)
    pge_run = None
    if pge:
        cfg = PGEConfig("python_sync_hardware", "prior_weight", "min", False)
        pge_run = PGERun.ensure(inst, samples, cfg, runs_root, workers=2)   # stored chunks reused
    dec = {}
    for d in decoders:
        cfg = d if isinstance(d, DecodeConfig) else DecodeConfig(d)
        dec[cfg.decoder + (f"_{cfg.mask}" if cfg.mask else "")] = \
            DecodeRun.ensure(inst, samples, cfg, runs_root, workers=2)
    return inst, samples, pge_run, dec


# ---------------------------------------------------------------- arithmetic
def test_sweep_matches_brute_force():
    rng = np.random.default_rng(0)
    score = rng.normal(size=500)
    score[rng.random(500) < 0.1] = INF
    score[rng.random(500) < 0.1] = -INF
    error = rng.random(500) < 0.3
    thr = sw.thresholds_for(score, 1000)
    assert thr[0] == -INF and thr[-1] == INF and len(thr) == len(np.unique(score[np.isfinite(score)])) + 2
    rows = sw.sweep(score, error, thr, 500, 1000)
    for t, r in zip(thr, rows):
        acc = score >= t
        assert r["accepted"] == acc.sum() and r["errors"] == (error & acc).sum()
        assert r["accepted_of_candidates"] == acc.sum() / 500
        assert r["accepted_of_all"] == acc.sum() / 1000
        assert r["ler"] == ((error & acc).sum() / acc.sum() if acc.sum() else None)
    assert sw.thresholds_for(score, 10).size <= 12
    # Orientation: lower-is-better values are negated internally and reported as given.
    low = -score
    rows_low = sw.sweep(-low, error, thr, 500, 1000, sign=-1.0)
    for r, rl in zip(rows, rows_low):
        assert rl["accepted"] == r["accepted"] and rl["threshold"] == -r["threshold"]


def test_termination_rounds_brute_force():
    rng = np.random.default_rng(1)
    traj = rng.integers(0, 5, size=(300, 6)).astype(float)
    traj[rng.random((300, 6)) < 0.3] = INF
    for t in (-INF, 1.0, 2.5, INF):
        first = sw.first_crossing(traj, t)
        for s in range(300):
            below = np.where(traj[s] < t)[0]
            assert first[s] == (below[0] if len(below) else 5)
    rows = [{"threshold": 2.5}]
    sw.add_termination(rows, traj)
    assert sum(rows[0]["term_round_counts"]) == 300 and len(rows[0]["term_round_counts"]) == 6
    # Per-observable rule: the shot stops when every observable has crossed.
    traj3 = np.stack([traj, np.roll(traj, 1, axis=1)], axis=2)
    rows3 = [{"threshold": 2.5}]
    sw.add_termination(rows3, traj3)
    expect = np.maximum(sw.first_crossing(traj3[:, :, 0], 2.5), sw.first_crossing(traj3[:, :, 1], 2.5))
    assert rows3[0]["term_round_counts"] == np.bincount(expect, minlength=6).tolist()


# ---------------------------------------------------------------- end to end
def test_surface_one_observable(runs_root):
    inst, samples, pge, dec = _runs("surface_d3r3p0.001", runs_root, 400,
                                    ["pymatching", "pymatching_gap", "tesseract"])
    out = sw.run_sweep(inst, samples, dec["pymatching"], pge, None, "none")
    assert out["accept_rule"] == ">=" and out["n_candidates"] == 400 and out["n_rounds"] == 4
    assert out["block_shots"][0]["threshold"] == -INF
    # One observable: the three row sets agree on every count.
    for b, c, p in zip(out["block_shots"], out["block_cells"], out["per_obs_cells"]):
        assert (b["accepted"], b["errors"]) == (c["accepted"], c["errors"]) == (p["accepted"], p["errors"])
    first, last = out["block_shots"][0], out["block_shots"][-1]
    assert first["accepted"] == 400 and first["ler"] == dec["pymatching"].error.mean()
    assert last["accepted"] == int(np.isinf(pge.final_gap).sum())
    assert last["threshold"] == INF
    assert sum(first["term_round_counts"]) == 400 and first["term_round_counts"][-1] == 400
    assert out["references"] == {"none": sw.point(np.ones(400, bool), dec["pymatching"].error)}
    # Reading before the last round is the running minimum (== final gap here).
    assert np.array_equal(pge.gap_trajectory.min(axis=1), pge.final_gap)
    # A by-product soft value is refused as tier 2; the complementary gap is accepted.
    with pytest.raises(ValueError, match="not a gap"):
        sw.run_sweep(inst, samples, dec["pymatching"], pge, dec["tesseract"], "none")
    with pytest.raises(ValueError, match="--pge, --tier2"):
        sw.run_sweep(inst, samples, dec["pymatching"], None, None, "none")


def test_tier2_grid_and_gap_alone(runs_root):
    inst, samples, pge, dec = _runs("surface_d3r3p0.001", runs_root, 400, ["pymatching_gap"])
    gap = dec["pymatching_gap"]
    alone = sw.run_sweep(inst, samples, gap, None, gap, "none")
    assert alone["score_run"].startswith("gap_pymatching_gap") and alone["tier2"] is None
    assert alone["n_rounds"] is None and "term_round_counts" not in alone["block_shots"][0]
    both = sw.run_sweep(inst, samples, gap, pge, gap, "none", tier2_max_thresholds=1000)
    g = both["tier2"]
    assert g["accept_rule"] == ">=" and g["thresholds"] == alone["thresholds"]
    # PGE threshold -inf rejects nothing early: the tier-2 counts are the gap-alone sweep.
    cell0 = g["grid"][0]
    assert cell0["early_rejected"] == 0 and cell0["threshold"] == -INF
    assert cell0["accepted"] == [r["accepted"] for r in alone["block_shots"]]
    assert cell0["errors"] == [r["errors"] for r in alone["block_shots"]]
    assert cell0["ler"] == [r["ler"] for r in alone["block_shots"]]
    for cell in g["grid"]:
        for a, e, l in zip(cell["accepted"], cell["errors"], cell["ler"]):
            assert l == (e / a if a else None)
    # Every cell: early rejected + accepted at tier-2 -inf == candidates; the grid's
    # tier-1 thresholds are a subset of the row thresholds.
    for cell in g["grid"]:
        assert cell["early_rejected"] + cell["accepted"][0] == 400
        assert cell["threshold"] in both["thresholds"]
    assert len(g["grid"]) <= len(both["thresholds"])
    # Explicit lists: one value -> one point, in the gap's own units.
    one = sw.run_sweep(inst, samples, gap, pge, gap, "none", thresholds=[20.0],
                       tier2_thresholds=[1.0, 3.0])
    assert len(one["block_shots"]) == 1 and one["thresholds"] == [20.0]
    assert one["tier2"]["thresholds"] == [1.0, 3.0]
    assert one["block_shots"][0]["accepted"] == int((pge.final_gap >= 20.0).sum())


def test_bb_per_observable(runs_root):
    inst, samples, pge, dec = _runs("bb_n72d6r6p0.001", runs_root, 150, ["bposd", "bplsd_cluster"])
    out = sw.run_sweep(inst, samples, dec["bposd"], pge, None, "none")
    assert out["n_observables"] == 12
    prev = None
    for b, c, p in zip(out["block_shots"], out["block_cells"], out["per_obs_cells"]):
        assert c["accepted"] == 12 * b["accepted"]
        assert p["accepted"] >= c["accepted"]                 # per-obs keeps at least block's cells
        assert p["errors"] >= c["errors"]
        if prev is not None:
            assert b["accepted"] <= prev                      # non-increasing in the threshold
        prev = b["accepted"]
        assert sum(p["term_round_counts"]) == 150
    assert out["block_cells"][0]["errors"] == dec["bposd"].error.sum()
    # Lower-is-better tier 2: thresholds reported in Q units with the "<=" rule.
    clu = dec["bplsd_cluster"]
    both = sw.run_sweep(inst, samples, clu, pge, clu, "none")
    g = both["tier2"]
    assert g["accept_rule"] == "<=" and g["thresholds"][0] == INF and g["thresholds"][-1] == -INF
    assert g["thresholds"] == sorted(g["thresholds"], reverse=True)
    cell0 = g["grid"][0]
    assert cell0["accepted"][0] == 150                        # Q <= inf accepts everything
    q = clu.soft
    for t, acc in zip(g["thresholds"], cell0["accepted"]):
        assert acc == int((q <= t).sum())
    alone = sw.run_sweep(inst, samples, clu, None, clu, "none", thresholds=[0.001])
    assert alone["accept_rule"] == "<=" and alone["thresholds"] == [0.001]
    assert alone["block_shots"][0]["accepted"] == int((q <= 0.001).sum())


def test_cultivation_masks(runs_root):
    inst, samples, pge, dec = _runs("cultivation_d3d9p0.001", runs_root, 300,
                                    [DecodeConfig("bposd", mask="protocol"),
                                     DecodeConfig("bposd", mask="none")])
    kept_only, every = dec["bposd_protocol"], dec["bposd_none"]
    with pytest.raises(ValueError, match="did not decode"):
        sw.run_sweep(inst, samples, kept_only, pge, None, "none")
    a = sw.run_sweep(inst, samples, kept_only, pge, None, "protocol")
    assert a["n_candidates"] == int(kept_only.decoded.sum())
    # A run decoded under `protocol` also serves the stricter masks (subsets), not `none`.
    assert sorted(a["references"]) == sorted(["protocol", "matcher_hidden", "full"])
    b = sw.run_sweep(inst, samples, every, pge, None, "none")
    assert sorted(b["references"]) == sorted(["none", "protocol", "matcher_hidden", "full"])
    assert b["references"]["none"]["accepted"] == 300
    assert b["references"]["protocol"]["accepted"] == a["n_candidates"]
    # The -inf row of a masked sweep is that mask's reference point.
    c = sw.run_sweep(inst, samples, every, pge, None, "full")
    assert c["block_shots"][0]["accepted"] == c["references"]["full"]["accepted"]
    assert c["block_shots"][0]["errors"] == c["references"]["full"]["errors_shots"]
    assert c["block_shots"][0]["accepted_of_all"] == c["references"]["full"]["accepted_of_all"]


def test_cli_and_prefix(runs_root, result_root, capsys):
    inst, samples, pge, dec = _runs("surface_d3r3p0.001", runs_root, 400, [])
    key = samples.key
    sw.main(["surface_d3r3p0.001", "--seed", str(SEED), "--shots", "400",
             "--decode", "pymatching__demraw", "--pge", "python_sync_hardware__prior_weight",
             "--runs-root", str(runs_root), "--result-root", str(result_root)])
    out = capsys.readouterr().out
    path = result_root / inst.protocol / inst.name / "sweep" / key / (
        "python_sync_hardware__prior_weight_min__ogs5_bps4__q4.16.16"
        "__on__pymatching__demraw__masknone__masknone.json")
    assert "accept when score >= threshold" in out and "mask none" in out
    assert path.exists(), list((result_root / inst.protocol / inst.name / "sweep" / key).iterdir())
    doc = json.loads(path.read_text())
    assert doc["sample"] == key and doc["decode_run"] == "pymatching__demraw__masknone"
    with pytest.raises(FileExistsError):
        sw.main(["surface_d3r3p0.001", "--seed", str(SEED), "--shots", "400",
                 "--decode", "pymatching__demraw", "--pge", "python_sync_hardware",
                 "--runs-root", str(runs_root), "--result-root", str(result_root)])
    with pytest.raises(FileNotFoundError, match="matches 2 runs"):
        sw.main(["surface_d3r3p0.001", "--seed", str(SEED), "--shots", "400",
                 "--decode", "pymatching", "--pge", "python_sync_hardware",
                 "--runs-root", str(runs_root), "--result-root", str(result_root)])
