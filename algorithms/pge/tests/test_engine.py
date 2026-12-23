"""pge.PGE (C++ engine) against the pge_jit golden model, shot for shot."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pge

from conftest import small_dems

SHOTS = {"surface_d3r3p0.001": 400, "surface_d5r5p0.001": 150, "color_d3r3p0.001": 300,
         "bb_n72d6r6p0.001": 120, "cultivation_d3d9p0.001": 60, "fold_f3p0.001": 60}


def _golden(dem, quant_py, dets, ogs, bps, gap_type, aggregate="min", normalize=False, ones=False,
            global_model=False):
    """pge_jit run_sync per shot; ``global_model`` = the global-RREF model (binary gap golden)."""
    from clustering_jit_hardware import ClusteringJITHardware
    from clustering_jit_global_hardware import ClusteringJITGlobalHardware
    from drivers.sync import run_sync
    from parity_matrix_construct_jit import ParityCheckMatricesJIT

    pcm = ParityCheckMatricesJIT.from_DEM(dem)
    cl = (ClusteringJITGlobalHardware if global_model else ClusteringJITHardware)(pcm, quant=quant_py)
    if ones:
        cl.configure_clustering_weights("ones")
    out = []
    for row in dets:
        out.append(run_sync(cl, row.astype(np.uint8), over_grow_step=ogs, bits_per_step=bps,
                            gap_type=gap_type, aggregate=aggregate, normalize=normalize,
                            collect_stats=True))
    return out


def _quants(spec):
    from quantization_hardware import QuantConfig
    if spec is None:
        return None, QuantConfig.float64()
    return pge.Quant.fixed(*spec), QuantConfig.fixed(*spec)


def _sample(dem, path, n=None, seed=11):
    shots = n or SHOTS.get(path.stem, 50)
    dets = dem.compile_sampler(seed=seed).sample(shots)[0]
    return dets


def _assert_gaps(got, exp, exact):
    got = np.asarray(got, dtype=np.float64)
    exp = np.asarray(exp, dtype=np.float64)
    assert got.shape == exp.shape
    inf_g, inf_e = ~np.isfinite(got), ~np.isfinite(exp)
    np.testing.assert_array_equal(inf_g, inf_e)
    np.testing.assert_array_equal(got[inf_g], exp[inf_e])
    if exact:
        np.testing.assert_array_equal(got[~inf_g], exp[~inf_e])
    else:
        np.testing.assert_allclose(got[~inf_g], exp[~inf_e], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("path", small_dems(), ids=lambda p: p.stem)
@pytest.mark.parametrize("spec", [None, (4, 8, 16, 16)], ids=["float", "q4.8.16.16"])
@pytest.mark.parametrize("ogs,bps", [(0, 1), (5, 4), (15, 4)], ids=["ogs0_bps1", "ogs5_bps4", "ogs15_bps4"])
def test_prior_weight_matches_golden(path, spec, ogs, bps, stim):
    dem = stim.DetectorErrorModel.from_file(str(path))
    quant, quant_py = _quants(spec)
    dets = _sample(dem, path)
    est = pge.PGE(dem, over_grow_step=ogs, bits_per_step=bps, quant=quant)
    res = est.decode_batch(dets, trajectory=True, stats=True)
    gold = _golden(dem, quant_py, dets, ogs, bps, "prior_weight")
    exact = spec is not None

    assert not res.stuck.any()
    _assert_gaps(res.trajectory, [g["gap_trajectory"] for g in gold], exact)
    _assert_gaps(res.trajectory_per_obs, [g["gap_per_obs_trajectory"] for g in gold], exact)
    _assert_gaps(res.gap, [g["final_gap"] for g in gold], exact)
    np.testing.assert_array_equal(res.n_null_logical, [g["n_total_logical_errors"] for g in gold])
    np.testing.assert_array_equal(res.logical_error, [g["n_total_logical_errors"] > 0 for g in gold])
    st = res.stats
    np.testing.assert_array_equal(st["n_clusters"], [g["n_total_clusters"] for g in gold])
    np.testing.assert_array_equal(st["n_steps"], [g["n_grow_one_step"] for g in gold])
    np.testing.assert_array_equal(st["n_valid_clusters"], [g["n_active_valid_clusters"] for g in gold])
    np.testing.assert_array_equal(st["max_cluster_faults"], [g["max_cluster_fault_nodes"] for g in gold])
    np.testing.assert_array_equal(st["max_cluster_dets"], [g["max_cluster_check_nodes"] for g in gold])
    np.testing.assert_array_equal(st["max_total_rows"], [g["max_total_rref_rows"] for g in gold])
    np.testing.assert_array_equal(st["max_growing"], [g["max_growing"] for g in gold])
    exp_first = [-1 if g["first_round_logical_error_anywhere"] is None else g["first_round_logical_error_anywhere"]
                 for g in gold]
    np.testing.assert_array_equal(st["first_round_le"], exp_first)
    if ogs == 15:   # the strict setting flags a few percent of the shots everywhere
        assert res.logical_error.any()


@pytest.mark.parametrize("gap_type", ["fault_prior_weight", "fault_virtual_weight", "num_check", "num_fault"])
@pytest.mark.parametrize("aggregate", ["min", "sum", "max"])
def test_simple_gap_types(gap_type, aggregate, stim):
    path = [p for p in small_dems() if p.stem == "bb_n72d6r6p0.001"][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = _sample(dem, path, n=60)
    est = pge.PGE(dem, over_grow_step=3, bits_per_step=2, gap_type=gap_type, aggregate=aggregate)
    res = est.decode_batch(dets, trajectory=True)
    gold = _golden(dem, None, dets, 3, 2, gap_type, aggregate=aggregate)
    _assert_gaps(res.trajectory, [g["gap_trajectory"] for g in gold], False)
    assert res.gap_per_obs is None and res.trajectory_per_obs is None


@pytest.mark.parametrize("path", small_dems(), ids=lambda p: p.stem)
@pytest.mark.parametrize("ogs,bps", [(1, 4), (15, 4)], ids=["ogs1_bps4", "ogs15_bps4"])
def test_binary_matches_hardware_rule(path, ogs, bps, stim):
    """Binary gap == the global-RREF golden model (hardware rule): sticky -inf from
    first_round_le, reject set == shots with a logical-flipping null vector."""
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = _sample(dem, path)
    quant, quant_py = _quants((4, 8, 16, 16))
    est = pge.PGE(dem, over_grow_step=ogs, bits_per_step=bps, gap_type="binary", quant=quant)
    res = est.decode_batch(dets, trajectory=True, stats=True)
    assert not res.stuck.any()
    gold = _golden(dem, quant_py, dets, ogs, bps, "binary", global_model=True)
    _assert_gaps(res.trajectory, [g["gap_trajectory"] for g in gold], True)
    _assert_gaps(res.trajectory_per_obs, [g["gap_per_obs_trajectory"] for g in gold], True)
    _assert_gaps(res.gap, [g["final_gap"] for g in gold], True)

    traj = np.asarray(res.trajectory)
    rejected = traj == -np.inf
    # sticky: once -inf, -inf in every later round
    assert np.array_equal(np.maximum.accumulate(rejected, axis=1), rejected)
    first = np.where(rejected.any(axis=1), rejected.argmax(axis=1), -1)
    np.testing.assert_array_equal(first, res.stats["first_round_le"])
    np.testing.assert_array_equal(res.gap == -np.inf, res.n_null_logical > 0)
    np.testing.assert_array_equal(res.gap == -np.inf, res.logical_error)
    # per-observable: the block flag is the OR over observables
    np.testing.assert_array_equal((np.asarray(res.gap_per_obs) == -np.inf).any(axis=1), res.gap == -np.inf)
    if ogs == 15:
        assert res.logical_error.any()


def test_binary_early_stop_at_first_flip(stim):
    """Binary early_stop ends in the round of the first flip, verdicts unchanged."""
    path = [p for p in small_dems() if p.stem == "cultivation_d3d9p0.001"][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = _sample(dem, path, n=200)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4, gap_type="binary")
    full = est.decode_batch(dets, stats=True)
    early = est.decode_batch(dets, stats=True, threshold=0.0, early_stop=True)
    np.testing.assert_array_equal(early.gap, full.gap)
    np.testing.assert_array_equal(early.termination_round, full.stats["first_round_le"])
    rej = full.gap == -np.inf
    assert rej.any()
    assert (early.stats["n_steps"][rej] <= full.stats["n_steps"][rej]).all()
    assert (early.stats["n_steps"][rej] < full.stats["n_steps"][rej]).any()


def test_normalize_and_ones(stim):
    path = [p for p in small_dems() if p.stem == "color_d3r3p0.001"][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = _sample(dem, path, n=200)
    est = pge.PGE(dem, over_grow_step=8, bits_per_step=4, normalize=True, aggregate="sum", cluster_weights="ones")
    res = est.decode_batch(dets, trajectory=True)
    gold = _golden(dem, None, dets, 8, 4, "prior_weight", aggregate="sum", normalize=True, ones=True)
    _assert_gaps(res.trajectory, [g["gap_trajectory"] for g in gold], False)
    _assert_gaps(res.trajectory_per_obs, [g["gap_per_obs_trajectory"] for g in gold], False)


def test_null_vectors_are_null_vectors(stim):
    path = [p for p in small_dems() if p.stem == "bb_n72d6r6p0.001"][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    m = pge.load_model(dem)
    dets = _sample(dem, path, n=80)
    est = pge.PGE(m, over_grow_step=5, bits_per_step=4)
    res = est.decode_batch(dets, null_vectors="all", threads=2)
    nv = res.null_vectors
    assert nv is not None
    # Dense H and L of the model for the check.
    H = np.zeros((m.n_det, m.n_faults), dtype=np.uint8)
    for j in range(m.n_faults):
        H[m.fault_det[m.fault_det_ptr[j]:m.fault_det_ptr[j + 1]], j] = 1
    obs = np.asarray(m.obs_mask, dtype=np.uint64)
    w = np.asarray(m.weight_raw)
    n_records = 0
    n_logical = 0
    for s in range(len(dets)):
        recs = nv.of_shot(s)
        n_records += len(recs)
        for faults, weight, flip in recs:
            assert len(set(faults.tolist())) == len(faults)
            assert not (H[:, faults].sum(axis=1) % 2).any(), "not in the null space"
            exp_flip = 0
            for j in faults:
                exp_flip ^= int(obs[j])
            assert flip == exp_flip
            assert math.isclose(weight, float(w[faults].sum()), rel_tol=1e-9)
            n_logical += flip != 0
    assert n_records > 0
    # "logical" keeps exactly the flipping ones (n_null_logical counts valid clusters only).
    res_l = est.decode_batch(dets, null_vectors="logical")
    assert res_l.null_vectors.shot_ptr[-1] == n_logical
    assert (res_l.null_vectors.flip != 0).all()
    assert (res_l.n_null_logical <= np.diff(res_l.null_vectors.shot_ptr)).all()


def test_threshold_and_early_stop(stim):
    path = [p for p in small_dems() if p.stem == "surface_d3r3p0.001"][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = _sample(dem, path, n=400)
    est = pge.PGE(dem, over_grow_step=5, bits_per_step=4)
    full = est.decode_batch(dets, trajectory=True, threshold=float("inf"))
    # termination round = first round with a finite gap.
    exp = np.full(len(dets), -1)
    for s in range(len(dets)):
        fin = np.flatnonzero(np.isfinite(full.trajectory[s]))
        if fin.size:
            exp[s] = fin[0]
    np.testing.assert_array_equal(full.termination_round, exp)
    early = est.decode_batch(dets, trajectory=True, threshold=float("inf"), early_stop=True)
    np.testing.assert_array_equal(early.termination_round, exp)
    for s in range(len(dets)):
        if exp[s] >= 0:
            # Held at the gap of the termination round afterwards.
            assert (early.trajectory[s, exp[s]:] == full.trajectory[s, exp[s]]).all()
            assert (early.trajectory[s, :exp[s]] == full.trajectory[s, :exp[s]]).all()
        else:
            np.testing.assert_array_equal(early.trajectory[s], full.trajectory[s])


def test_threads_and_inputs_identical(stim):
    path = [p for p in small_dems() if p.stem == "cultivation_d3d9p0.001"][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = _sample(dem, path, n=200)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4, quant=(4, 8, 16, 16))
    a = est.decode_batch(dets, trajectory=True, threads=1)
    b = est.decode_batch(dets, trajectory=True, threads=8)
    packed = np.packbits(dets, axis=1, bitorder="little")
    c = est.decode_batch(packed, trajectory=True, threads=3)
    for r in (b, c):
        np.testing.assert_array_equal(a.trajectory, r.trajectory)
        np.testing.assert_array_equal(a.trajectory_per_obs, r.trajectory_per_obs)
        np.testing.assert_array_equal(a.n_null_logical, r.n_null_logical)
    assert repr(est).startswith("PGE(")
    with pytest.raises(ValueError):
        pge.PGE(dem, gap_type="hamming")
    with pytest.raises(ValueError):
        est.decode_batch(dets[:, :5])
