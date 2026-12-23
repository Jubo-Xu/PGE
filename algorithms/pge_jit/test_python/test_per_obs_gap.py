"""
test_per_obs_gap.py - per-observable gaps (compute_gap_per_obs) of the
reference and hardware models.

On random multi-observable PCMs and the bb_n72d6r6 DEM: min over
observables == block gap; entry l == brute force over the stored null
vectors flipping l (with and without normalize); a single observable
equals the block gap for every aggregate; the sync driver records the
per-observable fields; unsupported gap types raise.
"""

import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))            # algorithms/pge_jit
sys.path.insert(0, str(_HERE.parent.parent))     # algorithms

import numpy as np
import pytest

from clustering_jit import ClusteringJIT                   # type: ignore
from clustering_jit_hardware import ClusteringJITHardware  # type: ignore
from quantization_hardware import QuantConfig              # type: ignore
from drivers.sync import run_sync                          # type: ignore

_DEM_PATH = (_HERE.parent.parent.parent
             / 'protocols' / 'bb_code_memory' / 'stim_dem' / 'bb_n72d6r6p0.001.dem')

INF = float('inf')


# Random-PCM generators (same construction as test_rref_global_hardware.py)

class _StubPCM:
    def __init__(self, H, L, probs, time_round, total_rounds):
        self.H = H
        self.L = L
        self.error_data = [
            {'prob': float(probs[j]),
             'detectors': frozenset(int(i) for i in np.nonzero(H[:, j])[0])}
            for j in range(H.shape[1])
        ]
        self.time_round = time_round
        self.total_rounds = total_rounds
        self.n_logical_check_nodes = 0


def _random_pcm(rng, n_logical):
    n_det = int(rng.integers(5, 13))
    n_fault = int(rng.integers(n_det, 3 * n_det))
    H = np.zeros((n_det, n_fault), dtype=np.uint8)
    for j in range(n_fault):
        deg = int(rng.integers(1, 4))
        dets = rng.choice(n_det, size=min(deg, n_det), replace=False)
        H[dets, j] = 1
    L = (rng.random((n_logical, n_fault)) < 0.25).astype(np.uint8)
    probs = rng.uniform(1e-4, 0.05, n_fault)
    time_round = rng.integers(0, int(rng.integers(1, 4)), n_det).astype(np.int64)
    return _StubPCM(H, L, probs, time_round, int(time_round.max()) + 1)


def _random_syndrome(rng, pcm):
    n_fault = pcm.H.shape[1]
    e = (rng.random(n_fault) < 0.15).astype(np.uint8)
    if not e.any():
        e[int(rng.integers(0, n_fault))] = 1
    return (pcm.H @ e) % 2


# Brute-force reference from the stored null vectors

def _brute_force(clustering: ClusteringJIT):
    """Return (min_hamming[l], min_prior_weight[l], count[l]) over every
    logical-error null vector of every active valid cluster that flips l."""
    n = clustering.n_logical
    mh  = [INF] * n
    mpw = [INF] * n
    cnt = [0] * n
    weights = clustering.weights_gap
    for cl in clustering.clusters:
        if not (cl.active and cl.valid):
            continue
        fmap = cl.cluster_fault_idx_to_pcm_fault_idx
        for z, flip in zip(cl.rref.Z_logical_errors, cl.rref.Z_logical_flips):
            h  = z.bit_count()
            pw = sum(float(weights[fmap[k]])
                     for k in range(z.bit_length()) if (z >> k) & 1)
            for l in range(n):
                if (flip >> l) & 1:
                    cnt[l] += 1
                    mh[l]  = min(mh[l], h)
                    mpw[l] = min(mpw[l], pw)
    return mh, mpw, cnt


def _check_one_run(clustering: ClusteringJIT) -> bool:
    """All per-observable checks on a finished shot; True if it had a logical-error null vector."""
    n = clustering.n_logical
    mh, mpw, cnt = _brute_force(clustering)

    binary = clustering.compute_gap_per_obs('binary')
    hamm   = clustering.compute_gap_per_obs('hamming')
    prior  = clustering.compute_gap_per_obs('prior_weight')
    assert len(binary) == len(hamm) == len(prior) == n

    assert min(binary) == clustering.compute_gap('binary')
    assert min(hamm)   == clustering.compute_gap('hamming')
    assert math.isclose(min(prior), clustering.compute_gap('prior_weight'),
                        rel_tol=1e-12) or min(prior) == clustering.compute_gap('prior_weight')

    for l in range(n):
        assert binary[l] == (-INF if cnt[l] > 0 else INF)
        assert hamm[l] == mh[l]
        if mpw[l] == INF:
            assert prior[l] == INF
        else:
            assert math.isclose(prior[l], mpw[l], rel_tol=1e-12)

    hamm_n  = clustering.compute_gap_per_obs('hamming', normalize=True)
    prior_n = clustering.compute_gap_per_obs('prior_weight', normalize=True)
    for l in range(n):
        if cnt[l] == 0:
            assert hamm_n[l] == INF and prior_n[l] == INF
        else:
            assert math.isclose(hamm_n[l],  mh[l]  / math.sqrt(cnt[l]), rel_tol=1e-12)
            assert math.isclose(prior_n[l], mpw[l] / math.sqrt(cnt[l]), rel_tol=1e-12)

    return any(c > 0 for c in cnt)


# Tests

@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("ogs,bps", [(0, 1), (2, 1), (1, 2), (3, 3)])
def test_random_pcm_multi_observable(seed, ogs, bps):
    rng = np.random.default_rng(1000 * seed + 10 * ogs + bps)
    pcm = _random_pcm(rng, n_logical=int(rng.integers(2, 6)))
    cl = ClusteringJIT(pcm)
    for _ in range(3):
        syndrome = _random_syndrome(rng, pcm)
        run_sync(cl, syndrome, over_grow_step=ogs, bits_per_step=bps)
        _check_one_run(cl)


def test_suite_is_not_vacuous():
    """Enough random cases produce logical errors on several observables."""
    rng = np.random.default_rng(7)
    shots_with_le = 0
    obs_with_le = 0
    for _ in range(60):
        pcm = _random_pcm(rng, n_logical=4)
        cl = ClusteringJIT(pcm)
        run_sync(cl, _random_syndrome(rng, pcm), over_grow_step=2, bits_per_step=1)
        if _check_one_run(cl):
            shots_with_le += 1
            obs_with_le += sum(1 for g in cl.compute_gap_per_obs('binary') if g == -INF)
    assert shots_with_le >= 10
    assert obs_with_le > shots_with_le          # some shots flip several observables


@pytest.mark.parametrize("aggregate", ['min', 'sum', 'max'])
def test_single_observable_matches_block_gap(aggregate):
    rng = np.random.default_rng(99)
    for _ in range(30):
        pcm = _random_pcm(rng, n_logical=1)
        cl = ClusteringJIT(pcm)
        run_sync(cl, _random_syndrome(rng, pcm), over_grow_step=2, bits_per_step=1)
        for gt in ('hamming', 'prior_weight'):
            for normalize in (False, True):
                per = cl.compute_gap_per_obs(gt, aggregate=aggregate, normalize=normalize)
                blk = cl.compute_gap(gt, aggregate=aggregate, normalize=normalize)
                assert len(per) == 1
                assert per[0] == blk or math.isclose(per[0], blk, rel_tol=1e-12)
        assert cl.compute_gap_per_obs('binary') == [cl.compute_gap('binary')]


def _check_hardware_run(hw: ClusteringJITHardware) -> bool:
    """Cluster-level aggregation of the hardware model's per-observable values."""
    n = hw.n_logical
    valid = [cl for cl in hw.clusters if cl.active and cl.valid]
    binary = hw.compute_gap_per_obs('binary')
    prior  = hw.compute_gap_per_obs('prior_weight')
    prior_n = hw.compute_gap_per_obs('prior_weight', normalize=True)
    assert len(binary) == len(prior) == len(prior_n) == n

    assert min(binary) == hw.compute_gap('binary')
    blk = hw.compute_gap('prior_weight')
    assert min(prior) == blk or math.isclose(min(prior), blk, rel_tol=1e-12)

    for l in range(n):
        cnt = sum(cl.rref.n_logical_errors_obs[l] for cl in valid)
        mins = [hw.quant.gap_to_float(cl.rref.min_gap_obs[l]) for cl in valid
                if cl.rref.n_logical_errors_obs[l] > 0]
        assert binary[l] == (-INF if cnt > 0 else INF)
        if cnt == 0:
            assert prior[l] == INF and prior_n[l] == INF
        else:
            assert prior[l] == min(mins)
            assert math.isclose(prior_n[l], min(mins) / math.sqrt(cnt), rel_tol=1e-12)
    with pytest.raises(NotImplementedError):
        hw.compute_gap_per_obs('hamming')
    return any(g == -INF for g in binary)


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("quant", [None, QuantConfig.fixed(frac_bits=6, weight_bits=16, gap_bits=24)],
                         ids=['float', 'fixed'])
def test_hardware_model_random_pcm(seed, quant):
    rng = np.random.default_rng(500 + seed)
    pcm = _random_pcm(rng, n_logical=int(rng.integers(2, 6)))
    hw = ClusteringJITHardware(pcm, quant=quant, debug_scan_check=True)
    for ogs, bps in ((0, 1), (2, 1), (1, 2)):
        run_sync(hw, _random_syndrome(rng, pcm), over_grow_step=ogs, bits_per_step=bps)
        _check_hardware_run(hw)


def test_hardware_model_agrees_with_reference_on_binary_mask():
    """Both models on the same input: same length, each min equals its own
    block verdict (growth semantics differ, so the values are not compared)."""
    rng = np.random.default_rng(11)
    hits = 0
    for _ in range(40):
        pcm = _random_pcm(rng, n_logical=3)
        syn = _random_syndrome(rng, pcm)
        ref = ClusteringJIT(pcm)
        hw  = ClusteringJITHardware(pcm)
        run_sync(ref, syn, over_grow_step=2); run_sync(hw, syn, over_grow_step=2)
        a = ref.compute_gap_per_obs('binary'); b = hw.compute_gap_per_obs('binary')
        assert len(a) == len(b) == 3
        assert min(a) == ref.compute_gap('binary') and min(b) == hw.compute_gap('binary')
        hits += int(-INF in b)
    assert hits >= 5


@pytest.mark.parametrize("backend_name", ['python_sync', 'python_sync_hardware',
                                          'python_sync_global_hardware'])
def test_sync_driver_records_per_obs_gaps(backend_name):
    """run_sync records per-observable fields for supported gap types, None otherwise."""
    import importlib
    be = importlib.import_module(f"backends.{backend_name}")
    rng = np.random.default_rng(21)
    pcm = _random_pcm(rng, n_logical=3)
    cl = be.build_clustering(pcm)
    assert be.SUPPORTED_PER_OBS_GAP_TYPES == cl.PER_OBS_GAP_TYPES

    seen_le = False
    for _ in range(25):
        syn = _random_syndrome(rng, pcm)
        for gt in be.SUPPORTED_GAP_TYPES:
            st = be.run_one_shot(cl, syn, over_grow_step=2, gap_type=gt,
                                 threshold=10.0, collect_stats=True)
            if gt in cl.PER_OBS_GAP_TYPES:
                traj = st['gap_per_obs_trajectory']
                assert len(traj) == len(st['gap_trajectory']) == pcm.total_rounds
                assert all(len(g) == 3 for g in traj)
                assert st['final_gap_per_obs'] == traj[-1]
                assert st['final_gap_per_obs'] == cl.compute_gap_per_obs(gt)
                blk = st['final_gap']
                assert min(traj[-1]) == blk or math.isclose(min(traj[-1]), blk, rel_tol=1e-12)
                fr = st['first_round_gap_below_threshold_per_obs']
                assert len(fr) == 3
                # block crossing = earliest per-observable crossing
                per = [r for r in fr if r is not None]
                assert st['first_round_gap_below_threshold'] == (min(per) if per else None)
                seen_le |= (-INF in traj[-1])
            else:
                assert st['gap_per_obs_trajectory'] is None
                assert st['final_gap_per_obs'] is None
                assert st['first_round_gap_below_threshold_per_obs'] is None
    assert seen_le


def test_unsupported_gap_types_raise():
    rng = np.random.default_rng(3)
    pcm = _random_pcm(rng, n_logical=2)
    cl = ClusteringJIT(pcm)
    run_sync(cl, _random_syndrome(rng, pcm))
    for gt in ('weight_diff', 'n_valid_clusters', 'nonsense'):
        with pytest.raises(NotImplementedError):
            cl.compute_gap_per_obs(gt)


@pytest.mark.skipif(not _DEM_PATH.exists(),
                    reason=f"DEM not found: {_DEM_PATH}")
def test_bb_n72d6r6_dem():
    stim = pytest.importorskip("stim")
    from parity_matrix_construct_jit import ParityCheckMatricesJIT  # type: ignore

    dem = stim.DetectorErrorModel.from_file(str(_DEM_PATH))
    pcm = ParityCheckMatricesJIT.from_DEM(dem)
    assert pcm.L.shape[0] == 12

    dets, _obs, _err = dem.compile_sampler(seed=1).sample(shots=40, bit_packed=False)
    cl = ClusteringJIT(pcm)
    hw = ClusteringJITHardware(pcm, quant=None)
    shots_with_le = 0
    for i in range(dets.shape[0]):
        syn = np.asarray(dets[i], dtype=np.uint8)
        run_sync(cl, syn, over_grow_step=5, bits_per_step=1)
        run_sync(hw, syn, over_grow_step=5, bits_per_step=1)
        if _check_one_run(cl):
            shots_with_le += 1
        _check_hardware_run(hw)
    assert shots_with_le >= 1


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
