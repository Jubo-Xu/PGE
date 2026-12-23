"""
test_clustering_hardware.py - tests for ClusteringJITHardware.

Anchors: debug_scan_check on every run (availability-mask selection ==
brute-force boundary scan at every step), dp / avail-mask invariants after
every shot, end-of-shot structural invariants, directed commit-then-pause
cases, quantised run == float run on the dequantised weights, and a
bb_n72d6r6 DEM smoke test.  Bit-exactness against the engine-backed model
lives in test_rref_global_hardware.py.
"""

import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))            # algorithms/pge_jit
sys.path.insert(0, str(_HERE.parent.parent))     # algorithms

import numpy as np
import pytest

from clustering_jit_hardware import ClusteringJITHardware       # type: ignore
from quantization_hardware import QuantConfig                   # type: ignore
from drivers.sync import run_sync                               # type: ignore

_DEM_PATH = (_HERE.parent.parent.parent
             / 'protocols' / 'bb_code_memory' / 'stim_dem' / 'bb_n72d6r6p0.001.dem')


# Synthetic PCM stub + generators

class _StubPCM:
    """Minimal PCM exposing exactly what both clustering engines need."""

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


def _random_pcm(rng: np.random.Generator, n_logical: int) -> _StubPCM:
    n_det = int(rng.integers(5, 13))
    n_fault = int(rng.integers(n_det, 3 * n_det))
    H = np.zeros((n_det, n_fault), dtype=np.uint8)
    for j in range(n_fault):
        deg = int(rng.integers(1, 4))
        dets = rng.choice(n_det, size=min(deg, n_det), replace=False)
        H[dets, j] = 1
    if n_logical > 0:
        L = (rng.random((n_logical, n_fault)) < 0.25).astype(np.uint8)
    else:
        L = np.zeros((0, n_fault), dtype=np.uint8)
    # Continuous probabilities: distinct weights, no tie-breaks in float mode.
    probs = rng.uniform(1e-4, 0.05, n_fault)
    time_round = rng.integers(0, int(rng.integers(1, 4)), n_det).astype(np.int64)
    total_rounds = int(time_round.max()) + 1
    return _StubPCM(H, L, probs, time_round, total_rounds)


def _random_syndrome(rng: np.random.Generator, pcm: _StubPCM) -> np.ndarray:
    """Syndrome = H @ e for a random e: always in the image, so the run terminates."""
    n_fault = pcm.H.shape[1]
    e = (rng.random(n_fault) < 0.15).astype(np.uint8)
    if not e.any():
        e[int(rng.integers(0, n_fault))] = 1
    return (pcm.H @ e) % 2


# Invariant helpers

def _both_inf_or_close(a: float, b: float, label: str) -> None:
    if math.isinf(a) or math.isinf(b):
        assert a == b, f"{label}: {a} != {b}"
    else:
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), \
            f"{label}: {a} != {b}"


def _check_dp_invariant(hw: ClusteringJITHardware) -> None:
    seeds = {cl.seed_check for cl in hw.clusters}
    for c in range(hw.n_det):
        contribs = [hw.absorb_vw[j] for j in hw.check_to_faults[c]
                    if j in hw.absorb_vw]
        if c in seeds:
            contribs.append(hw.quant.zero_weight)
        expected = min(contribs) if contribs else hw.quant.vw_inf
        assert hw.dp[c] == expected, (
            f"dp invariant violated at check {c}: dp={hw.dp[c]}, "
            f"expected {expected}"
        )


def _check_mask_invariant(hw: ClusteringJITHardware) -> None:
    for c in range(hw.n_det):
        lst = hw.sorted_check_to_faults[c]
        for pos, j in enumerate(lst):
            bit = (hw.avail_mask[c] >> pos) & 1
            expected = 1 if hw.global_fault_membership[j] is None else 0
            assert bit == expected, (
                f"mask invariant violated: check {c} pos {pos} "
                f"(fault {j}): bit={bit}, expected {expected}"
            )


def _check_final_invariants(hw: ClusteringJITHardware,
                            syndrome: np.ndarray) -> None:
    """End of shot: creation-ordered ids, active clusters valid and disjoint,
    every fired detector claimed, membership tables consistent."""
    assert [cl.cluster_id for cl in hw.clusters] == list(range(len(hw.clusters)))

    seen_faults: set[int] = set()
    claimed: set[int] = set()
    for cl in hw.clusters:
        if not cl.active:
            continue
        assert cl.valid, f"active cluster {cl.cluster_id} not valid at end"
        assert not (cl.fault_nodes & seen_faults), "fault partition overlap"
        seen_faults |= cl.fault_nodes
        claimed |= cl.check_nodes
        assert cl.rref.is_valid()
    fired = {int(c) for c in np.nonzero(syndrome)[0]}
    assert fired <= claimed, f"fired detectors unclaimed: {fired - claimed}"
    for j, owner in enumerate(hw.global_fault_membership):
        if owner is not None and owner.active:
            assert j in owner.fault_nodes


# Layer 1: random-run invariants

_CONFIGS = [(0, 1), (0, 2), (3, 1), (3, 4)]


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("ogs,bps", _CONFIGS)
def test_random_runs_internal_invariants(seed, ogs, bps):
    """Random PCMs / syndromes per (ogs, bps): scan check at every step, state
    and structural invariants after every shot, one RREF transaction per step."""
    rng = np.random.default_rng(seed)
    n_logical = int(rng.integers(0, 3))
    pcm = _random_pcm(rng, n_logical)
    hw = ClusteringJITHardware(pcm, quant=None, debug_scan_check=True)
    for _ in range(2):
        syndrome = _random_syndrome(rng, pcm)
        stats = run_sync(hw, syndrome, over_grow_step=ogs,
                         bits_per_step=bps, gap_type='prior_weight',
                         collect_stats=True)
        assert stats['n_add_columns_calls'] <= stats['n_grow_one_step']
        assert isinstance(stats['final_gap'], float)
        _check_dp_invariant(hw)
        _check_mask_invariant(hw)
        _check_final_invariants(hw, syndrome)


def test_empty_syndrome():
    rng = np.random.default_rng(123)
    pcm = _random_pcm(rng, 1)
    syndrome = np.zeros(pcm.H.shape[0], dtype=np.uint8)
    new = ClusteringJITHardware(pcm, debug_scan_check=True)
    run_sync(new, syndrome)
    assert new.active_valid_clusters == {}
    assert new.compute_gap('binary') == float('inf')
    assert new.compute_gap('prior_weight') == float('inf')


# Layer 1b: directed commit-then-pause cases

def _tiny_pcm(n_det, faults, probs, time_round):
    """faults: list of detector-index tuples, one per fault column."""
    H = np.zeros((n_det, len(faults)), dtype=np.uint8)
    for j, dets in enumerate(faults):
        for c in dets:
            H[c, j] = 1
    L = np.zeros((0, len(faults)), dtype=np.uint8)
    tr = np.asarray(time_round, dtype=np.int64)
    return _StubPCM(H, L, probs=probs, time_round=tr,
                    total_rounds=int(tr.max()) + 1)


def test_future_fault_pauses_only_self():
    """A future fault pauses only the grower; its neighbours find the fault
    from their own side."""
    # det0, det1 fire in round 0; det2 is round 1.  f = {0,1,2} is A's cheapest
    # but future; g = {1} is B's cheapest and free; h = {0} completes A later.
    pcm = _tiny_pcm(3, faults=[(0, 1, 2), (1,), (0,)],
                    probs=[0.05, 0.10, 0.001], time_round=[0, 0, 1])
    syndrome = np.array([1, 1, 0], dtype=np.uint8)

    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    hw.begin_shot(over_grow_step=0, bits_per_step=1)
    hw.feed_round(0, syndrome)

    A, B = hw.clusters                    # det0 -> id 0, det1 -> id 1
    assert A.seed_check == 0 and B.seed_check == 1
    assert A.paused and A.unblock_round == 1
    assert not A.fault_nodes              # A absorbed nothing
    assert not B.paused and B.valid and B.fault_nodes == {1}

    hw.feed_round(1, syndrome)            # A wakes; f now current -> merge
    assert A.active and not B.active      # survivor is the GROWER
    assert A.fault_nodes == {0, 1, 2} and A.valid and not A.paused
    _check_dp_invariant(hw)
    _check_mask_invariant(hw)
    _check_final_invariants(hw, syndrome)


def test_merge_with_paused_partner_inherits_wake_round():
    """Colliding with a paused cluster merges it now; the survivor is the
    grower (even if younger) and inherits the wake round; the wake is a no-op."""
    # B (det0, id 0) pauses on fB = {0,2} (det2 is round 2); A (det1, id 1)
    # selects fAB = {0,1} and collides with the paused B.
    pcm = _tiny_pcm(3, faults=[(0, 2), (0, 1), (0,), (1,)],
                    probs=[0.05, 0.01, 0.002, 0.001],
                    time_round=[0, 0, 2])
    syndrome = np.array([1, 1, 0], dtype=np.uint8)

    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    hw.begin_shot(over_grow_step=0, bits_per_step=1)
    hw.feed_round(0, syndrome)

    B, A = hw.clusters                    # det0 -> B id 0, det1 -> A id 1
    assert B.seed_check == 0 and A.seed_check == 1
    assert not B.active                   # merged away by A's step
    assert A.active and A.fault_nodes == {1}
    assert A.valid                        # fAB alone explains det0+det1
    assert A.paused and A.unblock_round == 2      # inherited from B

    hw.feed_round(2, syndrome)            # wake is a no-op on a valid cluster
    assert A.active and A.valid and not A.paused
    assert A.fault_nodes == {1}
    hw.get_active_valid_clusters()
    _check_final_invariants(hw, syndrome)


def test_merge_and_free_share_one_transaction():
    """A step that merges and absorbs a free fault issues one RREF transaction."""
    # All round 0: A (det0) selects hA = {0,2} (free) and fAB = {0,1} (to B) in one m = 2 step.
    pcm = _tiny_pcm(3, faults=[(0, 2), (0, 1)],
                    probs=[0.05, 0.01], time_round=[0, 0, 0])
    syndrome = np.array([1, 1, 0], dtype=np.uint8)

    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    stats = run_sync(hw, syndrome, over_grow_step=0, bits_per_step=2,
                     collect_stats=True)
    assert stats['n_grow_one_step'] == 1
    assert stats['n_add_columns_calls'] == 1
    A = hw.clusters[0]
    assert A.active and A.fault_nodes == {0, 1}
    assert not hw.clusters[1].active
    _check_final_invariants(hw, syndrome)


# Layer 2: streaming + guards

@pytest.mark.parametrize("seed", range(6))
def test_coalesced_feed_runs_clean(seed):
    """The coalesced feed_round(k > current + 1) path (wake + seed per skipped
    round, then one growth pass) satisfies the same invariants as per-round feeding."""
    rng = np.random.default_rng(seed + 500)
    pcm = _random_pcm(rng, int(rng.integers(0, 3)))
    syndrome = _random_syndrome(rng, pcm)
    T = pcm.total_rounds

    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    hw.begin_shot(over_grow_step=2, bits_per_step=2)
    hw.feed_round(T - 1, syndrome)          # coalesced advance
    hw.get_active_valid_clusters()

    _check_dp_invariant(hw)
    _check_mask_invariant(hw)
    _check_final_invariants(hw, syndrome)


@pytest.mark.parametrize("seed", range(6))
def test_rref_sizing_stats_are_consistent(seed):
    """The RREF sizing stats bound what happened; rref.n_checks <= len(check_nodes)."""
    rng = np.random.default_rng(seed + 3000)
    pcm = _random_pcm(rng, int(rng.integers(0, 3)))
    syndrome = _random_syndrome(rng, pcm)
    m = int(rng.integers(1, 5))

    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    stats = run_sync(hw, syndrome, over_grow_step=1, bits_per_step=m,
                     collect_stats=True)

    true_peak_rows = 0
    for cl in hw.clusters:
        assert cl.rref.n_checks <= len(cl.check_nodes), (
            f"cluster {cl.cluster_id}: rref.n_checks={cl.rref.n_checks} > "
            f"len(check_nodes)={len(cl.check_nodes)}"
        )
        true_peak_rows = max(true_peak_rows, cl.rref.n_checks)
    assert stats['max_cluster_rref_rows'] == true_peak_rows
    assert stats['max_cluster_rref_rows'] <= stats['max_cluster_check_nodes']

    assert stats['max_new_fault_columns_per_add'] <= m
    max_deg = max((len(cs) for cs in hw.fault_to_checks), default=0)
    assert (stats['max_new_check_rows_per_add']
            <= stats['max_new_fault_columns_per_add'] * max_deg)
    assert stats['max_column_length_per_add'] <= stats['max_cluster_rref_rows']

    assert stats['max_clusters_per_merge'] in (0,) or \
        stats['max_clusters_per_merge'] >= 2
    if stats['max_clusters_per_merge'] == 0:
        assert stats['max_absorbed_check_rows_per_merge'] == 0


@pytest.mark.parametrize("seed", range(6))
def test_pooled_storage_stats(seed):
    """Pooled peaks dominate the final live demand, pivot <= dense, and bound the per-cluster maxima."""
    rng = np.random.default_rng(seed + 5000)
    pcm = _random_pcm(rng, int(rng.integers(0, 3)))
    syndrome = _random_syndrome(rng, pcm)
    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    stats = run_sync(hw, syndrome, over_grow_step=1,
                     bits_per_step=int(rng.integers(1, 4)),
                     collect_stats=True)

    rows = sq = piv = 0
    for cl in hw.clusters:
        if not cl.active:
            continue
        R = cl.rref.n_checks
        rows += R
        sq   += R * R
        piv  += (R - cl.rref.b.bit_count()) * R
    assert stats['max_total_rref_rows']        >= rows
    assert stats['max_total_t_elements']       >= sq
    assert stats['max_total_t_pivot_elements'] >= piv

    assert (stats['max_total_t_pivot_elements']
            <= stats['max_total_t_elements'])
    R_max = stats['max_cluster_rref_rows']
    assert stats['max_total_rref_rows']  >= R_max
    assert stats['max_total_t_elements'] >= R_max * R_max


@pytest.mark.parametrize("seed", range(5))
def test_t_occupancy_tracking(seed):
    """T-occupancy stats are None when off; when on they bound the popcounts and the dense capacity."""
    rng = np.random.default_rng(seed + 4000)
    pcm = _random_pcm(rng, int(rng.integers(0, 3)))
    syndrome = _random_syndrome(rng, pcm)

    off = ClusteringJITHardware(pcm)
    stats_off = run_sync(off, syndrome, bits_per_step=2, collect_stats=True)
    for f in ('max_t_ones_per_cluster', 'max_t_ones_per_column',
              't_ones_at_max_rref_rows'):
        assert stats_off[f] is None, f"{f} should be None when tracking is off"

    on = ClusteringJITHardware(pcm, track_t_occupancy=True,
                               debug_scan_check=True)
    stats = run_sync(on, syndrome, bits_per_step=2, collect_stats=True)
    R = stats['max_cluster_rref_rows']

    parts_off = {frozenset(cl.fault_nodes)
                 for cl in off.active_valid_clusters.values()}
    parts_on = {frozenset(cl.fault_nodes)
                for cl in on.active_valid_clusters.values()}
    assert parts_off == parts_on

    assert stats['max_t_ones_per_column'] <= R
    assert stats['max_t_ones_per_cluster'] <= R * R
    assert stats['t_ones_at_max_rref_rows'] <= R * R
    assert stats['max_t_ones_per_cluster'] >= stats['max_t_ones_per_column']

    # Popcount is not monotone, so the sampled peak may exceed the final count.
    for cl in on.clusters:
        final_ones = sum(c.bit_count() for c in cl.rref.T_cols)
        assert final_ones <= stats['max_t_ones_per_cluster']
        for c in cl.rref.T_cols:
            assert c.bit_count() <= stats['max_t_ones_per_column']


def test_rejects_logical_check_nodes():
    rng = np.random.default_rng(7)
    pcm = _random_pcm(rng, 1)
    pcm.n_logical_check_nodes = 1
    with pytest.raises(ValueError):
        ClusteringJITHardware(pcm)


def test_termination_guard_on_invalid_syndrome():
    """Syndrome outside the image: the guard raises instead of looping forever."""
    H = np.array([[1], [1]], dtype=np.uint8)
    L = np.zeros((0, 1), dtype=np.uint8)
    pcm = _StubPCM(H, L, probs=[0.01],
                   time_round=np.zeros(2, dtype=np.int64), total_rounds=1)
    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    hw.begin_shot()
    with pytest.raises(RuntimeError, match="cannot become valid"):
        hw.feed_round(0, np.array([1, 0], dtype=np.uint8))


def test_unsupported_gap_types_raise():
    rng = np.random.default_rng(9)
    pcm = _random_pcm(rng, 1)
    hw = ClusteringJITHardware(pcm)
    run_sync(hw, _random_syndrome(rng, pcm))
    with pytest.raises(NotImplementedError):
        hw.compute_gap('hamming')
    with pytest.raises(NotImplementedError):
        hw.compute_gap('weight_diff')
    for gt in ('fault_prior_weight', 'fault_virtual_weight',
               'num_check', 'num_fault'):
        assert isinstance(hw.compute_gap(gt, aggregate='max'), float)
    assert isinstance(
        hw.compute_gap('prior_weight', normalize=True), float,
    )


# Layer 3: quantization

def test_quantized_equals_float_on_dequantized_weights():
    """A quantised run equals a float run on the dequantised weights (multiples
    of delta are exact in double); widths wide enough that saturation never fires."""
    q = QuantConfig.fixed(frac_bits=6, weight_bits=16, gap_bits=28, vw_bits=28)

    for seed in range(8):
        rng = np.random.default_rng(seed + 900)
        n_logical = int(rng.integers(0, 3))
        pcm = _random_pcm(rng, n_logical)

        hw_q = ClusteringJITHardware(pcm, quant=q, debug_scan_check=True)

        hw_f = ClusteringJITHardware(pcm, quant=None, debug_scan_check=True)
        w_deq = [q.weight_to_float(w) for w in hw_q.weights_gap]
        hw_f.weights_gap = w_deq
        hw_f.weights_cluster_vw = list(w_deq)
        hw_f._rebuild_sorted_adjacency()

        for _ in range(2):
            syndrome = _random_syndrome(rng, pcm)
            run_sync(hw_q, syndrome, over_grow_step=2, bits_per_step=2)
            run_sync(hw_f, syndrome, over_grow_step=2, bits_per_step=2)

            parts_q = {frozenset(cl.fault_nodes)
                       for cl in hw_q.active_valid_clusters.values()}
            parts_f = {frozenset(cl.fault_nodes)
                       for cl in hw_f.active_valid_clusters.values()}
            assert parts_q == parts_f, "quantized vs dequantized partitions"

            by_faults_f = {frozenset(cl.fault_nodes): cl
                           for cl in hw_f.active_valid_clusters.values()}
            for key_cl in hw_q.active_valid_clusters.values():
                key = frozenset(key_cl.fault_nodes)
                fcl = by_faults_f[key]
                _both_inf_or_close(
                    q.gap_to_float(key_cl.rref.min_gap),
                    fcl.rref.min_gap,
                    f"dequantized per-cluster gap {sorted(key)}",
                )
                assert key_cl.rref.n_logical_errors == fcl.rref.n_logical_errors

            _both_inf_or_close(hw_q.compute_gap('prior_weight'),
                               hw_f.compute_gap('prior_weight'),
                               "dequantized global gap")
            assert hw_q.compute_gap('binary') == hw_f.compute_gap('binary')

            _check_dp_invariant(hw_q)
            _check_mask_invariant(hw_q)


@pytest.mark.parametrize("quant", [
    QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=16),
    QuantConfig.fixed(frac_bits=2, weight_bits=6, gap_bits=10),
    QuantConfig.fixed(frac_bits=0, weight_bits=4, gap_bits=6),   # saturates
])
def test_quantized_narrow_widths_run_clean(quant):
    for seed in range(5):
        rng = np.random.default_rng(seed + 1700)
        pcm = _random_pcm(rng, int(rng.integers(0, 3)))
        hw = ClusteringJITHardware(pcm, quant=quant, debug_scan_check=True)
        for _ in range(2):
            syndrome = _random_syndrome(rng, pcm)
            stats = run_sync(hw, syndrome, over_grow_step=1, bits_per_step=3,
                             gap_type='prior_weight', collect_stats=True)
            assert isinstance(stats['final_gap'], float)
            _check_dp_invariant(hw)
            _check_mask_invariant(hw)


def test_ones_mode_runs_clean():
    """'ones' weights (BFS growth): uniform vw table, invariants hold, ids carry the ordering."""
    rng = np.random.default_rng(4242)
    pcm = _random_pcm(rng, 2)
    syndrome = _random_syndrome(rng, pcm)

    hw = ClusteringJITHardware(pcm, debug_scan_check=True)
    hw.configure_clustering_weights('ones')
    one = hw.quant.weight_to_vw(hw.quant.quantize_weight(1.0))
    assert all(w == one for w in hw.weights_cluster_vw)

    run_sync(hw, syndrome, bits_per_step=2)
    _check_dp_invariant(hw)
    _check_mask_invariant(hw)
    _check_final_invariants(hw, syndrome)


# Layer 4: real-DEM smoke test

@pytest.mark.skipif(not _DEM_PATH.exists(),
                    reason=f"cached DEM not found: {_DEM_PATH}")
def test_real_dem_smoke():
    stim = pytest.importorskip("stim")
    from parity_matrix_construct_jit import ParityCheckMatricesJIT  # type: ignore

    dem = stim.DetectorErrorModel.from_file(str(_DEM_PATH))
    pcm = ParityCheckMatricesJIT.from_DEM(dem)
    assert pcm.n_logical_check_nodes == 0

    sampler = dem.compile_sampler()
    dets, _obs, _err = sampler.sample(shots=6, bit_packed=False)

    hw = ClusteringJITHardware(pcm, quant=None, debug_scan_check=True)

    for i in range(dets.shape[0]):
        syndrome = np.asarray(dets[i], dtype=np.uint8)
        stats = run_sync(hw, syndrome, bits_per_step=2, collect_stats=True)
        assert stats['n_add_columns_calls'] <= stats['n_grow_one_step']
        assert hw.compute_gap('binary') in (float('inf'), float('-inf'))
        _check_dp_invariant(hw)
        _check_mask_invariant(hw)
        _check_final_invariants(hw, syndrome)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
