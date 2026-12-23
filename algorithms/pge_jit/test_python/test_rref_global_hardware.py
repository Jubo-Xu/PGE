"""
test_rref_global_hardware.py - ClusteringJITGlobalHardware (global-index
RREF, IncrementalRREFGlobal) against ClusteringJITHardware.

The model under test inherits the growth algorithm and changes only the
RREF representation (rows by detector id, merge = OR of det_mask, identity
columns, binary gap N_L / LE_mask), so both must agree exactly on random
PCMs and on cultivation circuits.  Also engine unit tests, width padding,
and slot exhaustion as a stuck verdict.
"""

import functools
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))            # algorithms/pge_jit
sys.path.insert(0, str(_HERE.parent.parent))     # algorithms

import numpy as np
import pytest

from clustering_jit_hardware import ClusteringJITHardware            # type: ignore
from clustering_jit_global_hardware import (                         # type: ignore
    ClusteringJITGlobalHardware,
)
from rref_global_hardware import IncrementalRREFGlobal              # type: ignore
from drivers.sync import run_sync                                    # type: ignore


# Random-PCM generators (duplicated on purpose: this file stands alone)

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


def _random_pcm(rng, n_logical):
    n_det = int(rng.integers(5, 13))
    n_fault = int(rng.integers(n_det, 3 * n_det))
    H = np.zeros((n_det, n_fault), dtype=np.uint8)
    for j in range(n_fault):
        deg = int(rng.integers(1, 4))
        dets = rng.choice(n_det, size=min(deg, n_det), replace=False)
        H[dets, j] = 1
    L = ((rng.random((n_logical, n_fault)) < 0.25).astype(np.uint8)
         if n_logical > 0 else np.zeros((0, n_fault), dtype=np.uint8))
    # Continuous probabilities: distinct weights, no tie-breaks.
    probs = rng.uniform(1e-4, 0.05, n_fault)
    time_round = rng.integers(0, int(rng.integers(1, 4)), n_det).astype(np.int64)
    return _StubPCM(H, L, probs, time_round, int(time_round.max()) + 1)


def _random_syndrome(rng, pcm):
    """Syndrome = H @ e: always in the image, so the termination guard cannot fire."""
    n_fault = pcm.H.shape[1]
    e = (rng.random(n_fault) < 0.15).astype(np.uint8)
    if not e.any():
        e[int(rng.integers(0, n_fault))] = 1
    return (pcm.H @ e) % 2


# Shared comparison helper

def _compare(pcm, syndrome, ogs, bps, width=None):
    """Run both models on the same input: clusters (faults and checks), det_mask,
    binary gap, N_L, LE_mask, per-observable gaps and the engine's structural invariants."""
    ref = ClusteringJITHardware(pcm)
    new = ClusteringJITGlobalHardware(pcm, width=width, debug_scan_check=True)

    run_sync(ref, syndrome, over_grow_step=ogs, bits_per_step=bps)
    run_sync(new, syndrome, over_grow_step=ogs, bits_per_step=bps)

    ref_valid = [c for c in ref.clusters if c.active and c.valid]
    new_valid = [c for c in new.clusters if c.active and c.valid]

    # Multiset of (faults, checks): several zero-fault clusters share the empty fault set.
    def _sig(clusters):
        return sorted((sorted(c.fault_nodes), sorted(c.check_nodes))
                      for c in clusters)

    assert _sig(ref_valid) == _sig(new_valid), (
        f"cluster mismatch\n  ref: {_sig(ref_valid)}\n  new: {_sig(new_valid)}"
    )

    # det_mask == check_nodes once a fault is absorbed; a zero-fault cluster has no rows yet.
    for cl in new_valid:
        mask = new.engine.det_mask[cl.slot_id]
        mask_set = {k for k in range(new.width) if (mask >> k) & 1}
        expected = cl.check_nodes if cl.fault_nodes else set()
        assert mask_set == expected, (
            f"det_mask {sorted(mask_set)} != expected {sorted(expected)} "
            f"for cluster with faults {sorted(cl.fault_nodes)}"
        )

    assert ref.compute_gap('binary') == new.compute_gap('binary')

    n_le_ref = sum(c.rref.n_logical_errors for c in ref_valid)
    assert n_le_ref == new.engine.N_L, (
        f"logical-error count: ref {n_le_ref} vs engine {new.engine.N_L}"
    )

    # LE_mask == OR of the reference's per-cluster masks.
    ref_mask = 0
    for c in ref_valid:
        ref_mask |= c.rref.logical_error_mask
    assert ref_mask == new.engine.LE_mask, (
        f"LE_mask: ref {ref_mask:b} vs engine {new.engine.LE_mask:b}"
    )
    assert ref.compute_gap_per_obs('binary') == new.compute_gap_per_obs('binary')

    # Live slots only: merged-away slots alias and go stale.
    live = [c.slot_id for c in new.clusters if c.active]
    new.engine.verify_block_structure(live)
    new.engine.verify_identity_columns()


# Equivalence on random PCMs

_CONFIGS = [(0, 1), (0, 2), (2, 3), (3, 4)]


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("ogs,bps", _CONFIGS)
def test_equivalence_random_pcm(seed, ogs, bps):
    """One random PCM per (seed, config), two syndromes: both models agree exactly."""
    rng = np.random.default_rng(seed)
    pcm = _random_pcm(rng, int(rng.integers(0, 4)))
    for _ in range(2):
        _compare(pcm, _random_syndrome(rng, pcm), ogs, bps)


# Engine unit tests (IncrementalRREFGlobal on its own)

def _bits(*ks):
    """Bitmask with the given detector indices set."""
    v = 0
    for k in ks:
        v |= 1 << k
    return v


class TestGlobalEngine:

    def test_fresh_engine_has_no_rows_and_is_vacuously_valid(self):
        e = IncrementalRREFGlobal(width=8, n_logical=1, n_clusters=4)
        assert e.N_L == 0 and not e.has_logical_error
        assert e.n_checks(0) == 0
        assert e.is_valid(0)

    def test_first_absorption_writes_identity_column_for_each_new_detector(self):
        e = IncrementalRREFGlobal(width=8, n_logical=1, n_clusters=4)
        # One fault on detectors {1,2}; detector 1 fired.
        e.add_columns([0], [_bits(1, 2)], s_new=_bits(1), L_new=[0b1])

        assert e.det_mask[0] == _bits(1, 2)
        assert (e.b >> 1) & 1 == 0        # row 1 took the pivot (lowest free row)
        assert (e.b >> 2) & 1 == 1        # row 2 stayed pivot-free ...
        assert e.M_T[2] == _bits(2)       # ... so its column is exactly e_2
        e.verify_identity_columns()
        e.verify_block_structure([0])

    def test_syndrome_bits_of_already_absorbed_detectors_are_ignored(self):
        """Raw syndrome bits on already absorbed detectors are ignored: two runs
        differing only in such spurious s_new bits end bit-identical."""
        def build(s_new_second):
            e = IncrementalRREFGlobal(width=8, n_logical=0, n_clusters=4)
            e.add_columns([0], [_bits(0, 1)], s_new=_bits(0), L_new=None)
            e.add_columns([0], [_bits(0, 3)], s_new=s_new_second, L_new=None)
            return e

        clean = build(_bits(3))              # only the newly absorbed detector
        noisy = build(_bits(0, 1, 3))        # + spurious bits on old detectors

        assert clean.s_prime == noisy.s_prime
        assert clean.b == noisy.b
        assert clean.M_T == noisy.M_T
        assert clean.det_mask == noisy.det_mask

    def test_dependent_column_that_flips_an_observable_counts_as_logical_error(self):
        e = IncrementalRREFGlobal(width=8, n_logical=1, n_clusters=4)
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b1])   # flips L0
        assert e.N_L == 0
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b0])   # same support, no flip
        assert e.N_L == 1 and e.has_logical_error

    def test_dependent_columns_set_the_observable_mask(self):
        e = IncrementalRREFGlobal(width=8, n_logical=2, n_clusters=4)
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b1, 0b0])   # pivot, flips L0 only
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b0, 0b0])   # null vector flips L0
        assert e.N_L == 1 and e.LE_mask == 0b01
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b1, 0b1])   # flips L1 only
        assert e.N_L == 2 and e.LE_mask == 0b11
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b1, 0b0])   # stabiliser
        assert e.N_L == 2 and e.LE_mask == 0b11

    def test_dependent_column_with_cancelling_parity_is_a_stabiliser(self):
        e = IncrementalRREFGlobal(width=8, n_logical=1, n_clusters=4)
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b1])
        e.add_columns([0], [_bits(0)], s_new=0, L_new=[0b1])   # parity cancels
        assert e.N_L == 0 and not e.has_logical_error

    def test_all_zero_column_models_an_unused_batch_slot_and_changes_nothing(self):
        e = IncrementalRREFGlobal(width=8, n_logical=1, n_clusters=4)
        e.add_columns([0], [_bits(0, 1), 0], s_new=_bits(0), L_new=[0b01])
        assert e.N_L == 0
        assert e.det_mask[0] == _bits(0, 1)
        e.verify_identity_columns()

    def test_merge_is_an_or_of_det_masks_and_aliases_every_participant(self):
        e = IncrementalRREFGlobal(width=16, n_logical=1, n_clusters=4)
        e.add_columns([0], [_bits(0, 1)], s_new=_bits(0), L_new=[0b0])
        e.add_columns([1], [_bits(8, 9)], s_new=_bits(8), L_new=[0b0])
        m0, m1 = e.det_mask[0], e.det_mask[1]
        assert m0 & m1 == 0, "clusters must partition the detectors"

        # A fault spanning both clusters merges them in one transaction.
        e.add_columns([0, 1], [_bits(1, 8)], s_new=0, L_new=[0b0])
        assert e.det_mask[0] == m0 | m1
        assert e.det_mask[1] == e.det_mask[0], "absorbed id stays a live alias"
        e.verify_block_structure([0])

    def test_two_clusters_have_independent_validity(self):
        e = IncrementalRREFGlobal(width=16, n_logical=0, n_clusters=4)
        # Cluster 0: fault on {0,1}, syndrome only at 0 -> not in the image.
        e.add_columns([0], [_bits(0, 1)], s_new=_bits(0), L_new=None)
        # Cluster 1: fault on {8,9}, no syndrome -> in the image.
        e.add_columns([1], [_bits(8, 9)], s_new=0, L_new=None)
        assert not e.is_valid(0)
        assert e.is_valid(1)

    def test_block_structure_survives_growth_and_merge(self):
        rng = np.random.default_rng(7)
        e = IncrementalRREFGlobal(width=32, n_logical=1, n_clusters=8)
        for _ in range(6):      # cluster 0 grows in the low index range
            e.add_columns([0], [int(rng.integers(1, 1 << 12))],
                          s_new=0, L_new=[int(rng.integers(0, 2))])
        for _ in range(6):      # cluster 1 grows in the high index range
            e.add_columns([1], [int(rng.integers(1, 1 << 12)) << 16],
                          s_new=0, L_new=[int(rng.integers(0, 2))])
        e.verify_block_structure([0, 1])
        e.verify_identity_columns()

        e.add_columns([0, 1], [_bits(0, 16)], s_new=0, L_new=[0b0])
        e.verify_block_structure([0])
        e.verify_identity_columns()


# Index-space width and scope guards

@pytest.mark.parametrize("seed", range(6))
def test_width_padding_leaves_results_unchanged(seed):
    """A width above n_det (holes from the bank relabelling) leaves the results unchanged."""
    rng = np.random.default_rng(seed + 400)
    pcm = _random_pcm(rng, int(rng.integers(0, 3)))
    _compare(pcm, _random_syndrome(rng, pcm), 2, 3,
             width=pcm.H.shape[0] + 13)


def test_width_below_ndet_is_rejected():
    rng = np.random.default_rng(3)
    pcm = _random_pcm(rng, 1)
    with pytest.raises(ValueError):
        ClusteringJITGlobalHardware(pcm, width=pcm.H.shape[0] - 1)


def test_weight_based_gaps_raise_and_counter_gaps_still_work():
    """No pivot weights in v1: null-space gaps raise, counter gaps still work."""
    rng = np.random.default_rng(5)
    pcm = _random_pcm(rng, 1)
    hw = ClusteringJITGlobalHardware(pcm)
    run_sync(hw, _random_syndrome(rng, pcm))

    for gap_type in ('prior_weight', 'hamming', 'weight_diff'):
        with pytest.raises(NotImplementedError):
            hw.compute_gap(gap_type)
        with pytest.raises(NotImplementedError):
            hw.compute_gap_per_obs(gap_type)
    assert len(hw.compute_gap_per_obs('binary')) == 1

    for gap_type in ('num_check', 'num_fault', 'fault_prior_weight'):
        assert isinstance(hw.compute_gap(gap_type, aggregate='max'), float)


# Real cultivation circuit

@functools.lru_cache(maxsize=None)
def _cultivation_case(d1, d2, shots=3, r_in_escape=3, r_post_escape=0):
    """Cultivation circuit, its PCM and seeded shots, cached per (d1, d2):
    28 (over_grow_step, bits_per_step) configs share each circuit."""
    _repo = _HERE.parent.parent.parent
    sys.path.insert(0, str(_repo / 'protocols' / 'magic_state_cultivation' / 'upstream' / 'src'))
    sys.path.insert(0, str(_repo / 'protocols' / 'magic_state_cultivation'))

    CircuitGenerator = pytest.importorskip(
        'circuit_generator').CircuitGenerator
    from parity_matrix_construct_jit import ParityCheckMatricesJIT  # type: ignore

    cg = CircuitGenerator.from_input_params(
        basis='Y', gateset='css', circuit_type='end2end-inplace-distillation',
        noise_model='uniform-depolarizing', noise_strength=1e-3,
        injection_protocol='unitary',
        r_in_escape=r_in_escape, r_post_escape=r_post_escape,
        d1=d1, d2=d2, HasNoise=True)
    cg.generate()
    dem = cg.noisy_circuit.detector_error_model().flattened()

    pcm = ParityCheckMatricesJIT.from_DEM(dem)
    assert pcm.n_logical_check_nodes == 0

    dets, _obs, _err = dem.compile_sampler(seed=1234).sample(
        shots=shots, bit_packed=False)
    return pcm, np.asarray(dets, dtype=np.uint8)


@pytest.mark.parametrize("d1", [3, 5])
@pytest.mark.parametrize("d2", [11, 13, 15])
@pytest.mark.parametrize("bps", [1, 2, 4, 8])
@pytest.mark.parametrize("ogs", [0, 5, 10, 15, 20, 25, 30])
def test_equivalence_cultivation_circuit(ogs, bps, d1, d2):
    """Sampled cultivation syndromes through both models agree exactly over the
    growth tunables (large over_grow_step produces the dependent columns)."""
    pytest.importorskip('stim')
    pcm, dets = _cultivation_case(d1=d1, d2=d2)
    for i in range(dets.shape[0]):
        _compare(pcm, dets[i], ogs, bps)


# Cluster slot exhaustion: a shot that needs more than C slots ends as stuck

_SURFACE_DEM = (Path(__file__).resolve().parent.parent.parent.parent
                / 'protocols' / 'surface_code_memory' / 'stim_dem' / 'surface_d5r5p0.001.dem')


@pytest.mark.skipif(not _SURFACE_DEM.exists(), reason=f"DEM not found: {_SURFACE_DEM}")
def test_slot_exhaustion_is_a_stuck_verdict():
    """A shot over C slots ends stuck (all gaps -inf) in the round of the failing
    seed, identical to the unlimited run before it; shots within C are identical."""
    stim = pytest.importorskip('stim')
    from parity_matrix_construct_jit import ParityCheckMatricesJIT  # type: ignore

    dem = stim.DetectorErrorModel.from_file(str(_SURFACE_DEM))
    pcm = ParityCheckMatricesJIT.from_DEM(dem)
    dets = np.asarray(dem.compile_sampler(seed=5).sample(shots=200, bit_packed=False)[0],
                      dtype=np.uint8)
    C = 6
    ref = ClusteringJITGlobalHardware(pcm, quant=None)
    lim = ClusteringJITGlobalHardware(pcm, quant=None, max_clusters=C)
    assert ref.max_clusters == ref.n_det
    n_over = 0
    for i in range(dets.shape[0]):
        kw = dict(over_grow_step=15, bits_per_step=4, gap_type='binary', collect_stats=True)
        r = run_sync(ref, dets[i], **kw)
        s = run_sync(lim, dets[i], **kw)
        assert not r['slots_exhausted'] and r['slots_exhausted_round'] is None
        if r['n_cluster_slots_used'] <= C:
            assert not s['slots_exhausted']
            assert s['gap_trajectory'] == r['gap_trajectory']
            assert s['n_cluster_slots_used'] == r['n_cluster_slots_used']
            assert s['n_total_logical_errors'] == r['n_total_logical_errors']
            continue
        n_over += 1
        assert s['slots_exhausted'] and s['n_cluster_slots_used'] == C
        k = s['slots_exhausted_round']
        assert 0 <= k < len(s['gap_trajectory'])
        assert s['gap_trajectory'][:k] == r['gap_trajectory'][:k]
        assert all(g == float('-inf') for g in s['gap_trajectory'][k:])
        assert all(g == float('-inf') for g in s['gap_per_obs_trajectory'][-1])
        assert lim.compute_gap('binary') == float('-inf')
    assert n_over >= 5, "the sample must contain shots over the limit"
