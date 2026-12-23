"""
test_parity_matrix_construct_jit.py - tests for ParityCheckMatricesJIT.

Layers 1-4 mirror algorithms/test_python/test_parity_matrix_construct.py
(structure, single-fault stim oracle, decompose consistency, optional ldpc
cross-check); layer 5 covers the JIT fields time_round / total_rounds:
dense round = rank of the DEM t coordinate, sentinel detectors (t = -10)
in round 0, ready_round = max over a fault's detectors.  Fixtures: three
cultivation variants and a d5 surface code, built once at import.
"""

import sys
from pathlib import Path

_HERE       = Path(__file__).resolve().parent
_ALGORITHMS = _HERE.parent.parent
_REPO_ROOT  = _ALGORITHMS.parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_ALGORITHMS))
sys.path.insert(0, str(_REPO_ROOT / 'protocols' / 'magic_state_cultivation' / 'upstream' / 'src'))

import numpy as np
import pytest
import stim
from hypothesis import given, settings
import hypothesis.strategies as st

import cultiv  # type: ignore
import gen     # type: ignore

from parity_matrix_construct_jit import (
    ParityCheckMatricesJIT,
    _T_COORD_INDEX,
    _T_LOGICAL_SENTINEL,
)


# Fixtures

def _make_cultivation_dem(
    dsurface: int = 7,
    r_growing: int = 3,
    r_end: int = 0,
    basis: str = 'Y',
    decompose: bool = False,
) -> stim.DetectorErrorModel:
    """Build a noisy cultivation DEM with configurable round counts."""
    ideal = cultiv.make_end2end_cultivation_circuit(
        dcolor=3, dsurface=dsurface, basis=basis,
        r_growing=r_growing, r_end=r_end, inject_style='unitary',
    )
    noisy = gen.NoiseModel.uniform_depolarizing(1e-3) \
        .noisy_circuit_skipping_mpp_boundaries(ideal)
    return noisy.detector_error_model(
        decompose_errors=decompose,
        ignore_decomposition_failures=decompose,
        flatten_loops=True,
    )


def _make_surface_dem() -> stim.DetectorErrorModel:
    """Small surface-code memory DEM: fast fixture, all edges <= 2."""
    circuit = stim.Circuit.generated(
        'surface_code:rotated_memory_z',
        rounds=5,
        distance=5,
        before_round_data_depolarization=0.001,
    )
    return circuit.detector_error_model(decompose_errors=False, flatten_loops=True)


# Three cultivation variants with different round counts.
_DEM_CULTIV_UNDEC = _make_cultivation_dem(dsurface=7,  r_growing=3, r_end=0, decompose=False)
_DEM_CULTIV_DEC   = _make_cultivation_dem(dsurface=7,  r_growing=3, r_end=0, decompose=True)
_DEM_CULTIV_LONG  = _make_cultivation_dem(dsurface=7,  r_growing=3, r_end=5, decompose=False)
_DEM_CULTIV_DSURF15 = _make_cultivation_dem(dsurface=15, r_growing=3, r_end=0, decompose=False)
_DEM_SURF         = _make_surface_dem()

PCM_UNDEC      = ParityCheckMatricesJIT.from_DEM(_DEM_CULTIV_UNDEC,    decompose=False)
PCM_DEC        = ParityCheckMatricesJIT.from_DEM(_DEM_CULTIV_DEC,      decompose=True)
PCM_LONG       = ParityCheckMatricesJIT.from_DEM(_DEM_CULTIV_LONG,     decompose=False)
PCM_DSURF15    = ParityCheckMatricesJIT.from_DEM(_DEM_CULTIV_DSURF15,  decompose=False)
PCM_SURF       = ParityCheckMatricesJIT.from_DEM(_DEM_SURF,            decompose=False)

_ALL_FIXTURES = [
    (PCM_UNDEC,   _DEM_CULTIV_UNDEC,   "cultiv-undec-r3+0"),
    (PCM_DEC,     _DEM_CULTIV_DEC,     "cultiv-dec-r3+0"),
    (PCM_LONG,    _DEM_CULTIV_LONG,    "cultiv-undec-r3+5"),
    (PCM_DSURF15, _DEM_CULTIV_DSURF15, "cultiv-undec-dsurf15"),
    (PCM_SURF,    _DEM_SURF,           "surface-code-d5r5"),
]


# Helpers

def _single_fault_syndrome(
    pcm: ParityCheckMatricesJIT,
    j: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-derive (H[:, j], L[:, j]) through stim: a one-instruction DEM at
    p = 1.0 for fault j, sampled once -> (syndrome, obs_flips)."""
    ed = pcm.error_data[j]
    det_ids = sorted(ed['detectors'])
    obs_ids = [k for k in range(pcm.L.shape[0]) if pcm.L[k, j] == 1]

    parts = [f"D{d}" for d in det_ids] + [f"L{o}" for o in obs_ids]
    if not parts:
        n_det = pcm.H.shape[0]
        n_obs = pcm.L.shape[0]
        return np.zeros(n_det, dtype=np.uint8), np.zeros(n_obs, dtype=np.uint8)

    instruction = f"error(1.0) {' '.join(parts)}"
    max_det = pcm.H.shape[0] - 1
    det_decl = "\n".join(f"detector D{d}" for d in range(max_det + 1))
    dem = stim.DetectorErrorModel(f"{instruction}\n{det_decl}")

    syndrome_2d, obs_2d, _ = dem.compile_sampler().sample(shots=1)
    syndrome = syndrome_2d[0].astype(np.uint8)
    obs_raw  = obs_2d[0].astype(np.uint8)

    n_obs_full = pcm.L.shape[0]
    obs = np.zeros(n_obs_full, dtype=np.uint8)
    obs[:len(obs_raw)] = obs_raw

    return syndrome, obs


def _coords_for_dem(dem: stim.DetectorErrorModel) -> dict:
    return dem.get_detector_coordinates()


def _rank_for_coords(coords: dict) -> dict:
    """Raw physical t coordinate -> dense round index (empty rounds removed)."""
    ts = sorted({
        int(c[_T_COORD_INDEX]) for c in coords.values()
        if len(c) > _T_COORD_INDEX and c[_T_COORD_INDEX] != _T_LOGICAL_SENTINEL
    })
    return {t: r for r, t in enumerate(ts)}


# Layer 1: structural invariants

class TestLayer1Structural:

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_1a_H_L_are_binary(self, pcm, dem, label):
        assert set(np.unique(pcm.H)).issubset({0, 1}), f"[{label}] H not binary"
        assert set(np.unique(pcm.L)).issubset({0, 1}), f"[{label}] L not binary"

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_1b_shapes_match_stats(self, pcm, dem, label):
        s = pcm.stats
        assert pcm.H.shape == (s['n_detectors'], s['n_faults']), f"[{label}] H shape"
        assert pcm.L.shape == (s['n_observables'], s['n_faults']), f"[{label}] L shape"
        assert len(pcm.error_data) == s['n_faults'], f"[{label}] error_data length"

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1c_detectors_match_H_undec(self, j):
        from_H    = frozenset(int(i) for i in np.where(PCM_UNDEC.H[:, j])[0])
        from_meta = PCM_UNDEC.error_data[j]['detectors']
        assert from_H == from_meta

    @given(st.integers(0, PCM_DEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1c_detectors_match_H_dec(self, j):
        from_H    = frozenset(int(i) for i in np.where(PCM_DEC.H[:, j])[0])
        from_meta = PCM_DEC.error_data[j]['detectors']
        assert from_H == from_meta

    @given(st.integers(0, PCM_SURF.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1c_detectors_match_H_surf(self, j):
        from_H    = frozenset(int(i) for i in np.where(PCM_SURF.H[:, j])[0])
        from_meta = PCM_SURF.error_data[j]['detectors']
        assert from_H == from_meta

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1d_is_boundary_consistency(self, j):
        ed = PCM_UNDEC.error_data[j]
        if ed['is_boundary']:
            assert len(ed['detectors']) <= 1
        else:
            assert len(ed['detectors']) > 1

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1e_is_timelike_consistency(self, j):
        ed     = PCM_UNDEC.error_data[j]
        coords = _coords_for_dem(_DEM_CULTIV_UNDEC)
        if ed['is_boundary']:
            assert not ed['is_timelike']
            return
        t_vals = set()
        for det_id in ed['detectors']:
            c = coords.get(det_id, [])
            if len(c) > _T_COORD_INDEX:
                t_vals.add(c[_T_COORD_INDEX])
        assert ed['is_timelike'] == (len(t_vals) > 1)


# Layer 2: single-fault oracle

class TestLayer2SingleFaultOracle:

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_2_single_fault_oracle_undec(self, j):
        pcm = PCM_UNDEC
        syndrome, obs = _single_fault_syndrome(pcm, j)
        assert np.array_equal(syndrome, pcm.H[:, j]), f"j={j}: syndrome mismatch"
        assert np.array_equal(obs,      pcm.L[:, j]), f"j={j}: obs mismatch"

    @given(st.integers(0, PCM_DEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_2_single_fault_oracle_dec(self, j):
        pcm = PCM_DEC
        syndrome, obs = _single_fault_syndrome(pcm, j)
        assert np.array_equal(syndrome, pcm.H[:, j])
        assert np.array_equal(obs,      pcm.L[:, j])

    @given(st.integers(0, PCM_SURF.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_2_single_fault_oracle_surf(self, j):
        pcm = PCM_SURF
        syndrome, obs = _single_fault_syndrome(pcm, j)
        assert np.array_equal(syndrome, pcm.H[:, j])
        assert np.array_equal(obs,      pcm.L[:, j])

    def test_2_spot_check_long_and_dsurf15(self):
        """Sample 10 evenly-spaced faults from the larger cultivation variants."""
        for pcm, label in [(PCM_LONG, "long"), (PCM_DSURF15, "dsurf15")]:
            n = pcm.stats['n_faults']
            indices = [int(i * n / 10) for i in range(10)] if n >= 10 else list(range(n))
            for j in indices:
                syndrome, obs = _single_fault_syndrome(pcm, j)
                assert np.array_equal(syndrome, pcm.H[:, j]), f"[{label}] j={j}: syndrome"
                assert np.array_equal(obs,      pcm.L[:, j]), f"[{label}] j={j}: obs"


# Layer 3: decompose=False vs decompose=True

class TestLayer3DecomposeConsistency:

    def test_3a_same_detectors_and_observables(self):
        assert PCM_UNDEC.stats['n_detectors']  == PCM_DEC.stats['n_detectors']
        assert PCM_UNDEC.stats['n_observables'] == PCM_DEC.stats['n_observables']
        assert PCM_UNDEC.H.shape[0]            == PCM_DEC.H.shape[0]
        assert PCM_UNDEC.L.shape[0]            == PCM_DEC.L.shape[0]

    def test_3b_decompose_increases_or_equals_n_faults(self):
        assert PCM_DEC.stats['n_faults'] >= PCM_UNDEC.stats['n_faults']

    def test_3c_decomposed_mostly_small_edges(self):
        def large_edge_count(pcm):
            return sum(1 for ed in pcm.error_data if len(ed['detectors']) > 2)
        assert large_edge_count(PCM_DEC) < large_edge_count(PCM_UNDEC)


# Layer 4: optional ldpc oracle

try:
    from ldpc.ckt_noise import detector_error_model_to_check_matrices as _ldpc_dem_to_matrices
    _LDPC_AVAILABLE = True
except ImportError:
    _LDPC_AVAILABLE = False


def _xor_prob(p_old: float, p_new: float) -> float:
    return p_old * (1 - p_new) + p_new * (1 - p_old)


def _pcm_to_canonical(pcm: ParityCheckMatricesJIT):
    canonical: dict[tuple[frozenset, frozenset], float] = {}
    for j in range(pcm.stats['n_faults']):
        det_key = frozenset(int(i) for i in np.where(pcm.H[:, j])[0])
        obs_key = frozenset(int(k) for k in np.where(pcm.L[:, j])[0])
        key = (det_key, obs_key)
        p = float(pcm.error_data[j]['prob'])
        canonical[key] = _xor_prob(canonical[key], p) if key in canonical else p
    return canonical


def _ldpc_to_canonical(ldpc_mat):
    H = ldpc_mat.check_matrix.toarray()
    L = ldpc_mat.observables_matrix.toarray()
    priors = ldpc_mat.priors
    canonical: dict[tuple[frozenset, frozenset], float] = {}
    for j in range(H.shape[1]):
        det_key = frozenset(int(i) for i in np.where(H[:, j])[0])
        obs_key = frozenset(int(k) for k in np.where(L[:, j])[0])
        canonical[(det_key, obs_key)] = float(priors[j])
    return canonical


@pytest.mark.skipif(not _LDPC_AVAILABLE, reason="ldpc package not installed")
class TestLayer4LdpcOracle:

    def test_4a_surf_structural_match(self):
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_SURF, allow_undecomposed_hyperedges=True)
        assert set(_pcm_to_canonical(PCM_SURF).keys()) == set(_ldpc_to_canonical(ldpc_mat).keys())

    def test_4b_surf_priors_match(self):
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_SURF, allow_undecomposed_hyperedges=True)
        ours = _pcm_to_canonical(PCM_SURF)
        ldpc = _ldpc_to_canonical(ldpc_mat)
        for key, p_ldpc in ldpc.items():
            assert key in ours, f"missing key {key}"
            assert abs(ours[key] - p_ldpc) < 1e-12, (
                f"prior mismatch at key {key}: ours={ours[key]:.6e}, ldpc={p_ldpc:.6e}"
            )

    def test_4c_cultiv_undec_structural_match(self):
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_CULTIV_UNDEC, allow_undecomposed_hyperedges=True)
        assert set(_pcm_to_canonical(PCM_UNDEC).keys()) == set(_ldpc_to_canonical(ldpc_mat).keys())

    def test_4d_cultiv_undec_priors_match(self):
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_CULTIV_UNDEC, allow_undecomposed_hyperedges=True)
        ours = _pcm_to_canonical(PCM_UNDEC)
        ldpc = _ldpc_to_canonical(ldpc_mat)
        for key, p_ldpc in ldpc.items():
            assert abs(ours[key] - p_ldpc) < 1e-12


# Layer 5: time_round and total_rounds

class TestLayer5TimeInfo:
    """The JIT-only fields time_round and total_rounds."""

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_5a_time_round_shape_and_dtype(self, pcm, dem, label):
        assert isinstance(pcm.time_round, np.ndarray), \
            f"[{label}] time_round must be ndarray"
        assert pcm.time_round.dtype == np.int64, \
            f"[{label}] time_round dtype {pcm.time_round.dtype} != int64"
        assert pcm.time_round.shape == (pcm.stats['n_detectors'],), \
            f"[{label}] time_round shape {pcm.time_round.shape} != ({pcm.stats['n_detectors']},)"

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_5b_time_round_matches_dem_coords(self, pcm, dem, label):
        """time_round[c] = rank of the DEM t coordinate among the physical ones
        (empty rounds removed); sentinel detectors get 0."""
        coords = dem.get_detector_coordinates()
        physical_ts = sorted({
            int(coord[_T_COORD_INDEX])
            for coord in coords.values()
            if len(coord) > _T_COORD_INDEX and coord[_T_COORD_INDEX] != _T_LOGICAL_SENTINEL
        })
        rank = {t: r for r, t in enumerate(physical_ts)}
        mismatches = []
        for c, coord in coords.items():
            if len(coord) <= _T_COORD_INDEX:
                # coordinate shorter than expected: time_round stays 0
                if pcm.time_round[c] != 0:
                    mismatches.append((c, coord, pcm.time_round[c], 0))
                continue
            t = coord[_T_COORD_INDEX]
            if t == _T_LOGICAL_SENTINEL:
                expected = 0
            else:
                expected = rank[int(t)]
            if pcm.time_round[c] != expected:
                mismatches.append((c, coord, int(pcm.time_round[c]), expected))
        assert not mismatches, (
            f"[{label}] time_round mismatches (showing up to 5):\n"
            + "\n".join(
                f"  det {c}: coord={list(co)}, time_round={got}, expected={exp}"
                for c, co, got, exp in mismatches[:5]
            )
        )

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_5c_sentinel_detectors_map_to_zero(self, pcm, dem, label):
        """Every detector with sentinel t = -10 must have time_round[c] == 0."""
        coords = dem.get_detector_coordinates()
        sentinel_dets = [
            c for c, coord in coords.items()
            if len(coord) > _T_COORD_INDEX and coord[_T_COORD_INDEX] == _T_LOGICAL_SENTINEL
        ]
        for c in sentinel_dets:
            assert pcm.time_round[c] == 0, (
                f"[{label}] sentinel detector {c} has time_round={pcm.time_round[c]} != 0"
            )

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_5d_total_rounds_matches_max_physical_t(self, pcm, dem, label):
        """total_rounds == number of distinct physical t coordinates == max time_round + 1."""
        coords = dem.get_detector_coordinates()
        physical_ts = {
            int(coord[_T_COORD_INDEX])
            for coord in coords.values()
            if len(coord) > _T_COORD_INDEX and coord[_T_COORD_INDEX] != _T_LOGICAL_SENTINEL
        }
        expected = len(physical_ts) if physical_ts else 0
        assert pcm.total_rounds == expected, (
            f"[{label}] total_rounds={pcm.total_rounds} != expected {expected}"
        )
        assert pcm.total_rounds == int(pcm.time_round.max()) + 1

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_5d2_rounds_are_dense(self, pcm, dem, label):
        """Every round in 0..total_rounds-1 holds at least one detector."""
        present = set(int(r) for r in pcm.time_round)
        assert present == set(range(pcm.total_rounds)), (
            f"[{label}] rounds present {sorted(present)} != 0..{pcm.total_rounds - 1}"
        )

    @pytest.mark.parametrize("pcm,dem,label", _ALL_FIXTURES)
    def test_5e_stats_total_rounds_mirrors_attribute(self, pcm, dem, label):
        assert pcm.stats['total_rounds'] == pcm.total_rounds

    # 5f: ready_round[j] = max(time_round over the fault's detectors) must equal
    # the max dense round from the DEM coordinates (sentinel -> 0).

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_5f_ready_round_derivation_undec(self, j):
        pcm = PCM_UNDEC
        dets = pcm.error_data[j]['detectors']
        if not dets:
            return  # boundary fault with no detectors
        from_pcm = int(max(pcm.time_round[c] for c in dets))

        coords = _coords_for_dem(_DEM_CULTIV_UNDEC)
        from_dem = 0
        for c in dets:
            coord = coords.get(c, [])
            if len(coord) > _T_COORD_INDEX:
                t = coord[_T_COORD_INDEX]
                t_eff = 0 if t == _T_LOGICAL_SENTINEL else _rank_for_coords(coords)[int(t)]
                from_dem = max(from_dem, t_eff)

        assert from_pcm == from_dem, (
            f"j={j}: ready_round from time_round={from_pcm} "
            f"vs from DEM coords={from_dem}"
        )

    @given(st.integers(0, PCM_LONG.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_5f_ready_round_derivation_long(self, j):
        """Same check on a cultivation variant with more rounds."""
        pcm = PCM_LONG
        dets = pcm.error_data[j]['detectors']
        if not dets:
            return
        from_pcm = int(max(pcm.time_round[c] for c in dets))
        coords = _coords_for_dem(_DEM_CULTIV_LONG)
        from_dem = 0
        for c in dets:
            coord = coords.get(c, [])
            if len(coord) > _T_COORD_INDEX:
                t = coord[_T_COORD_INDEX]
                t_eff = 0 if t == _T_LOGICAL_SENTINEL else _rank_for_coords(coords)[int(t)]
                from_dem = max(from_dem, t_eff)
        assert from_pcm == from_dem

    @given(st.integers(0, PCM_SURF.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_5f_ready_round_derivation_surf(self, j):
        pcm = PCM_SURF
        dets = pcm.error_data[j]['detectors']
        if not dets:
            return
        from_pcm = int(max(pcm.time_round[c] for c in dets))
        coords = _coords_for_dem(_DEM_SURF)
        from_dem = 0
        for c in dets:
            coord = coords.get(c, [])
            if len(coord) > _T_COORD_INDEX:
                t = coord[_T_COORD_INDEX]
                t_eff = 0 if t == _T_LOGICAL_SENTINEL else _rank_for_coords(coords)[int(t)]
                from_dem = max(from_dem, t_eff)
        assert from_pcm == from_dem

    def test_5g_total_rounds_increases_with_r_end(self):
        """Larger r_end gives strictly more rounds."""
        assert PCM_LONG.total_rounds > PCM_UNDEC.total_rounds, (
            f"long (r_end=5) total_rounds={PCM_LONG.total_rounds} "
            f"should exceed default (r_end=0) total_rounds={PCM_UNDEC.total_rounds}"
        )

    def test_5h_dsurf15_has_more_detectors_per_round_than_dsurf7(self):
        """Larger surface distance gives more detectors in the busiest round."""
        def max_detectors_in_any_round(pcm):
            non_sentinel = pcm.time_round[pcm.time_round >= 0]
            if len(non_sentinel) == 0:
                return 0
            counts = np.bincount(non_sentinel)
            return int(counts.max())
        assert (
            max_detectors_in_any_round(PCM_DSURF15)
            > max_detectors_in_any_round(PCM_UNDEC)
        )
