"""
test_parity_matrix_construct.py - tests for the dense ParityCheckMatrices.

Fixtures built once: PCM_UNDEC / PCM_DEC (cultivation d3, undecomposed /
decomposed) and PCM_SURF (surface d5).  Layers: structural invariants of H,
L, error_data; the single-fault oracle (fault j alone at p=1 sampled through
stim must give H[:, j], L[:, j]); decompose-mode consistency; ldpc's
detector_error_model_to_check_matrices as a second oracle.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'protocols' / 'magic_state_cultivation' / 'upstream' / 'src'))

import numpy as np
import pytest
import stim
from hypothesis import given, settings, assume
import hypothesis.strategies as st

import cultiv
import gen
from parity_matrix_construct import ParityCheckMatrices


def _make_cultivation_dem(decompose: bool) -> stim.DetectorErrorModel:
    ideal = cultiv.make_end2end_cultivation_circuit(
        dcolor=3, dsurface=7, basis='Y',
        r_growing=3, r_end=0, inject_style='unitary',
    )
    noisy = gen.NoiseModel.uniform_depolarizing(1e-3).noisy_circuit_skipping_mpp_boundaries(ideal)
    return noisy.detector_error_model(
        decompose_errors=decompose,
        ignore_decomposition_failures=decompose,
        flatten_loops=True,
    )


def _make_surface_dem() -> stim.DetectorErrorModel:
    # Data depolarization only: every fault touches at most 2 detectors.
    circuit = stim.Circuit.generated(
        'surface_code:rotated_memory_z',
        rounds=5,
        distance=5,
        before_round_data_depolarization=0.001,
    )
    return circuit.detector_error_model(decompose_errors=False, flatten_loops=True)


_DEM_UNDEC =_make_cultivation_dem(decompose=False)
_DEM_DEC   = _make_cultivation_dem(decompose=True)
_DEM_SURF  = _make_surface_dem()

PCM_UNDEC = ParityCheckMatrices.from_DEM(_DEM_UNDEC, decompose=False)
PCM_DEC   = ParityCheckMatrices.from_DEM(_DEM_DEC,   decompose=True)
PCM_SURF  = ParityCheckMatrices.from_DEM(_DEM_SURF,  decompose=False)


def _single_fault_syndrome(
    pcm: ParityCheckMatrices,
    j: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample fault j alone at p=1 (built from error_data[j]) -> (syndrome, obs flips), uint8 full width."""
    ed = pcm.error_data[j]
    det_ids = sorted(ed['detectors'])
    obs_ids = [k for k in range(pcm.L.shape[0]) if pcm.L[k, j] == 1]

    parts = [f"D{d}" for d in det_ids] + [f"L{o}" for o in obs_ids]
    if parts:
        instruction = f"error(1.0) {' '.join(parts)}"
    else:
        # stim refuses error() without targets: nothing fires.
        n_det = pcm.H.shape[0]
        n_obs = pcm.L.shape[0]
        return np.zeros(n_det, dtype=np.uint8), np.zeros(n_obs, dtype=np.uint8)

    # Declare every detector so the sampler returns the full width.
    max_det = pcm.H.shape[0] - 1
    det_decl = "\n".join(f"detector D{d}" for d in range(max_det + 1))

    dem = stim.DetectorErrorModel(f"{instruction}\n{det_decl}")

    syndrome_2d, obs_2d, _ = dem.compile_sampler().sample(shots=1)
    syndrome = syndrome_2d[0].astype(np.uint8)
    obs_raw  = obs_2d[0].astype(np.uint8)

    # stim may return fewer observable columns than L has rows.
    n_obs_full = pcm.L.shape[0]
    obs = np.zeros(n_obs_full, dtype=np.uint8)
    obs[:len(obs_raw)] = obs_raw

    return syndrome, obs


def _coords_for_dem(dem: stim.DetectorErrorModel) -> dict:
    return dem.get_detector_coordinates()


class TestLayer1Structural:
    """Invariants of H, L, error_data and stats; no sampling."""

    @pytest.mark.parametrize("pcm,label", [
        (PCM_UNDEC, "undec"),
        (PCM_DEC,   "dec"),
        (PCM_SURF,  "surf"),
    ])
    def test_1a_H_L_are_binary(self, pcm, label):
        """H and L are binary."""
        assert set(np.unique(pcm.H)).issubset({0, 1}), \
            f"[{label}] H contains values outside {{0,1}}"
        assert set(np.unique(pcm.L)).issubset({0, 1}), \
            f"[{label}] L contains values outside {{0,1}}"

    @pytest.mark.parametrize("pcm,label", [
        (PCM_UNDEC, "undec"),
        (PCM_DEC,   "dec"),
        (PCM_SURF,  "surf"),
    ])
    def test_1b_shapes_match_stats(self, pcm, label):
        """Shapes of H, L, error_data match stats."""
        s = pcm.stats
        assert pcm.H.shape == (s['n_detectors'], s['n_faults']), \
            f"[{label}] H shape mismatch"
        assert pcm.L.shape == (s['n_observables'], s['n_faults']), \
            f"[{label}] L shape mismatch"
        assert len(pcm.error_data) == s['n_faults'], \
            f"[{label}] len(error_data) != n_faults"

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1c_detectors_match_H_column_undec(self, j):
        """error_data[j]['detectors'] == nonzero rows of H[:, j] (undec)."""
        pcm = PCM_UNDEC
        from_H    = frozenset(int(i) for i in np.where(pcm.H[:, j])[0])
        from_meta = pcm.error_data[j]['detectors']
        assert from_H == from_meta, \
            f"j={j}: H col detectors {from_H} != error_data detectors {from_meta}"

    @given(st.integers(0, PCM_DEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1c_detectors_match_H_column_dec(self, j):
        """Same for the decomposed PCM."""
        pcm = PCM_DEC
        from_H    = frozenset(int(i) for i in np.where(pcm.H[:, j])[0])
        from_meta = pcm.error_data[j]['detectors']
        assert from_H == from_meta, \
            f"j={j}: H col detectors {from_H} != error_data detectors {from_meta}"

    @given(st.integers(0, PCM_SURF.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1c_detectors_match_H_column_surf(self, j):
        """Same for the surface code PCM."""
        pcm = PCM_SURF
        from_H    = frozenset(int(i) for i in np.where(pcm.H[:, j])[0])
        from_meta = pcm.error_data[j]['detectors']
        assert from_H == from_meta, \
            f"j={j}: H col detectors {from_H} != error_data detectors {from_meta}"

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1d_is_boundary_consistency(self, j):
        """is_boundary iff len(detectors) <= 1."""
        ed = PCM_UNDEC.error_data[j]
        if ed['is_boundary']:
            assert len(ed['detectors']) <= 1, \
                f"j={j}: is_boundary=True but len(detectors)={len(ed['detectors'])}"
        else:
            assert len(ed['detectors']) > 1, \
                f"j={j}: is_boundary=False but len(detectors)={len(ed['detectors'])}"

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=200)
    def test_1e_is_timelike_consistency(self, j):
        """is_timelike false for boundary faults, else iff the detectors span more than one t."""
        ed   = PCM_UNDEC.error_data[j]
        coords = _coords_for_dem(_DEM_UNDEC)

        if ed['is_boundary']:
            assert not ed['is_timelike'], \
                f"j={j}: boundary fault has is_timelike=True"
            return

        t_vals = set()
        for det_id in ed['detectors']:
            c = coords.get(det_id, [])
            if len(c) > 2:
                t_vals.add(c[2])

        expected_timelike = len(t_vals) > 1
        assert ed['is_timelike'] == expected_timelike, (
            f"j={j}: is_timelike={ed['is_timelike']} but "
            f"t_vals={t_vals} => expected {expected_timelike}"
        )


class TestLayer2SingleFaultOracle:
    """Fault j alone at p=1, sampled by stim, must reproduce H[:, j] and L[:, j]."""

    @given(st.integers(0, PCM_UNDEC.stats['n_faults'] - 1))
    @settings(max_examples=300)
    def test_2_single_fault_oracle_undec(self, j):
        """Undecomposed cultivation PCM."""
        pcm = PCM_UNDEC
        syndrome, obs = _single_fault_syndrome(pcm, j)

        assert np.array_equal(syndrome, pcm.H[:, j]), (
            f"j={j}: syndrome mismatch\n"
            f"  from stim : {np.where(syndrome)[0].tolist()}\n"
            f"  from H col: {np.where(pcm.H[:, j])[0].tolist()}"
        )
        assert np.array_equal(obs, pcm.L[:, j]), (
            f"j={j}: observable mismatch\n"
            f"  from stim : {np.where(obs)[0].tolist()}\n"
            f"  from L col: {np.where(pcm.L[:, j])[0].tolist()}"
        )

    @given(st.integers(0, PCM_DEC.stats['n_faults'] - 1))
    @settings(max_examples=300)
    def test_2_single_fault_oracle_dec(self, j):
        """Decomposed cultivation PCM."""
        pcm = PCM_DEC
        syndrome, obs = _single_fault_syndrome(pcm, j)

        assert np.array_equal(syndrome, pcm.H[:, j]), (
            f"j={j}: syndrome mismatch (decomposed)\n"
            f"  from stim : {np.where(syndrome)[0].tolist()}\n"
            f"  from H col: {np.where(pcm.H[:, j])[0].tolist()}"
        )
        assert np.array_equal(obs, pcm.L[:, j]), (
            f"j={j}: observable mismatch (decomposed)\n"
            f"  from stim : {np.where(obs)[0].tolist()}\n"
            f"  from L col: {np.where(pcm.L[:, j])[0].tolist()}"
        )

    @given(st.integers(0, PCM_SURF.stats['n_faults'] - 1))
    @settings(max_examples=300)
    def test_2_single_fault_oracle_surf(self, j):
        """Surface code PCM."""
        pcm = PCM_SURF
        syndrome, obs = _single_fault_syndrome(pcm, j)

        assert np.array_equal(syndrome, pcm.H[:, j]), (
            f"j={j}: syndrome mismatch (surface code)\n"
            f"  from stim : {np.where(syndrome)[0].tolist()}\n"
            f"  from H col: {np.where(pcm.H[:, j])[0].tolist()}"
        )
        assert np.array_equal(obs, pcm.L[:, j]), (
            f"j={j}: observable mismatch (surface code)\n"
            f"  from stim : {np.where(obs)[0].tolist()}\n"
            f"  from L col: {np.where(pcm.L[:, j])[0].tolist()}"
        )


class TestLayer3DecomposeConsistency:
    """decompose=False vs decompose=True from the same circuit."""

    def test_3a_same_n_detectors_and_observables(self):
        """Both modes agree on n_detectors and n_observables."""
        assert PCM_UNDEC.stats['n_detectors']  == PCM_DEC.stats['n_detectors']
        assert PCM_UNDEC.stats['n_observables'] == PCM_DEC.stats['n_observables']
        assert PCM_UNDEC.H.shape[0] == PCM_DEC.H.shape[0]
        assert PCM_UNDEC.L.shape[0] == PCM_DEC.L.shape[0]

    def test_3b_decomposed_has_more_or_equal_fault_columns(self):
        """n_faults_dec >= n_faults_undec."""
        assert PCM_DEC.stats['n_faults'] >= PCM_UNDEC.stats['n_faults'], (
            f"decomposed has fewer faults: "
            f"{PCM_DEC.stats['n_faults']} < {PCM_UNDEC.stats['n_faults']}"
        )

    def test_3c_decomposed_mostly_small_edges(self):
        """Decomposition leaves fewer faults with more than 2 detectors."""
        def large_edge_count(pcm):
            return sum(
                1 for ed in pcm.error_data if len(ed['detectors']) > 2
            )

        n_large_undec = large_edge_count(PCM_UNDEC)
        n_large_dec   = large_edge_count(PCM_DEC)
        assert n_large_dec < n_large_undec, (
            f"Decomposed has more large edges than undecomposed: "
            f"{n_large_dec} vs {n_large_undec}"
        )

    def test_3d_surface_code_oracle_spot_check(self):
        """Single-fault oracle on 10 evenly spaced surface code faults."""
        pcm = PCM_SURF
        n = pcm.stats['n_faults']
        indices =[int(i * n / 10) for i in range(10)]
        for j in indices:
            syndrome, obs = _single_fault_syndrome(pcm, j)
            assert np.array_equal(syndrome, pcm.H[:, j]), \
                f"Surface code j={j}: syndrome mismatch"
            assert np.array_equal(obs, pcm.L[:, j]), \
                f"Surface code j={j}: observable mismatch"


# Layer 4: ldpc as a second oracle.  ldpc merges instructions with the same
# detector set (XOR rule on the probabilities) and orders columns by first
# sight; both sides are reduced to {(dets, obs): merged prob} before comparing.

try:
    from ldpc.ckt_noise import detector_error_model_to_check_matrices as _ldpc_dem_to_matrices
    _LDPC_AVAILABLE = True
except ImportError:
    _LDPC_AVAILABLE = False


def _xor_prob(p_old: float, p_new: float) -> float:
    """XOR-combination of two independent error probabilities."""
    return p_old * (1 - p_new) + p_new * (1 - p_old)


def _pcm_to_canonical(
    pcm: ParityCheckMatrices,
) -> dict[tuple[frozenset, frozenset], float]:
    """{(dets, obs): prob} with same-key columns merged by the XOR rule."""
    canonical: dict[tuple[frozenset, frozenset], float] = {}
    for j in range(pcm.stats['n_faults']):
        det_key = frozenset(int(i) for i in np.where(pcm.H[:, j])[0])
        obs_key = frozenset(int(k) for k in np.where(pcm.L[:, j])[0])
        key = (det_key, obs_key)
        p = float(pcm.error_data[j]['prob'])
        if key in canonical:
            canonical[key] = _xor_prob(canonical[key], p)
        else:
            canonical[key] = p
    return canonical


def _ldpc_to_canonical(
    ldpc_mat,  # DemMatrices from ldpc
) -> dict[tuple[frozenset, frozenset], float]:
    """Same canonical dict from an ldpc DemMatrices (already deduplicated)."""
    H = ldpc_mat.check_matrix.toarray()
    L = ldpc_mat.observables_matrix.toarray()
    priors = ldpc_mat.priors

    canonical: dict[tuple[frozenset, frozenset], float] = {}
    for j in range(H.shape[1]):
        det_key = frozenset(int(i) for i in np.where(H[:, j])[0])
        obs_key = frozenset(int(k) for k in np.where(L[:, j])[0])
        key = (det_key, obs_key)
        canonical[key] = float(priors[j])
    return canonical


@pytest.mark.skipif(not _LDPC_AVAILABLE, reason="ldpc package not installed")
class TestLayer4LdpcOracle:
    """ParityCheckMatrices vs ldpc, both in canonical form."""

    def test_4a_surf_structural_match(self):
        """Surface code: same set of (dets, obs) patterns."""
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_SURF, allow_undecomposed_hyperedges=True)
        our  = _pcm_to_canonical(PCM_SURF)
        ldpc = _ldpc_to_canonical(ldpc_mat)

        our_keys  = set(our.keys())
        ldpc_keys = set(ldpc.keys())
        only_ours = our_keys - ldpc_keys
        only_ldpc = ldpc_keys - our_keys

        assert our_keys == ldpc_keys, (
            f"Surface code fault-pattern mismatch:\n"
            f"  {len(only_ours)} patterns in ours but not ldpc: "
            f"{list(only_ours)[:5]}{'...' if len(only_ours) > 5 else ''}\n"
            f"  {len(only_ldpc)} patterns in ldpc but not ours: "
            f"{list(only_ldpc)[:5]}{'...' if len(only_ldpc) > 5 else ''}"
        )

    def test_4b_surf_priors_match(self):
        """Surface code: merged probabilities agree within 1e-12."""
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_SURF, allow_undecomposed_hyperedges=True)
        our  = _pcm_to_canonical(PCM_SURF)
        ldpc = _ldpc_to_canonical(ldpc_mat)

        mismatches = []
        for key, p_ldpc in ldpc.items():
            p_ours = our.get(key)
            if p_ours is None:
                mismatches.append(f"  key {key}: missing from ours")
            elif abs(p_ours - p_ldpc) >= 1e-12:
                mismatches.append(
                    f"  key (dets={set(key[0])}, obs={set(key[1])}): "
                    f"ours={p_ours:.6e}, ldpc={p_ldpc:.6e}, "
                    f"diff={abs(p_ours - p_ldpc):.2e}"
                )
        assert not mismatches, (
            f"Prior mismatches for surface code ({len(mismatches)} faults):\n"
            + "\n".join(mismatches[:10])
            + ("\n  ..." if len(mismatches) > 10 else "")
        )

    def test_4c_cultivation_undec_structural_match(self):
        """Cultivation undecomposed: same set of patterns (hyperedges allowed)."""
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_UNDEC, allow_undecomposed_hyperedges=True)
        our  = _pcm_to_canonical(PCM_UNDEC)
        ldpc = _ldpc_to_canonical(ldpc_mat)

        our_keys  = set(our.keys())
        ldpc_keys = set(ldpc.keys())
        only_ours = our_keys - ldpc_keys
        only_ldpc = ldpc_keys - our_keys

        assert our_keys == ldpc_keys, (
            f"Cultivation (undec) fault-pattern mismatch:\n"
            f"  {len(only_ours)} patterns only in ours\n"
            f"  {len(only_ldpc)} patterns only in ldpc"
        )

    def test_4d_cultivation_undec_priors_match(self):
        """Cultivation undecomposed: merged probabilities agree."""
        ldpc_mat = _ldpc_dem_to_matrices(_DEM_UNDEC, allow_undecomposed_hyperedges=True)
        our  = _pcm_to_canonical(PCM_UNDEC)
        ldpc = _ldpc_to_canonical(ldpc_mat)

        mismatches = []
        for key, p_ldpc in ldpc.items():
            p_ours = our.get(key)
            if p_ours is None:
                mismatches.append(
                    f"  dets={set(key[0])}, obs={set(key[1])}: missing from ours"
                )
            elif abs(p_ours - p_ldpc) >= 1e-12:
                mismatches.append(
                    f"  dets={set(key[0])}, obs={set(key[1])}: "
                    f"ours={p_ours:.6e}, ldpc={p_ldpc:.6e}"
                )
        assert not mismatches, (
            f"Prior mismatches for cultivation undec ({len(mismatches)} faults):\n"
            + "\n".join(mismatches[:10])
            + ("\n  ..." if len(mismatches) > 10 else "")
        )
