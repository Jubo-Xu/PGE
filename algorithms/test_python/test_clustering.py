"""
test_clustering.py - tests for the dense reference Clustering (clustering.py).

Unit tests of the seeding / add-fault / grow / merge steps on hand-built
Tanner graphs, exhaustive runs over every syndrome of small repetition and
ring codes, Dijkstra ordering, edge cases, and a d=3 surface code DEM.
_check_invariants asserts the structural invariants of a finished run
(valid clusters, disjoint memberships, rref.s == syndrome, null vectors in
the kernel).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import math
import numpy as np
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st
import stim

from clustering import Clustering, ClusterState
from parity_matrix_construct import ParityCheckMatrices


def _rep_pcm_arrays(n: int, p: float = 0.1):
    """Repetition code (n bits, n-1 checks) -> (H, probs)."""
    H = np.zeros((n - 1, n), dtype=np.uint8)
    for i in range(n - 1):
        H[i, i] = H[i, i + 1] = 1
    probs = [p] * n
    return H, probs


def _ring_pcm_arrays(n: int, p: float = 0.1):
    """Ring code (n bits, n checks) -> (H, probs)."""
    H = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        H[i, i] = H[i, (i + 1) % n] = 1
    probs = [p] * n
    return H, probs


class _PCM:
    """Minimal ParityCheckMatrices stand-in."""
    def __init__(self, H: np.ndarray, probs: list):
        self.H = H.astype(np.uint8)
        self.error_data = [
            {'detectors': frozenset(int(i) for i in np.where(H[:, j])[0]),
             'prob': float(probs[j])}
            for j in range(H.shape[1])
        ]

    @classmethod
    def rep(cls, n: int, p: float = 0.1):
        H, probs = _rep_pcm_arrays(n, p)
        return cls(H, probs)

    @classmethod
    def ring(cls, n: int, p: float = 0.1):
        H, probs = _ring_pcm_arrays(n, p)
        return cls(H, probs)


def _syndrome_from_faults(H: np.ndarray, fired: list[int]) -> np.ndarray:
    s = np.zeros(H.shape[0], dtype=np.uint8)
    for j in fired:
        s ^= H[:, j]
    return s


def _check_invariants(clustering: Clustering, syndrome: np.ndarray):
    """Assert the structural invariants of a finished Clustering."""
    pcm     = clustering.pcm
    n_det   = pcm.H.shape[0]
    n_fault = pcm.H.shape[1]
    active  = clustering.active_clusters

    for cl in active:
        assert cl.valid, f"Cluster {cl.cluster_id} not valid"

    seen_checks: dict[int, ClusterState] = {}
    seen_faults: dict[int, ClusterState] = {}
    for cl in active:
        for c in cl.check_nodes:
            assert c not in seen_checks, f"Check {c} in multiple active clusters"
            seen_checks[c] = cl
        for j in cl.fault_nodes:
            assert j not in seen_faults, f"Fault {j} in multiple active clusters"
            seen_faults[j] = cl

    for i in range(n_det):
        if syndrome[i]:
            owners = [cl for cl in active if i in cl.enclosed_syndromes]
            assert len(owners) == 1, \
                f"Non-trivial detector {i} in {len(owners)} enclosed_syndromes"

    for cl in active:
        for c, local in cl.pcm_check_idx_to_cluster_check_idx.items():
            assert cl.cluster_check_idx_to_pcm_check_idx[local] == c, \
                f"Inverse map mismatch at check {c}"

    for cl in active:
        for c_global, c_local in cl.pcm_check_idx_to_cluster_check_idx.items():
            assert cl.rref.s[c_local] == syndrome[c_global], \
                f"rref.s mismatch at check {c_global} in cluster {cl.cluster_id}"

    for cl in active:
        n_c = cl.rref.n_checks
        n_b = cl.rref.n_bits
        if n_c == 0 or n_b == 0:
            continue
        H_cl = np.zeros((n_c, n_b), dtype=np.uint8)
        for j_local, j_global in enumerate(cl.cluster_fault_idx_to_pcm_fault_idx):
            for c_global in pcm.error_data[j_global]['detectors']:
                if c_global in cl.pcm_check_idx_to_cluster_check_idx:
                    c_local = cl.pcm_check_idx_to_cluster_check_idx[c_global]
                    H_cl[c_local, j_local] = 1
        for z in cl.rref.Z:
            assert np.all(H_cl @ z % 2 == 0), \
                f"Null-space vector not in kernel for cluster {cl.cluster_id}"


class TestInitEachCluster:

    def test_check_nodes_and_enclosed_syndromes(self):
        """Seed check is in check_nodes, boundary_check_nodes, enclosed_syndromes."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[2] = 1
        c.clusters_initialization(syndrome)

        assert len(c.clusters) == 1
        cl = c.clusters[0]
        assert cl.cluster_id == 2
        assert cl.active
        assert not cl.valid
        assert 2 in cl.check_nodes
        assert 2 in cl.boundary_check_nodes
        assert 2 in cl.enclosed_syndromes

    def test_global_check_membership_set(self):
        """global_check_membership[seed] points to the new cluster."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[1] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]
        assert c.global_check_membership[1] is cl

    def test_heap_contains_adjacent_faults(self):
        """Seed at check 2 of a rep code: heap holds faults 2 and 3."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[2] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]
        heap_faults = {j for _, j in cl.heap}
        assert heap_faults == {2, 3}

    def test_rref_empty_at_init(self):
        """RREF empty at init: the seed enters with its first fault."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[0] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]
        assert cl.rref.n_checks == 0
        assert cl.rref.n_bits == 0
        assert cl.pcm_check_idx_to_cluster_check_idx == {}

    def test_multiple_seeds_independent(self):
        """Two fired detectors give two clusters."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[0] = syndrome[3] = 1
        c.clusters_initialization(syndrome)
        assert len(c.clusters) == 2
        ids = {cl.cluster_id for cl in c.clusters}
        assert ids == {0, 3}
        assert c.global_check_membership[0] is c.clusters[0]
        assert c.global_check_membership[3] is c.clusters[1]


class TestAddFault:

    def test_fault_registered_in_fault_nodes(self):
        """j lands in cl.fault_nodes and global_fault_membership."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[2] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]

        c._add_fault(cl, 2, c.weights[2])

        assert 2 in cl.fault_nodes
        assert c.global_fault_membership[2] is cl
        assert cl.cluster_fault_idx_to_pcm_fault_idx[0] == 2

    def test_seed_enters_rref_on_first_fault(self):
        """The first fault touching the seed brings both its checks into the RREF."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[2] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]

        assert cl.rref.n_checks == 0
        c._add_fault(cl, 2, c.weights[2])  # fault 2 touches checks 1 and 2
        assert cl.rref.n_checks == 2
        assert 2 in cl.pcm_check_idx_to_cluster_check_idx
        assert 1 in cl.pcm_check_idx_to_cluster_check_idx

    def test_unclaimed_check_taken(self):
        """An unclaimed check of the fault enters check_nodes and global_check_membership."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[2] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]

        assert c.global_check_membership[1] is None
        c._add_fault(cl, 2, c.weights[2])
        assert 1 in cl.check_nodes
        assert c.global_check_membership[1] is cl

    def test_rref_syndrome_set_correctly(self):
        """rref.s at the new check rows equals the global syndrome."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[2] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]

        c._add_fault(cl, 2, c.weights[2])

        local_1 = cl.pcm_check_idx_to_cluster_check_idx[1]
        local_2 = cl.pcm_check_idx_to_cluster_check_idx[2]
        assert cl.rref.s[local_1] == syndrome[1]
        assert cl.rref.s[local_2] == syndrome[2]

    def test_new_candidates_pushed_to_heap(self):
        """Absorbing a fault pushes the faults of its new checks."""
        pcm = _PCM.rep(6)
        c = Clustering(pcm)
        syndrome = np.zeros(5, dtype=np.uint8)
        syndrome[2] = 1
        c.clusters_initialization(syndrome)
        cl = c.clusters[0]

        initial_heap_faults = {j for _, j in cl.heap}
        assert initial_heap_faults == {2, 3}

        c._add_fault(cl, 2, c.weights[2])
        heap_faults = {j for _, j in cl.heap}
        assert 1 in heap_faults


class TestGrowOneStep:

    def test_minimum_weight_fault_chosen(self):
        """Of two faults at the seed the lower weight (p=0.4 over p=0.1) is taken first."""
        H = np.zeros((3, 2), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1   # f0: check0-check1, p=0.4
        H[0, 1] = H[2, 1] = 1   # f1: check0-check2, p=0.1
        pcm = _PCM(H, [0.4, 0.1])
        c = Clustering(pcm)
        syndrome = np.array([1, 1, 0], dtype=np.uint8)
        c.clusters_initialization(syndrome)

        cl0 = next(cl for cl in c.clusters if cl.cluster_id == 0)
        c._grow_one_step(cl0)

        assert 0 in cl0.fault_nodes

    def test_free_fault_absorbed(self):
        """A fault without collision is absorbed."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        syndrome[0] = syndrome[3] = 1
        c.clusters_initialization(syndrome)

        cl = next(cl for cl in c.clusters if cl.cluster_id == 0)
        c._grow_one_step(cl)
        assert len(cl.fault_nodes) == 1

    def test_collision_triggers_merge(self):
        """One fault touching both seeds merges them."""
        H = np.zeros((2, 1), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1
        pcm = _PCM(H, [0.3])
        c = Clustering(pcm)
        syndrome = np.array([1, 1], dtype=np.uint8)
        c.run(syndrome)

        active = c.active_clusters
        assert len(active) == 1
        assert 0 in active[0].fault_nodes

    def test_stale_entry_skipped(self):
        """Stale heap entries left by a merge are skipped."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.array([1, 0, 0, 1], dtype=np.uint8)
        c.run(syndrome)
        _check_invariants(c, syndrome)


class TestMerge:

    def test_larger_survives(self):
        """Chain with seeds at both ends: one survivor, one absorbed cluster."""
        H = np.zeros((4, 3), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1
        H[1, 1] = H[2, 1] = 1
        H[2, 2] = H[3, 2] = 1
        pcm = _PCM(H, [0.4, 0.4, 0.4])
        c = Clustering(pcm)
        syndrome = np.array([1, 0, 0, 1], dtype=np.uint8)
        c.run(syndrome)

        active = c.active_clusters
        assert len(active) == 1
        inactive = [cl for cl in c.clusters if not cl.active]
        assert len(inactive) == 1

    def test_unified_check_map_complete(self):
        """The survivor's check_nodes covers every check of its faults."""
        H = np.zeros((4, 3), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1
        H[1, 1] = H[2, 1] = 1
        H[2, 2] = H[3, 2] = 1
        pcm = _PCM(H, [0.4, 0.4, 0.4])
        c = Clustering(pcm)
        syndrome = np.array([1, 0, 0, 1], dtype=np.uint8)
        c.run(syndrome)

        cl = c.active_clusters[0]
        for j in cl.fault_nodes:
            for check in pcm.error_data[j]['detectors']:
                assert check in cl.check_nodes

    def test_connecting_j_in_fault_nodes(self):
        """The connecting fault is in the survivor."""
        H = np.zeros((2, 1), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1
        pcm = _PCM(H, [0.3])
        c = Clustering(pcm)
        syndrome = np.array([1, 1], dtype=np.uint8)
        c.run(syndrome)
        assert 0 in c.active_clusters[0].fault_nodes

    def test_three_way_merge(self):
        """Three seeds on one 3-body hyperedge become one cluster."""
        H = np.zeros((3, 1), dtype=np.uint8)
        H[0, 0] = H[1, 0] = H[2, 0] = 1
        pcm = _PCM(H, [0.1])
        c = Clustering(pcm)
        syndrome = np.array([1, 1, 1], dtype=np.uint8)
        c.run(syndrome)
        active = c.active_clusters
        assert len(active) == 1
        assert 0 in active[0].fault_nodes

    def test_connecting_fault_with_unclaimed_check(self):
        """The connecting fault brings an unclaimed check (new RREF row at merge)."""
        H = np.zeros((3, 2), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1           # f0: det0-det1, high prob
        H[0, 1] = H[2, 1] = H[1, 1] = 1  # f1: det0-det2-det1, lower prob
        pcm = _PCM(H, [0.45, 0.1])
        c = Clustering(pcm)
        syndrome = _syndrome_from_faults(H, [1])  # [1,1,1]
        c.run(syndrome)
        _check_invariants(c, syndrome)

    def test_heap_union_allows_further_growth(self):
        """Chain of 4 faults, seeds at both ends: the survivor finishes from the absorbed heap."""
        H = np.zeros((5, 4), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1
        H[1, 1] = H[2, 1] = 1
        H[2, 2] = H[3, 2] = 1
        H[3, 3] = H[4, 3] = 1
        pcm = _PCM(H, [0.4, 0.4, 0.4, 0.4])
        c = Clustering(pcm)
        syndrome = np.array([1, 0, 0, 0, 1], dtype=np.uint8)
        c.run(syndrome)
        _check_invariants(c, syndrome)
        assert len(c.active_clusters) == 1


class TestExhaustive:

    @pytest.mark.parametrize("n", range(3, 9))
    def test_rep_code_all_syndromes(self, n):
        """Repetition code: every one of the 2^(n-1) syndromes."""
        H, probs = _rep_pcm_arrays(n)
        pcm = _PCM(H, probs)
        c = Clustering(pcm)
        m = n - 1   # number of checks

        for bits in range(2 ** m):
            syndrome = np.array([(bits >> i) & 1 for i in range(m)], dtype=np.uint8)
            c.run(syndrome)
            _check_invariants(c, syndrome)

    @pytest.mark.parametrize("n", range(3, 9))
    def test_ring_code_achievable_syndromes(self, n):
        """Ring code: the syndrome of every fault subset."""
        H, probs = _ring_pcm_arrays(n)
        pcm = _PCM(H, probs)
        c = Clustering(pcm)

        for fault_mask in range(2 ** n):
            fired = [j for j in range(n) if (fault_mask >> j) & 1]
            syndrome = _syndrome_from_faults(H, fired)
            c.run(syndrome)
            _check_invariants(c, syndrome)


class TestDijkstraOrdering:

    def test_cheaper_direct_path_wins(self):
        """Two parallel faults det0-det1: the p=0.4 one is absorbed before p=0.05."""
        H = np.zeros((2, 2), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1   # f0 high prob
        H[0, 1] = H[1, 1] = 1   # f1 low prob
        pcm = _PCM(H, [0.4, 0.05])
        c = Clustering(pcm)
        syndrome = np.array([1, 1], dtype=np.uint8)
        c.clusters_initialization(syndrome)

        cl = next(cl for cl in c.clusters if cl.cluster_id == 0)
        c._grow_one_step(cl)
        assert 0 in cl.fault_nodes

    def test_virtual_weight_accumulation(self):
        """Direct p=0.4 fault det0-det2 beats the two-hop p=0.01 path."""
        H = np.zeros((3, 3), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1   # f0: det0-det1, p=0.01
        H[1, 1] = H[2, 1] = 1   # f1: det1-det2, p=0.01
        H[0, 2] = H[2, 2] = 1   # f2: det0-det2, p=0.4
        pcm = _PCM(H, [0.01, 0.01, 0.4])
        c = Clustering(pcm)
        syndrome = np.array([1, 0, 1], dtype=np.uint8)
        c.run(syndrome)
        _check_invariants(c, syndrome)
        active = c.active_clusters
        assert len(active) == 1
        assert 2 in active[0].fault_nodes


class TestEdgeCases:

    def test_empty_syndrome(self):
        """No fired detector, no cluster."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)
        syndrome = np.zeros(4, dtype=np.uint8)
        c.run(syndrome)
        assert c.clusters == []
        assert c.active_clusters == []

    def test_single_boundary_fault(self):
        """A boundary fault alone satisfies syndrome [1]."""
        H = np.zeros((1, 1), dtype=np.uint8)
        H[0, 0] = 1
        pcm = _PCM(H, [0.3])
        c = Clustering(pcm)
        syndrome = np.array([1], dtype=np.uint8)
        c.run(syndrome)
        _check_invariants(c, syndrome)
        assert len(c.active_clusters) == 1

    def test_redundant_faults_null_space_when_forced(self):
        """Two parallel faults: the cluster stops after the first, no null vector."""
        H = np.zeros((2, 2), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1
        H[0, 1] = H[1, 1] = 1
        pcm = _PCM(H, [0.3, 0.2])
        c = Clustering(pcm)
        syndrome = np.array([1, 1], dtype=np.uint8)
        c.run(syndrome)
        _check_invariants(c, syndrome)
        active = c.active_clusters
        assert len(active) == 1
        assert active[0].rref.n_bits == 1
        assert len(active[0].rref.Z) == 0

    def test_null_space_in_ring_code(self):
        """Ring of 4, opposite faults fired: the merged cluster closes a cycle."""
        H, probs = _ring_pcm_arrays(4)
        pcm = _PCM(H, probs)
        c = Clustering(pcm)
        syndrome = _syndrome_from_faults(H, [0, 2])  # [1,0,1,0]
        c.run(syndrome)
        _check_invariants(c, syndrome)
        active = c.active_clusters
        assert len(active) == 1
        assert active[0].rref.n_bits >= 2
        for z in active[0].rref.Z:
            assert len(z) == active[0].rref.n_bits

    def test_independent_components_no_merge(self):
        """Two disconnected components stay two clusters."""
        H = np.zeros((4, 2), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1   # component A
        H[2, 1] = H[3, 1] = 1   # component B
        pcm = _PCM(H, [0.3, 0.3])
        c = Clustering(pcm)
        syndrome = np.array([1, 1, 1, 1], dtype=np.uint8)
        c.run(syndrome)
        _check_invariants(c, syndrome)
        assert len(c.active_clusters) == 2

    def test_run_resets_state_between_calls(self):
        """A second run() does not see the first run's state."""
        pcm = _PCM.rep(5)
        c = Clustering(pcm)

        s1 = np.array([1, 0, 0, 1], dtype=np.uint8)
        c.run(s1)
        n_active_1 = len(c.active_clusters)
        _check_invariants(c, s1)

        s2 = np.array([1, 1, 0, 0], dtype=np.uint8)
        c.run(s2)
        _check_invariants(c, s2)
        for cl in c.active_clusters:
            for j in cl.fault_nodes:
                assert c.global_fault_membership[j] is cl

    def test_large_chain(self):
        """Chain of 20 with seeds at both ends merges into one cluster."""
        n = 20
        H = np.zeros((n, n - 1), dtype=np.uint8)
        for j in range(n - 1):
            H[j, j] = H[j + 1, j] = 1
        pcm = _PCM(H, [0.1] * (n - 1))
        c = Clustering(pcm)
        syndrome = np.zeros(n, dtype=np.uint8)
        syndrome[0] = syndrome[n - 1] = 1
        c.run(syndrome)
        _check_invariants(c, syndrome)
        assert len(c.active_clusters) == 1

    def test_connecting_fault_pushes_unseen_candidate(self):
        """The connecting fault's unclaimed check pushes a never-seen candidate (f4); all 5 faults end absorbed."""
        H = np.zeros((6, 5), dtype=np.uint8)
        H[0, 0] = H[1, 0] = 1           # f0: det0-det1 (expensive)
        H[0, 1] = H[2, 1] = 1           # f1: det0-det2 (cheap)
        H[1, 2] = H[3, 2] = 1           # f2: det1-det3 (cheap)
        H[2, 3] = H[3, 3] = H[4, 3] = 1 # f3: det2-det3-det4 (connecting)
        H[4, 4] = H[5, 4] = 1           # f4: det4-det5 (unseen until the merge)
        probs = [0.01, 0.4, 0.4, 0.2, 0.1]
        pcm = _PCM(H, probs)
        c = Clustering(pcm)
        syndrome = _syndrome_from_faults(H, [0])
        assert list(syndrome) == [1, 1, 0, 0, 0, 0]
        c.run(syndrome)
        _check_invariants(c, syndrome)
        active = c.active_clusters
        assert len(active) == 1
        assert active[0].fault_nodes == {0, 1, 2, 3, 4}

    def test_star_graph(self):
        """Star of 4 spokes, all fired: the four leaf seeds merge through the hub."""
        n_spokes = 4
        H = np.zeros((n_spokes + 1, n_spokes), dtype=np.uint8)
        for j in range(n_spokes):
            H[0, j] = H[j + 1, j] = 1
        pcm = _PCM(H, [0.2] * n_spokes)
        c = Clustering(pcm)
        syndrome = _syndrome_from_faults(H, list(range(n_spokes)))
        assert syndrome[0] == 0 and all(syndrome[1:] == 1)
        c.run(syndrome)
        _check_invariants(c, syndrome)
        assert len(c.active_clusters) == 1


def _surface_code_pcm(distance: int = 3, rounds: int = 1, p: float = 0.01) -> ParityCheckMatrices:
    """ParityCheckMatrices of stim's rotated memory-Z circuit (flattened DEM)."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
    )
    dem = circuit.detector_error_model(flatten_loops=True)
    return ParityCheckMatrices.from_DEM(dem, decompose=False)


def _surface_syndrome_from_faults(pcm: ParityCheckMatrices, fired: list[int]) -> np.ndarray:
    """H @ e mod 2 for the fired faults."""
    s = np.zeros(pcm.H.shape[0], dtype=np.uint8)
    for j in fired:
        s ^= pcm.H[:, j]
    return s


class TestSurfaceCode:
    """d=3 rotated surface code, 1 round (8 detectors); syndromes from fired fault subsets."""

    @pytest.fixture(scope="class")
    def pcm(self):
        return _surface_code_pcm(distance=3, rounds=1, p=0.01)

    def test_pcm_shape(self, pcm):
        """8 detectors, some faults, positive probabilities."""
        assert pcm.H.shape[0] == 8
        assert pcm.H.shape[1] > 0
        assert all(ed['prob'] > 0 for ed in pcm.error_data)

    def test_empty_syndrome(self, pcm):
        """Zero syndrome gives no clusters."""
        c = Clustering(pcm)
        syndrome = np.zeros(pcm.H.shape[0], dtype=np.uint8)
        c.run(syndrome)
        assert c.clusters == []
        assert c.active_clusters == []

    def test_single_fault_each(self, pcm):
        """Every single fault: invariants hold, clusters iff the syndrome is non-empty."""
        H = pcm.H
        n_fault = H.shape[1]
        c = Clustering(pcm)
        for j in range(n_fault):
            syndrome = _surface_syndrome_from_faults(pcm, [j])
            c.run(syndrome)
            _check_invariants(c, syndrome)
            n_nontrivial = int(syndrome.sum())
            if n_nontrivial == 0:
                assert c.active_clusters == []
            else:
                assert len(c.active_clusters) >= 1

    def test_two_fault_combinations(self, pcm):
        """Every pair of faults."""
        H = pcm.H
        n_fault = H.shape[1]
        c = Clustering(pcm)
        for j0 in range(n_fault):
            for j1 in range(j0 + 1, n_fault):
                syndrome = _surface_syndrome_from_faults(pcm, [j0, j1])
                c.run(syndrome)
                _check_invariants(c, syndrome)

    def test_random_fault_subsets(self, pcm):
        """A few fixed subsets (empty, single, all, halves); the random sweep is the module-level test."""
        n_fault = pcm.H.shape[1]
        c = Clustering(pcm)
        subsets = [
            [],
            [0],
            list(range(n_fault)),
            list(range(n_fault // 2)),
            list(range(n_fault // 2, n_fault)),
        ]
        for fired in subsets:
            syndrome = _surface_syndrome_from_faults(pcm, fired)
            c.run(syndrome)
            _check_invariants(c, syndrome)


@given(st.data())
@settings(max_examples=200, deadline=None)
def test_surface_code_random_fault_subsets(data):
    """Random fault subsets of the d=3 surface code: invariants hold."""
    pcm = _surface_code_pcm(distance=3, rounds=1, p=0.01)
    n_fault = pcm.H.shape[1]
    fired = data.draw(
        st.lists(st.integers(0, n_fault - 1), min_size=0, max_size=n_fault, unique=True)
    )
    syndrome = _surface_syndrome_from_faults(pcm, fired)
    c = Clustering(pcm)
    c.run(syndrome)
    _check_invariants(c, syndrome)
