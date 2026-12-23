"""
clustering.py - Tanner-graph clustering for gap estimation (dense reference).

One cluster per non-trivial detector; each grows by Dijkstra virtual weight
(path cost from its seed) and merges with the clusters a chosen fault touches,
that fault being the single connecting edge of IncrementalRREF.merge.  Growth
stops when every cluster is valid (syndrome in image(H_cluster)); rref.Z then
holds the null-space basis used by prior_gap_estimation.  Clustering follows
LSD with virtual weights instead of BP LLRs and an incremental RREF instead
of PLU.  Invariant: clusters have disjoint check and fault sets at every
merge (a fault touching another cluster's check is never added, it merges).
"""

from __future__ import annotations

import heapq
from typing import Optional

import numpy as np

from incremental_rref import IncrementalRREF
from parity_matrix_construct import ParityCheckMatrices


# ---------------------------------------------------------------------------
# Cluster state
# ---------------------------------------------------------------------------

class ClusterState:
    """
    Mutable state of one cluster (all indices are global PCM indices).

    cluster_id: seed detector.  active: False once absorbed.  valid: syndrome in
    image(H_cluster).  fault_nodes / check_nodes / boundary_check_nodes /
    enclosed_syndromes: node sets.  cluster_check_idx_to_pcm_check_idx and its
    inverse map RREF rows (in entry order) to checks: a check owned by the
    cluster (e.g. the seed) enters the RREF only with the first fault touching
    it.  cluster_fault_idx_to_pcm_fault_idx maps RREF columns to faults.
    heap / dist: Dijkstra candidates with lazy deletion.  rref: IncrementalRREF.
    """

    __slots__ = (
        'cluster_id', 'active', 'valid',
        'fault_nodes', 'check_nodes', 'boundary_check_nodes', 'enclosed_syndromes',
        'cluster_check_idx_to_pcm_check_idx', 'pcm_check_idx_to_cluster_check_idx',
        'cluster_fault_idx_to_pcm_fault_idx',
        'heap', 'dist',
        'rref',
        'L',
    )

    def __init__(self, cluster_id: int) -> None:
        self.cluster_id = cluster_id
        self.active: bool = True
        self.valid:  bool = False
        self.L: Optional[np.ndarray] = None  # sub-logical matrix, set by get_active_valid_clusters()

        self.fault_nodes:          set[int] = set()
        self.check_nodes:          set[int] = set()
        self.boundary_check_nodes: set[int] = set()
        self.enclosed_syndromes:   set[int] = set()

        self.cluster_check_idx_to_pcm_check_idx: list[int]      = []
        self.pcm_check_idx_to_cluster_check_idx: dict[int, int] = {}
        self.cluster_fault_idx_to_pcm_fault_idx:     list[int]      = []

        self.heap: list[tuple[float, int]] = []
        self.dist: dict[int, float]        = {}

        self.rref: IncrementalRREF = IncrementalRREF()


# ---------------------------------------------------------------------------
# Clustering process
# ---------------------------------------------------------------------------

class Clustering:
    """
    Clustering over a ParityCheckMatrices; run(syndrome) once per shot.

    Results: clusters (all, active or not), active_clusters, and
    active_valid_clusters (cluster_id -> ClusterState with cl.L = pcm.L
    restricted to the cluster's fault columns, or None without pcm.L).
    """

    def __init__(self, pcm: ParityCheckMatrices) -> None:
        self.pcm     = pcm
        self.n_det   = pcm.H.shape[0]
        self.n_fault = pcm.H.shape[1]

        n_logical = getattr(pcm, 'n_logical_check_nodes', 0)
        self.logical_check_node_set: frozenset[int] = (
            frozenset(range(self.n_det - n_logical, self.n_det))
            if n_logical > 0 else frozenset()
        )

        self.check_to_faults, self.fault_to_checks, self.weights = \
            self._build_adjacency()

        # Per-shot state, reset in clusters_initialization.
        self.syndrome: np.ndarray = np.zeros(0, dtype=np.uint8)
        self.global_check_membership: list[Optional[ClusterState]] = [None] * self.n_det
        self.global_fault_membership: list[Optional[ClusterState]] = [None] * self.n_fault
        self.clusters: list[ClusterState] = []

        self.active_valid_clusters: dict[int, ClusterState] = {}

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def clusters_initialization(self, syndrome: np.ndarray) -> None:
        """Reset the per-shot state and seed one cluster per fired detector (uint8 syndrome of length n_detectors)."""
        self.syndrome = syndrome
        self.global_check_membership = [None] * self.n_det
        self.global_fault_membership = [None] * self.n_fault
        self.clusters = []

        for i in range(self.n_det):
            if syndrome[i] and i not in self.logical_check_node_set:
                cl = self._init_each_cluster(i)
                self.clusters.append(cl)

    def run(self, syndrome: np.ndarray) -> None:
        """Run the full clustering algorithm for the given syndrome."""
        self.active_valid_clusters = {}
        self.clusters_initialization(syndrome)

        # Grow in passes until every active cluster is valid; the pass list is
        # rebuilt each time because a merge can make a valid survivor invalid.
        invalid: list[ClusterState] = [cl for cl in self.clusters if not cl.valid]

        while invalid:
            for cl in invalid:
                if cl.active and not cl.valid:
                    self._grow_one_step(cl)
            invalid = [cl for cl in self.clusters if cl.active and not cl.valid]

        self.get_active_valid_clusters()

    def get_active_valid_clusters(self) -> None:
        """
        Fill self.active_valid_clusters and set cl.L = pcm.L restricted to the
        cluster's fault columns in RREF column order (component j of a z in
        cl.rref.Z matches column j of cl.L); None when pcm has no L.
        """
        self.active_valid_clusters = {}
        has_L = hasattr(self.pcm, 'L') and self.pcm.L is not None
        for cl in self.clusters:
            if cl.active and cl.valid:
                cl.L = (
                    self.pcm.L[:, cl.cluster_fault_idx_to_pcm_fault_idx]
                    if has_L else None
                )
                self.active_valid_clusters[cl.cluster_id] = cl

    def create_degenerate_cycle_regions(self) -> dict[int, dict[str, list]]:
        """
        Split each active valid cluster's null basis by (cl.L @ z) % 2.

        Returns cluster_id -> {"logical_error": [[z, flip_int], ...],
        "stabilizer": [[z], ...]} with bit k of flip_int = observable k;
        every vector is a stabilizer when cl.L is None.
        """
        result: dict[int, dict[str, list]] = {}

        for cl_id, cl in self.active_valid_clusters.items():
            logical_errors: list = []
            stabilizers:    list = []

            for z in cl.rref.Z:
                if cl.L is None:
                    stabilizers.append([z])
                    continue

                flip_vec = cl.L @ z % 2   # shape (n_obs,), uint8
                if not np.any(flip_vec):
                    stabilizers.append([z])
                else:
                    flip_int = int(sum(int(flip_vec[k]) << k for k in range(len(flip_vec))))
                    logical_errors.append([z, flip_int])

            result[cl_id] = {
                'logical_error': logical_errors,
                'stabilizer':    stabilizers,
            }

        return result

    def run_and_create_degenerate_cycle_regions(
        self, syndrome: np.ndarray, **kwargs
    ) -> dict[int, dict[str, list]]:
        """run(syndrome, **kwargs) then create_degenerate_cycle_regions(); kwargs reach the subclasses' run()."""
        self.run(syndrome, **kwargs)
        return self.create_degenerate_cycle_regions()

    @property
    def active_clusters(self) -> list[ClusterState]:
        return [cl for cl in self.clusters if cl.active]

    # -----------------------------------------------------------------------
    # Build adjacency lists from PCM
    # -----------------------------------------------------------------------

    def _build_adjacency(
        self,
    ) -> tuple[list[list[int]], list[list[int]], np.ndarray]:
        """Return (check_to_faults, fault_to_checks, weights) with weights[j] = log((1 - p_j) / p_j)."""
        n_det   = self.pcm.H.shape[0]
        n_fault = self.pcm.H.shape[1]

        check_to_faults: list[list[int]] = [[] for _ in range(n_det)]
        fault_to_checks: list[list[int]] = [[] for _ in range(n_fault)]

        for j, ed in enumerate(self.pcm.error_data):
            for i in ed['detectors']:
                check_to_faults[i].append(j)
                fault_to_checks[j].append(i)

        weights = np.array(
            [np.log((1 - ed['prob']) / ed['prob']) if 0 < ed['prob'] < 1 else float('inf')
             for ed in self.pcm.error_data],
            dtype=np.float64,
        )
        return check_to_faults, fault_to_checks, weights

    # -----------------------------------------------------------------------
    # Initialise one cluster
    # -----------------------------------------------------------------------

    def _init_each_cluster(self, seed: int) -> ClusterState:
        """Create the cluster seeded at `seed`: owned, on the boundary, candidates = its faults; not yet an RREF row."""
        cl = ClusterState(seed)

        cl.check_nodes.add(seed)
        cl.boundary_check_nodes.add(seed)
        cl.enclosed_syndromes.add(seed)
        self.global_check_membership[seed] = cl

        for j in self.check_to_faults[seed]:
            w = float(self.weights[j])
            if w < cl.dist.get(j, float('inf')):
                cl.dist[j] = w
                heapq.heappush(cl.heap, (w, j))

        return cl

    # -----------------------------------------------------------------------
    # Add a free fault to a cluster
    # -----------------------------------------------------------------------

    def _add_fault(self, cl: ClusterState, j: int, vw: float) -> None:
        """
        Absorb the collision-free fault j into cl at virtual weight vw: its
        checks not yet in the RREF become new rows (unclaimed ones are claimed),
        the column is added, and the neighbouring faults are offered to the heap.
        Logical bridge nodes are owned but never become RREF rows.
        """
        syndrome             = self.syndrome
        fault_to_checks      = self.fault_to_checks
        check_to_faults      = self.check_to_faults
        weights              = self.weights
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership

        regular_checks_j: list[int] = []
        logical_checks_j: list[int] = []
        for c in fault_to_checks[j]:
            if c in self.logical_check_node_set:
                logical_checks_j.append(c)
            else:
                regular_checks_j.append(c)

        new_for_rref: list[int] = [
            c for c in regular_checks_j
            if c not in cl.pcm_check_idx_to_cluster_check_idx
        ]

        n_existing = cl.rref.n_checks
        for idx, c in enumerate(new_for_rref):
            local = n_existing + idx
            cl.pcm_check_idx_to_cluster_check_idx[c] = local
            cl.cluster_check_idx_to_pcm_check_idx.append(c)
            if c not in cl.check_nodes:
                cl.check_nodes.add(c)
                cl.boundary_check_nodes.add(c)
                global_check_membership[c] = cl

        for c in logical_checks_j:
            if c not in cl.check_nodes:
                cl.check_nodes.add(c)
                global_check_membership[c] = cl

        h_j = np.zeros(n_existing + len(new_for_rref), dtype=np.uint8)
        for c in regular_checks_j:
            h_j[cl.pcm_check_idx_to_cluster_check_idx[c]] = 1

        s_extra = (
            np.array([syndrome[c] for c in new_for_rref], dtype=np.uint8)
            if new_for_rref else None
        )

        cl.rref.add_column(h_j, s_extra)

        cl.fault_nodes.add(j)
        cl.cluster_fault_idx_to_pcm_fault_idx.append(j)
        global_fault_membership[j] = cl

        for c in fault_to_checks[j]:
            for k in check_to_faults[c]:
                if global_fault_membership[k] is not cl:
                    new_vw = vw + float(weights[k])
                    if new_vw < cl.dist.get(k, float('inf')):
                        cl.dist[k] = new_vw
                        heapq.heappush(cl.heap, (new_vw, k))

    # -----------------------------------------------------------------------
    # Merge multiple clusters
    # -----------------------------------------------------------------------

    def _merge(
        self,
        cl: ClusterState,
        others: set[ClusterState],
        connecting_j: int,
        connecting_vw: float,
    ) -> ClusterState:
        """
        Merge cl and `others` into the largest of them (by fault count) and
        return it.  Requires pairwise disjoint check sets and connecting_j in
        no RREF yet: block-diagonal RREF merge, then connecting_j added as one
        column (unclaimed checks become new rows), then node sets, memberships
        and heaps moved to the survivor.
        """
        syndrome                = self.syndrome
        fault_to_checks         = self.fault_to_checks
        check_to_faults         = self.check_to_faults
        weights                 = self.weights
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership

        active_others = [o for o in others if o.active]

        all_involved = [cl] + active_others
        all_involved.sort(key=lambda c: len(c.fault_nodes), reverse=True)
        larger  = all_involved[0]
        smaller = all_involved[1:]

        # Block-diagonal RREF merge; the other clusters' rows shift by offset.
        unified_check_list: list[int]      = list(larger.cluster_check_idx_to_pcm_check_idx)
        unified_check_map:  dict[int, int] = dict(larger.pcm_check_idx_to_cluster_check_idx)
        offset = larger.rref.n_checks
        merged_rref = larger.rref

        for other in smaller:
            for c, local in other.pcm_check_idx_to_cluster_check_idx.items():
                unified_check_map[c] = offset + local
            unified_check_list.extend(other.cluster_check_idx_to_pcm_check_idx)

            merged_rref = IncrementalRREF.merge(merged_rref, other.rref, connecting_edges=[])
            offset += other.rref.n_checks

        # Connecting fault as one column.
        regular_checks_connecting_j: list[int] = []
        logical_checks_connecting_j: list[int] = []
        for c in fault_to_checks[connecting_j]:
            if c in self.logical_check_node_set:
                logical_checks_connecting_j.append(c)
            else:
                regular_checks_connecting_j.append(c)

        new_checks_j: list[int] = [
            c for c in regular_checks_connecting_j
            if c not in unified_check_map
        ]
        for idx, c in enumerate(new_checks_j):
            unified_check_map[c] = offset + idx
            unified_check_list.append(c)

        h_j = np.zeros(offset + len(new_checks_j), dtype=np.uint8)
        for c in regular_checks_connecting_j:
            h_j[unified_check_map[c]] = 1

        s_extra_j = (
            np.array([syndrome[c] for c in new_checks_j], dtype=np.uint8)
            if new_checks_j else None
        )
        merged_rref.add_column(h_j, s_extra_j)

        for c in logical_checks_connecting_j:
            larger.check_nodes.add(c)
            global_check_membership[c] = larger

        # Move everything to the survivor.
        larger.rref = merged_rref
        larger.cluster_check_idx_to_pcm_check_idx = unified_check_list
        larger.pcm_check_idx_to_cluster_check_idx = unified_check_map

        for other in smaller:
            for j2 in other.cluster_fault_idx_to_pcm_fault_idx:
                larger.fault_nodes.add(j2)
                larger.cluster_fault_idx_to_pcm_fault_idx.append(j2)
                global_fault_membership[j2] = larger
            for c in other.check_nodes:
                larger.check_nodes.add(c)
                global_check_membership[c] = larger
            for c in other.boundary_check_nodes:
                larger.boundary_check_nodes.add(c)
            for s in other.enclosed_syndromes:
                larger.enclosed_syndromes.add(s)
            for entry in other.heap:
                heapq.heappush(larger.heap, entry)
            for k, d in other.dist.items():
                if d < larger.dist.get(k, float('inf')):
                    larger.dist[k] = d
            other.active = False

        larger.fault_nodes.add(connecting_j)
        larger.cluster_fault_idx_to_pcm_fault_idx.append(connecting_j)
        global_fault_membership[connecting_j] = larger

        for c in new_checks_j:
            larger.check_nodes.add(c)
            larger.boundary_check_nodes.add(c)
            global_check_membership[c] = larger

        for c in fault_to_checks[connecting_j]:
            for k in check_to_faults[c]:
                if global_fault_membership[k] is not larger:
                    new_vw = connecting_vw + float(weights[k])
                    if new_vw < larger.dist.get(k, float('inf')):
                        larger.dist[k] = new_vw
                        heapq.heappush(larger.heap, (new_vw, k))

        return larger

    # -----------------------------------------------------------------------
    # Single growth step
    # -----------------------------------------------------------------------

    def _grow_one_step(self, cl: ClusterState) -> ClusterState:
        """
        Take the cheapest live candidate: add it if free, else merge with the
        clusters owning its checks.  One action per call; returns the surviving
        cluster with .valid refreshed.
        """
        fault_to_checks         = self.fault_to_checks
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership

        merge_list:    set[ClusterState] = set()
        connecting_j:  Optional[int]     = None
        connecting_vw: Optional[float]   = None

        while cl.heap:
            vw, j = heapq.heappop(cl.heap)

            # Stale entry, or a fault already absorbed (a lazy heap merge
            # re-offers the connecting fault).
            if vw > cl.dist.get(j, float('inf')):
                continue

            if global_fault_membership[j] is cl:
                continue

            colliding: set[ClusterState] = set()
            for c in fault_to_checks[j]:
                owner = global_check_membership[c]
                if owner is not None and owner is not cl:
                    colliding.add(owner)

            if colliding:
                merge_list    = colliding
                connecting_j  = j
                connecting_vw = vw
            else:
                self._add_fault(cl, j, vw)

            break

        if merge_list:
            cl = self._merge(cl, merge_list, connecting_j, connecting_vw)

        cl.valid = cl.rref.is_valid()
        return cl
