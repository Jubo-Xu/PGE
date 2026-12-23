"""
clustering_jit.py - streaming Tanner-graph clustering, the pge_jit reference.

Streaming variant of ``clustering_overgrow_batch.ClusteringOvergrowBatch`` on the
bitslice RREF (incremental_rref_bitslice.py), built from a ParityCheckMatricesJIT
(needs pcm.time_round / total_rounds).  Rounds are revealed one at a time with
begin_shot / feed_round; a cluster that pops a fault of a future round, or would
merge with a paused cluster, pushes the fault back and pauses (with every cluster
it would have merged with) until that round arrives.  With over_grow_step 0 and
bits_per_step 1 the final clusters and gap equal the dense batch version; only
cluster labels may differ on fault-count ties.
"""

from __future__ import annotations

import heapq
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from incremental_rref_bitslice import IncrementalRREFBitslice  # type: ignore


# ---------------------------------------------------------------------------
# Cluster state
# ---------------------------------------------------------------------------

class ClusterStateJIT:
    """
    Mutable state of one growing cluster.  Beyond the dense
    ``ClusterStateOvergrow``: ``overgrow_budget`` (-1 not yet valid, > 0 steps
    left, 0 done), ``paused`` / ``unblock_round`` (round that wakes it), running
    gap minima (block and per observable, +inf = no logical-error null vector),
    the simple-gap counters and two diagnostics.
    """

    __slots__ = (
        'cluster_id', 'active', 'valid',
        'fault_nodes', 'check_nodes', 'boundary_check_nodes', 'enclosed_syndromes',
        'cluster_check_idx_to_pcm_check_idx', 'pcm_check_idx_to_cluster_check_idx',
        'cluster_fault_idx_to_pcm_fault_idx',
        'heap', 'dist',
        'rref',
        'overgrow_budget',
        'paused', 'unblock_round',
        # running minima over the logical-error null vectors (block, per observable)
        'min_hamming', 'min_prior_weight',
        'min_hamming_obs', 'min_prior_weight_obs',
        # simple-gap counters: non-decreasing, folded by sum / max on merge
        'absorbed_weight_sum', 'absorbed_max_vw',
        # diagnostics: first round with a logical-error null vector; peak of the
        # currently-boundary check set (only with track_boundary)
        'first_round_with_logical_error',
        'peak_boundary_check_nodes',
    )

    def __init__(self, cluster_id: int, n_logical: int) -> None:
        self.cluster_id = cluster_id
        self.active: bool = True
        self.valid:  bool = False

        self.fault_nodes:          set[int] = set()
        self.check_nodes:          set[int] = set()
        self.boundary_check_nodes: set[int] = set()
        self.enclosed_syndromes:   set[int] = set()

        self.cluster_check_idx_to_pcm_check_idx: list[int]      = []
        self.pcm_check_idx_to_cluster_check_idx: dict[int, int] = {}
        self.cluster_fault_idx_to_pcm_fault_idx: list[int]      = []

        self.heap: list[tuple[float, int]] = []
        self.dist: dict[int, float]        = {}

        self.rref: IncrementalRREFBitslice = IncrementalRREFBitslice(
            n_logical=n_logical,
        )

        self.overgrow_budget: int = -1

        self.paused: bool = False
        self.unblock_round: int = -1

        self.min_hamming:      float = float('inf')
        self.min_prior_weight: float = float('inf')
        self.min_hamming_obs:      list[float] = [float('inf')] * n_logical
        self.min_prior_weight_obs: list[float] = [float('inf')] * n_logical

        self.absorbed_weight_sum: float = 0.0
        self.absorbed_max_vw:     float = 0.0

        self.first_round_with_logical_error: Optional[int] = None

        self.peak_boundary_check_nodes: int = 0


# ---------------------------------------------------------------------------
# ClusteringJIT
# ---------------------------------------------------------------------------

class ClusteringJIT:
    """
    Streaming Tanner-graph clustering with the bitslice RREF; synchronous and
    single-threaded, drivers live in pge_jit.drivers.

    Per shot: ``begin_shot(over_grow_step, bits_per_step)``; ``feed_round(k,
    syndrome)`` for increasing k (k may skip rounds: the skipped rounds are
    processed together, same final state); ``compute_gap`` is a read-only query
    at any time; ``get_active_valid_clusters`` publishes ``active_valid_clusters``
    {cluster_id: cluster}.  Gap state (null vectors, flips, running minima) is
    built inline, so compute_gap is O(clusters) except for weight_diff.
    """

    # Gap types for which compute_gap_per_obs is available.
    PER_OBS_GAP_TYPES = ('binary', 'hamming', 'prior_weight')

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, pcm) -> None:
        self.pcm     = pcm
        self.n_det   = int(pcm.H.shape[0])
        self.n_fault = int(pcm.H.shape[1])

        if hasattr(pcm, 'L') and pcm.L is not None:
            self.n_logical = int(pcm.L.shape[0])
        else:
            self.n_logical = 0

        if not hasattr(pcm, 'time_round'):
            raise ValueError(
                "ClusteringJIT requires a pcm with time_round (use "
                "ParityCheckMatricesJIT.from_DEM)."
            )
        self.time_round: np.ndarray = np.asarray(pcm.time_round, dtype=np.int64)
        if self.time_round.shape != (self.n_det,):
            raise ValueError(
                f"pcm.time_round shape {self.time_round.shape} != "
                f"(n_det,) = ({self.n_det},)"
            )
        self._total_rounds: int = int(getattr(
            pcm, 'total_rounds',
            (self.time_round.max() + 1) if self.n_det > 0 else 0,
        ))

        # Logical check nodes: never seeded, but take part in ownership / collisions.
        n_logical_check_nodes = int(getattr(pcm, 'n_logical_check_nodes', 0))
        self.logical_check_node_set: frozenset[int] = (
            frozenset(range(self.n_det - n_logical_check_nodes, self.n_det))
            if n_logical_check_nodes > 0 else frozenset()
        )

        # weights_gap: log-likelihood weights, fixed, used by the gap formulas;
        # weights_cluster: growth priorities (equal by default, see
        # configure_clustering_weights).
        self.check_to_faults, self.fault_to_checks, self.weights_gap = \
            self._build_adjacency()
        self.weights_cluster = self.weights_gap.copy()

        self.ready_round: np.ndarray = self._compute_ready_round()

        # Detectors per round (logical check nodes excluded).
        self.detectors_in_round: list[list[int]] = [
            [] for _ in range(self._total_rounds)
        ]
        for c in range(self.n_det):
            if c in self.logical_check_node_set:
                continue
            t = int(self.time_round[c])
            if 0 <= t < self._total_rounds:
                self.detectors_in_round[t].append(c)

        # Per-shot state (initialised by begin_shot).
        self.syndrome: np.ndarray = np.zeros(self.n_det, dtype=np.uint8)
        self.current_round: int = -1
        self.global_check_membership: list[Optional[ClusterStateJIT]] = [None] * self.n_det
        self.global_fault_membership: list[Optional[ClusterStateJIT]] = [None] * self.n_fault
        self.clusters: list[ClusterStateJIT] = []
        self.paused_buckets: list[list[ClusterStateJIT]] = []

        self.active_valid_clusters: dict[int, ClusterStateJIT] = {}

        # Per-shot tunables (pinned by begin_shot).
        self.over_grow_step: int = 0
        self.bits_per_step:  int = 1
        self.track_boundary: bool = False

    # ------------------------------------------------------------------
    # PCM adjacency + ready_round precomputation
    # ------------------------------------------------------------------
    def _build_adjacency(self):
        """Check / fault adjacency lists and per-fault log-likelihood weights."""
        check_to_faults: list[list[int]] = [[] for _ in range(self.n_det)]
        fault_to_checks: list[list[int]] = [[] for _ in range(self.n_fault)]
        for j, ed in enumerate(self.pcm.error_data):
            for i in ed['detectors']:
                check_to_faults[i].append(j)
                fault_to_checks[j].append(i)
        weights = np.array(
            [
                np.log((1 - ed['prob']) / ed['prob'])
                if 0 < ed['prob'] < 1 else float('inf')
                for ed in self.pcm.error_data
            ],
            dtype=np.float64,
        )
        return check_to_faults, fault_to_checks, weights

    def configure_clustering_weights(self, mode: str = 'real') -> None:
        """Growth priorities: 'real' = the log-likelihood weights, 'ones' = hop
        count (BFS).  The gap always uses weights_gap.  Call before begin_shot."""
        if mode == 'real':
            self.weights_cluster = self.weights_gap.copy()
        elif mode == 'ones':
            self.weights_cluster = np.ones_like(self.weights_gap)
        else:
            raise ValueError(f"mode must be 'real' or 'ones'; got {mode!r}")

    def _compute_ready_round(self) -> np.ndarray:
        """ready_round[j] = max(time_round[c] for c in fault_to_checks[j])."""
        rr = np.zeros(self.n_fault, dtype=np.int64)
        for j, checks in enumerate(self.fault_to_checks):
            if checks:
                rr[j] = max(int(self.time_round[c]) for c in checks)
        return rr

    # ------------------------------------------------------------------
    # Public: per-shot lifecycle
    # ------------------------------------------------------------------
    def begin_shot(self,
                   over_grow_step: int = 0,
                   bits_per_step:  int = 1,
                   track_boundary: bool = False) -> None:
        """
        Reset the per-shot state; call before the first feed_round of a shot.
        over_grow_step: extra growth steps after a cluster first becomes valid;
        bits_per_step (>= 1): faults popped per growth step; track_boundary:
        diagnostic peak of the currently-boundary check set (O(deg) per absorbed
        fault; otherwise max_cluster_boundary_check_nodes is None).
        """
        if bits_per_step < 1:
            raise ValueError(f"bits_per_step must be >= 1, got {bits_per_step}")
        self.over_grow_step = over_grow_step
        self.bits_per_step  = bits_per_step
        self.track_boundary = track_boundary

        self.syndrome = np.zeros(self.n_det, dtype=np.uint8)
        self.current_round = -1
        self.global_check_membership = [None] * self.n_det
        self.global_fault_membership = [None] * self.n_fault
        self.clusters = []
        self.paused_buckets = [[] for _ in range(self._total_rounds)]
        self.active_valid_clusters = {}

        # Diagnostic counters (documented in get_shot_stats).
        self.n_grow_one_step:    int = 0
        self.max_active_invalid: int = 0
        self.max_growing:        int = 0
        self.max_total_heap_size: int = 0

    def feed_round(self, k: int, syndrome: np.ndarray) -> None:
        """
        Advance to round k > current_round: wake the clusters paused for rounds
        (current_round, k], seed the fired detectors of those rounds, run the
        growth loop once.  syndrome: uint8 (n_det,) with rounds 0..k populated
        (later bits are never read).
        """
        if k <= self.current_round:
            raise ValueError(
                f"feed_round requires k > current_round; "
                f"got k={k}, current_round={self.current_round}"
            )
        self.syndrome = np.asarray(syndrome, dtype=np.uint8)

        for r in range(self.current_round + 1, k + 1):
            if 0 <= r < len(self.paused_buckets):
                for cl in self.paused_buckets[r]:
                    # stale entries exist when unblock_round was bumped later
                    if cl.paused and cl.unblock_round == r:
                        cl.paused = False
                self.paused_buckets[r] = []

            if 0 <= r < len(self.detectors_in_round):
                for c in self.detectors_in_round[r]:
                    if self.syndrome[c] and self.global_check_membership[c] is None:
                        cl = self._init_each_cluster(c)
                        self.clusters.append(cl)

        self.current_round = k

        # Peak sampled after seeding: the growth loop only lowers this count.
        n_active_invalid = sum(
            1 for cl in self.clusters
            if cl.active and not cl.valid
        )
        if n_active_invalid > self.max_active_invalid:
            self.max_active_invalid = n_active_invalid

        self._run_outer_loop()

    # ------------------------------------------------------------------
    # Outer growth loop
    # ------------------------------------------------------------------
    def _run_outer_loop(self) -> None:
        """Grow non-paused, invalid clusters until none can make progress."""
        invalid: list[ClusterStateJIT] = [
            cl for cl in self.clusters
            if cl.active and not cl.paused and not cl.valid
        ]
        while invalid:
            if len(invalid) > self.max_growing:
                self.max_growing = len(invalid)
            for cl in invalid:
                if cl.active and not cl.paused and not cl.valid:
                    self._grow_one_step(cl)
            invalid = [
                cl for cl in self.clusters
                if cl.active and not cl.paused and not cl.valid
            ]

    # ------------------------------------------------------------------
    # Seed a single cluster
    # ------------------------------------------------------------------
    def _init_each_cluster(self, seed: int) -> ClusterStateJIT:
        cl = ClusterStateJIT(seed, n_logical=self.n_logical)
        cl.check_nodes.add(seed)
        cl.boundary_check_nodes.add(seed)
        cl.enclosed_syndromes.add(seed)
        self.global_check_membership[seed] = cl
        for j in self.check_to_faults[seed]:
            w = float(self.weights_cluster[j])
            if w < cl.dist.get(j, float('inf')):
                cl.dist[j] = w
                heapq.heappush(cl.heap, (w, j))
        if self.track_boundary:
            cl.peak_boundary_check_nodes = 1
        return cl

    # ------------------------------------------------------------------
    # Demote interior checks + sample boundary peak (opt-in diagnostic)
    # ------------------------------------------------------------------
    def _demote_interior_and_sample_boundary(
        self,
        cl: ClusterStateJIT,
        newly_absorbed_faults,
    ) -> None:
        """
        Diagnostic (no-op unless track_boundary): drop from
        ``cl.boundary_check_nodes`` the checks adjacent to
        ``newly_absorbed_faults`` whose faults are now all in cl, then sample
        ``cl.peak_boundary_check_nodes``.
        """
        if not self.track_boundary:
            return

        fault_to_checks         = self.fault_to_checks
        check_to_faults         = self.check_to_faults
        global_fault_membership = self.global_fault_membership
        boundary                = cl.boundary_check_nodes

        candidates: set[int] = set()
        for j in newly_absorbed_faults:
            for c in fault_to_checks[j]:
                if c in boundary:
                    candidates.add(c)

        for c in candidates:
            if all(
                global_fault_membership[k] is cl
                for k in check_to_faults[c]
            ):
                boundary.discard(c)

        size = len(boundary)
        if size > cl.peak_boundary_check_nodes:
            cl.peak_boundary_check_nodes = size

    # ------------------------------------------------------------------
    # Build L_rows_new from pcm.L for a list of new faults
    # ------------------------------------------------------------------
    def _build_L_rows_new(self, fault_globals: list[int]) -> Optional[list[int]]:
        """Per-observable bitstring over the batch (bit k = fault_globals[k]
        flips it); None when n_logical == 0."""
        if self.n_logical == 0:
            return None
        L = self.pcm.L
        L_rows_new: list[int] = []
        for i in range(self.n_logical):
            seg = 0
            for k, j_global in enumerate(fault_globals):
                if L[i, j_global]:
                    seg |= 1 << k
            L_rows_new.append(seg)
        return L_rows_new

    # ------------------------------------------------------------------
    # Batch add of free faults (ClusteringOvergrowBatch._add_fault_batch on
    # the bitslice RREF)
    # ------------------------------------------------------------------
    def _add_fault_batch(self,
                         cl: ClusterStateJIT,
                         faults: list[tuple[float, int]]) -> None:
        if not faults:
            return

        syndrome                = self.syndrome
        fault_to_checks         = self.fault_to_checks
        check_to_faults         = self.check_to_faults
        weights                 = self.weights_cluster
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership

        # Regular checks become RREF rows; logical check nodes only ownership.
        regular_per_fault: list[list[int]] = []
        logical_per_fault: list[list[int]] = []
        for _, j in faults:
            reg: list[int] = []
            lgc: list[int] = []
            for c in fault_to_checks[j]:
                if c in self.logical_check_node_set:
                    lgc.append(c)
                else:
                    reg.append(c)
            regular_per_fault.append(reg)
            logical_per_fault.append(lgc)

        all_new_for_rref: list[int] = []
        seen_new: set[int] = set()
        for idx in range(len(faults)):
            for c in regular_per_fault[idx]:
                if c not in cl.pcm_check_idx_to_cluster_check_idx and c not in seen_new:
                    all_new_for_rref.append(c)
                    seen_new.add(c)

        n_existing = cl.rref.n_checks
        for local_offset, c in enumerate(all_new_for_rref):
            local = n_existing + local_offset
            cl.pcm_check_idx_to_cluster_check_idx[c] = local
            cl.cluster_check_idx_to_pcm_check_idx.append(c)
            if c not in cl.check_nodes:
                cl.check_nodes.add(c)
                cl.boundary_check_nodes.add(c)
                global_check_membership[c] = cl

        for idx in range(len(faults)):
            for c in logical_per_fault[idx]:
                if c not in cl.check_nodes:
                    cl.check_nodes.add(c)
                    global_check_membership[c] = cl

        n_full = n_existing + len(all_new_for_rref)
        columns: list[np.ndarray] = []
        for idx in range(len(faults)):
            h_j = np.zeros(n_full, dtype=np.uint8)
            for c in regular_per_fault[idx]:
                h_j[cl.pcm_check_idx_to_cluster_check_idx[c]] = 1
            columns.append(h_j)

        s_extra = (
            np.array([syndrome[c] for c in all_new_for_rref], dtype=np.uint8)
            if all_new_for_rref else None
        )

        fault_globals = [j for _, j in faults]
        L_rows_new = self._build_L_rows_new(fault_globals)

        cl.rref.add_columns(columns, s_extra, L_rows_new=L_rows_new)

        weights_gap = self.weights_gap
        for vw, j in faults:
            cl.fault_nodes.add(j)
            cl.cluster_fault_idx_to_pcm_fault_idx.append(j)
            global_fault_membership[j] = cl
            cl.absorbed_weight_sum += float(weights_gap[j])
            if vw > cl.absorbed_max_vw:
                cl.absorbed_max_vw = vw

        for vw, j in faults:
            for c in fault_to_checks[j]:
                for k in check_to_faults[c]:
                    if global_fault_membership[k] is not cl:
                        new_vw = vw + float(weights[k])
                        # new_vw = float(weights[k]) 
                        if new_vw < cl.dist.get(k, float('inf')):
                            cl.dist[k] = new_vw
                            heapq.heappush(cl.heap, (new_vw, k))

        if self.track_boundary:
            self._demote_interior_and_sample_boundary(
                cl, [j for _, j in faults],
            )

    # ------------------------------------------------------------------
    # Batch merge (ClusteringOvergrowBatch._merge_batch on the bitslice RREF)
    # ------------------------------------------------------------------
    def _merge_batch(self,
                     cl: ClusterStateJIT,
                     others: set[ClusterStateJIT],
                     connecting_js:  list[int],
                     connecting_vws: list[float]) -> ClusterStateJIT:
        syndrome                = self.syndrome
        fault_to_checks         = self.fault_to_checks
        check_to_faults         = self.check_to_faults
        weights                 = self.weights_cluster
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership

        active_others = [o for o in others if o.active]

        # Survivor = largest by fault count.
        all_involved = [cl] + active_others
        all_involved.sort(key=lambda c: len(c.fault_nodes), reverse=True)
        larger  = all_involved[0]
        smaller = all_involved[1:]

        # Block-diagonal RREF merge, then all connecting faults in one add_columns.
        unified_check_list: list[int]      = list(larger.cluster_check_idx_to_pcm_check_idx)
        unified_check_map:  dict[int, int] = dict(larger.pcm_check_idx_to_cluster_check_idx)
        offset = larger.rref.n_checks
        merged_rref = larger.rref

        for other in smaller:
            for c, local in other.pcm_check_idx_to_cluster_check_idx.items():
                unified_check_map[c] = offset + local
            unified_check_list.extend(other.cluster_check_idx_to_pcm_check_idx)
            merged_rref = IncrementalRREFBitslice.merge(
                merged_rref, other.rref, connecting_edges=[],
            )
            offset += other.rref.n_checks

        regular_per_cf: list[list[int]] = []
        logical_per_cf: list[list[int]] = []
        for j in connecting_js:
            reg: list[int] = []
            lgc: list[int] = []
            for c in fault_to_checks[j]:
                if c in self.logical_check_node_set:
                    lgc.append(c)
                else:
                    reg.append(c)
            regular_per_cf.append(reg)
            logical_per_cf.append(lgc)

        all_new_checks: list[int] = []
        seen_new: set[int] = set()
        for cf_idx in range(len(connecting_js)):
            for c in regular_per_cf[cf_idx]:
                if c not in unified_check_map and c not in seen_new:
                    all_new_checks.append(c)
                    seen_new.add(c)

        for local_offset, c in enumerate(all_new_checks):
            unified_check_map[c] = offset + local_offset
            unified_check_list.append(c)

        n_total = offset + len(all_new_checks)
        columns: list[np.ndarray] = []
        for cf_idx in range(len(connecting_js)):
            h_j = np.zeros(n_total, dtype=np.uint8)
            for c in regular_per_cf[cf_idx]:
                h_j[unified_check_map[c]] = 1
            columns.append(h_j)

        s_extra = (
            np.array([syndrome[c] for c in all_new_checks], dtype=np.uint8)
            if all_new_checks else None
        )

        L_rows_new = self._build_L_rows_new(connecting_js)

        for cf_idx in range(len(connecting_js)):
            for c in logical_per_cf[cf_idx]:
                larger.check_nodes.add(c)
                global_check_membership[c] = larger

        merged_rref.add_columns(columns, s_extra, L_rows_new=L_rows_new)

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
            # Running minima: min of mins (each covers its own null vectors).
            if other.min_hamming      < larger.min_hamming:
                larger.min_hamming      = other.min_hamming
            if other.min_prior_weight < larger.min_prior_weight:
                larger.min_prior_weight = other.min_prior_weight
            for l in range(len(larger.min_hamming_obs)):
                if other.min_hamming_obs[l]      < larger.min_hamming_obs[l]:
                    larger.min_hamming_obs[l]      = other.min_hamming_obs[l]
                if other.min_prior_weight_obs[l] < larger.min_prior_weight_obs[l]:
                    larger.min_prior_weight_obs[l] = other.min_prior_weight_obs[l]
            larger.absorbed_weight_sum += other.absorbed_weight_sum
            if other.absorbed_max_vw > larger.absorbed_max_vw:
                larger.absorbed_max_vw = other.absorbed_max_vw
            other.active = False

        weights_gap = self.weights_gap
        for vw, j in zip(connecting_vws, connecting_js):
            larger.fault_nodes.add(j)
            larger.cluster_fault_idx_to_pcm_fault_idx.append(j)
            global_fault_membership[j] = larger
            larger.absorbed_weight_sum += float(weights_gap[j])
            if vw > larger.absorbed_max_vw:
                larger.absorbed_max_vw = vw

        for c in all_new_checks:
            larger.check_nodes.add(c)
            larger.boundary_check_nodes.add(c)
            global_check_membership[c] = larger

        for vw, j in zip(connecting_vws, connecting_js):
            for c in fault_to_checks[j]:
                for k in check_to_faults[c]:
                    if global_fault_membership[k] is not larger:
                        new_vw = vw + float(weights[k])
                        if new_vw < larger.dist.get(k, float('inf')):
                            larger.dist[k] = new_vw
                            heapq.heappush(larger.heap, (new_vw, k))

        if self.track_boundary:
            newly_absorbed = list(connecting_js)
            for other in smaller:
                newly_absorbed.extend(other.cluster_fault_idx_to_pcm_fault_idx)
            self._demote_interior_and_sample_boundary(larger, newly_absorbed)

        return larger

    # ------------------------------------------------------------------
    # Cascade pause
    # ------------------------------------------------------------------
    def _cascade_pause(self,
                       cl: ClusterStateJIT,
                       unblock_round: int,
                       affected: set[ClusterStateJIT]) -> None:
        """
        Pause cl and every active cluster in ``affected`` until
        ``unblock_round`` (a later round replaces an earlier one; the stale
        bucket entry is ignored by feed_round).  Heaps are the caller's job.
        """
        targets = set(affected)
        targets.add(cl)
        for X in targets:
            if not X.active:
                continue
            if not X.paused:
                X.paused = True
                X.unblock_round = unblock_round
                self.paused_buckets[unblock_round].append(X)
            elif X.unblock_round < unblock_round:
                X.unblock_round = unblock_round
                self.paused_buckets[unblock_round].append(X)

    # ------------------------------------------------------------------
    # Growth step (with JIT pause checks)
    # ------------------------------------------------------------------
    def _grow_one_step(self, cl: ClusterStateJIT) -> ClusterStateJIT:
        """
        One growth step: pop up to bits_per_step faults and classify each as
        free / collision / future round / merge with a paused cluster.  A pause
        is decided once after the loop: future and collision faults go back on
        the heap, cl and every collision partner pause until the latest needed
        round, free faults are still committed.  Without a pause the collisions
        merge and the free faults are added.  Returns the surviving cluster.
        """
        self.n_grow_one_step += 1

        fault_to_checks         = self.fault_to_checks
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership
        ready_round             = self.ready_round
        current_round           = self.current_round

        free_faults:      list[tuple[float, int]]   = []
        collision_faults: list[tuple[float, int]]   = []
        merge_set:        set[ClusterStateJIT]      = set()

        future_pushbacks:    list[tuple[float, int]] = []
        pause_unblock_round: int                     = -1  # -1 => no pause

        # Guards against equal-weight duplicate heap entries of one fault
        # (possible after a merge) being absorbed twice in one batch.
        picked_this_batch: set[int] = set()

        actions_taken = 0
        while cl.heap and actions_taken < self.bits_per_step:
            vw, j = heapq.heappop(cl.heap)

            # stale entry (lazy deletion)
            if vw > cl.dist.get(j, float('inf')):
                continue
            if global_fault_membership[j] is cl:
                continue
            if j in picked_this_batch:
                continue
            picked_this_batch.add(j)

            if ready_round[j] > current_round:
                future_pushbacks.append((vw, j))
                pause_unblock_round = max(
                    pause_unblock_round, int(ready_round[j])
                )
                actions_taken += 1
                continue

            colliding: set[ClusterStateJIT] = set()
            for c in fault_to_checks[j]:
                owner = global_check_membership[c]
                if owner is not None and owner is not cl:
                    colliding.add(owner)

            if colliding and any(o.paused for o in colliding):
                paused_unblock = max(
                    o.unblock_round for o in colliding if o.paused
                )
                pause_unblock_round = max(pause_unblock_round, paused_unblock)
                collision_faults.append((vw, j))   # pushed back if pause fires
                merge_set.update(colliding)        # in cascade scope
                actions_taken += 1
                continue

            if colliding:
                collision_faults.append((vw, j))
                merge_set.update(colliding)
            else:
                free_faults.append((vw, j))

            actions_taken += 1

        if pause_unblock_round >= 0:
            for f in future_pushbacks:
                heapq.heappush(cl.heap, f)
            for cf in collision_faults:
                heapq.heappush(cl.heap, cf)
            collision_faults.clear()

            self._cascade_pause(cl, pause_unblock_round, merge_set)
            merge_set.clear()

        # Null vectors at index >= pre_n_combined after the tail are new
        # (the merged clusters' minima are folded inside _merge_batch).
        pre_n_combined = (
            len(cl.rref.Z_logical_errors)
            + sum(len(o.rref.Z_logical_errors) for o in merge_set)
        )

        if merge_set:
            connecting_js  = [j  for _,  j in collision_faults]
            connecting_vws = [vw for vw, _ in collision_faults]
            cl = self._merge_batch(cl, merge_set, connecting_js, connecting_vws)

        if free_faults:
            self._add_fault_batch(cl, free_faults)

        self._refresh_gap_mins(cl, pre_n_combined)

        # Over-grow countdown.
        is_neutral = cl.rref.is_valid()
        if not is_neutral:
            cl.overgrow_budget = -1
        elif cl.overgrow_budget < 0:
            cl.overgrow_budget = self.over_grow_step
        elif cl.overgrow_budget > 0:
            cl.overgrow_budget -= 1

        cl.valid = (cl.overgrow_budget == 0)

        total_heap = sum(len(c.heap) for c in self.clusters if c.active)
        if total_heap > self.max_total_heap_size:
            self.max_total_heap_size = total_heap

        return cl

    # ------------------------------------------------------------------
    # Finalisation
    # ------------------------------------------------------------------
    def get_active_valid_clusters(self) -> None:
        """Publish ``active_valid_clusters`` = {cluster_id: cluster} over the
        active valid clusters."""
        self.active_valid_clusters = {
            cl.cluster_id: cl
            for cl in self.clusters
            if cl.active and cl.valid
        }

    @property
    def active_clusters(self) -> list[ClusterStateJIT]:
        return [cl for cl in self.clusters if cl.active]

    # ====================================================================
    # Gap computation: read-only queries over the cluster state.  The only
    # bridge from the growth code is _refresh_gap_mins (end of every step).
    # weight_diff depends on s_prime, so it is recomputed per query.
    # ====================================================================

    def _refresh_gap_mins(self,
                         cl: ClusterStateJIT,
                         prev_n_logical: int) -> None:
        """
        Fold the logical-error null vectors appended since ``prev_n_logical``
        into cl's running minima (block and per observable); O(popcount) each.
        """
        new_zs    = cl.rref.Z_logical_errors[prev_n_logical:]
        new_flips = cl.rref.Z_logical_flips[prev_n_logical:]
        if not new_zs:
            return
        fault_map = cl.cluster_fault_idx_to_pcm_fault_idx
        weights   = self.weights_gap

        if cl.first_round_with_logical_error is None:
            cl.first_round_with_logical_error = self.current_round

        for z, flip in zip(new_zs, new_flips):
            h = z.bit_count()
            if h < cl.min_hamming:
                cl.min_hamming = h
            pw = 0.0
            m = z
            while m:
                k = (m & -m).bit_length() - 1
                pw += float(weights[fault_map[k]])
                m &= m - 1
            if pw < cl.min_prior_weight:
                cl.min_prior_weight = pw
            f = flip
            while f:
                l = (f & -f).bit_length() - 1
                if h < cl.min_hamming_obs[l]:
                    cl.min_hamming_obs[l] = h
                if pw < cl.min_prior_weight_obs[l]:
                    cl.min_prior_weight_obs[l] = pw
                f &= f - 1

    # ------------------------------------------------------------------
    # Public: compute_gap
    # ------------------------------------------------------------------
    def compute_gap(self,
                    gap_type:  str,
                    aggregate: str  = 'min',
                    normalize: bool = False,
                    asb:       bool = False) -> float:
        """
        Gap over the active valid clusters.

        gap_type: binary / hamming / prior_weight / weight_diff over the
        logical-error null vectors, or a simple gap (fault_prior_weight,
        fault_virtual_weight, num_check, num_fault) = 1 / aggregate of a running
        counter, so "discard if gap < threshold" applies to all.  aggregate:
        min / sum / max over clusters (ignored for binary).  normalize: divide a
        finite null-vector gap by sqrt(number of logical-error null vectors).
        asb: |weight_diff|.  Returns +inf when nothing qualifies, -inf only for
        binary with a logical error.
        """
        valid = [cl for cl in self.clusters if cl.active and cl.valid]

        if gap_type == 'binary':
            return self._gap_binary(valid)
        if gap_type == 'hamming':
            gap = self._gap_hamming(valid, aggregate)
        elif gap_type == 'prior_weight':
            gap = self._gap_prior_weight(valid, aggregate)
        elif gap_type == 'weight_diff':
            gap = self._gap_weight_diff(valid, aggregate, asb)
        elif gap_type == 'fault_prior_weight':
            gap = self._gap_fault_prior_weight(valid, aggregate)
        elif gap_type == 'fault_virtual_weight':
            gap = self._gap_fault_virtual_weight(valid, aggregate)
        elif gap_type == 'num_check':
            gap = self._gap_num_check(valid, aggregate)
        elif gap_type == 'num_fault':
            gap = self._gap_num_fault(valid, aggregate)
        else:
            raise ValueError(
                f"unknown gap_type {gap_type!r}; expected one of "
                f"'binary', 'hamming', 'prior_weight', 'weight_diff', "
                f"'fault_prior_weight', 'fault_virtual_weight', "
                f"'num_check', 'num_fault'"
            )

        is_simple = gap_type in {
            'fault_prior_weight', 'fault_virtual_weight',
            'num_check', 'num_fault',
        }
        if normalize and not is_simple and gap != float('inf') and gap != float('-inf'):
            n_total = sum(len(cl.rref.Z_logical_errors) for cl in valid)
            if n_total > 0:
                gap = gap / math.sqrt(n_total)
        return gap

    def compute_gap_per_obs(self,
                            gap_type:  str,
                            aggregate: str  = 'min',
                            normalize: bool = False) -> list[float]:
        """
        Per-observable gaps (length n_logical): entry l = compute_gap restricted
        to the null vectors flipping observable l (a vector counts for each
        observable it flips, so min(result) == compute_gap).  binary / hamming /
        prior_weight only; normalize uses the per-observable vector count.
        """
        valid = [cl for cl in self.clusters if cl.active and cl.valid]
        n = self.n_logical
        if gap_type == 'binary':
            return [float('-inf')
                    if any(cl.min_hamming_obs[l] < float('inf') for cl in valid)
                    else float('inf')
                    for l in range(n)]
        if gap_type == 'hamming':
            mins = [cl.min_hamming_obs for cl in valid]
        elif gap_type == 'prior_weight':
            mins = [cl.min_prior_weight_obs for cl in valid]
        else:
            raise NotImplementedError(
                f"compute_gap_per_obs supports 'binary', 'hamming', "
                f"'prior_weight'; got {gap_type!r}")
        out: list[float] = []
        for l in range(n):
            contribs = [m[l] for m in mins if m[l] < float('inf')]
            gap = self._aggregate(contribs, aggregate)
            if normalize and gap != float('inf'):
                n_l = sum(1 for cl in valid
                          for f in cl.rref.Z_logical_flips if (f >> l) & 1)
                if n_l > 0:
                    gap = gap / math.sqrt(n_l)
            out.append(gap)
        return out

    # ------------------------------------------------------------------
    # Per-gap-type helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _aggregate(contribs: list[float], aggregate: str) -> float:
        """min / sum / max of the per-cluster contributions; +inf when empty."""
        if not contribs:
            return float('inf')
        if aggregate == 'min':
            return float(min(contribs))
        if aggregate == 'sum':
            return float(sum(contribs))
        if aggregate == 'max':
            return float(max(contribs))
        raise ValueError(
            f"unknown aggregate {aggregate!r}; expected 'min', 'sum', or 'max'"
        )

    @staticmethod
    def _invert_raw_agg(raw_agg: float) -> float:
        """1 / raw simple-gap aggregate; +inf for no valid cluster or no
        absorbed fault."""
        if raw_agg == float('inf'):
            return float('inf')
        if raw_agg <= 0.0:
            return float('inf')
        return 1.0 / raw_agg

    def _gap_binary(self, valid: list[ClusterStateJIT]) -> float:
        """-inf if any active+valid cluster has any logical-error z, else +inf."""
        for cl in valid:
            if cl.min_hamming < float('inf'):
                return float('-inf')
        return float('inf')

    def _gap_hamming(self,
                     valid: list[ClusterStateJIT],
                     aggregate: str) -> float:
        contribs = [cl.min_hamming for cl in valid
                    if cl.min_hamming < float('inf')]
        return self._aggregate(contribs, aggregate)

    def _gap_prior_weight(self,
                          valid: list[ClusterStateJIT],
                          aggregate: str) -> float:
        contribs = [cl.min_prior_weight for cl in valid
                    if cl.min_prior_weight < float('inf')]
        return self._aggregate(contribs, aggregate)

    # ------------------------------------------------------------------
    # Simple gaps: 1 / aggregate of a non-decreasing per-cluster counter
    # ------------------------------------------------------------------
    def _gap_fault_prior_weight(self,
                                valid: list[ClusterStateJIT],
                                aggregate: str) -> float:
        raws = [cl.absorbed_weight_sum for cl in valid]
        return self._invert_raw_agg(self._aggregate(raws, aggregate))

    def _gap_fault_virtual_weight(self,
                                  valid: list[ClusterStateJIT],
                                  aggregate: str) -> float:
        raws = [cl.absorbed_max_vw for cl in valid]
        return self._invert_raw_agg(self._aggregate(raws, aggregate))

    def _gap_num_check(self,
                       valid: list[ClusterStateJIT],
                       aggregate: str) -> float:
        raws = [float(len(cl.check_nodes)) for cl in valid]
        return self._invert_raw_agg(self._aggregate(raws, aggregate))

    def _gap_num_fault(self,
                       valid: list[ClusterStateJIT],
                       aggregate: str) -> float:
        raws = [float(len(cl.fault_nodes)) for cl in valid]
        return self._invert_raw_agg(self._aggregate(raws, aggregate))

    def _gap_weight_diff(self,
                         valid: list[ClusterStateJIT],
                         aggregate: str,
                         asb: bool) -> float:
        """Per cluster: min over its null vectors of (signed or absolute)
        weight_diff(z, e1), e1 rebuilt from the current s_prime."""
        contribs: list[float] = []
        for cl in valid:
            if not cl.rref.Z_logical_errors:
                continue
            e1        = self._cluster_correction(cl)
            fault_map = cl.cluster_fault_idx_to_pcm_fault_idx
            weights   = self.weights_gap
            min_wd = float('inf')
            for z in cl.rref.Z_logical_errors:
                # weight of z outside e1 minus weight of z inside e1
                wd_pos = 0.0
                wd_neg = 0.0
                m = z
                while m:
                    k = (m & -m).bit_length() - 1
                    w = float(weights[fault_map[k]])
                    if (e1 >> k) & 1:
                        wd_neg += w
                    else:
                        wd_pos += w
                    m &= m - 1
                wd = wd_pos - wd_neg
                if asb:
                    wd = abs(wd)
                if wd < min_wd:
                    min_wd = wd
            contribs.append(min_wd)
        return self._aggregate(contribs, aggregate)

    def _cluster_correction(self, cl: ClusterStateJIT) -> int:
        """Pivot solution e1 as a bitstring: e1[pivot_map[i]] = s_prime[i]."""
        e1 = 0
        s_prime = cl.rref.s_prime
        for i, pm in enumerate(cl.rref.pivot_map):
            if pm is not None and (s_prime >> i) & 1:
                e1 |= 1 << pm
        return e1

    # ====================================================================
    # Diagnostics
    # ====================================================================

    def get_shot_stats(self) -> dict:
        """
        Finalise the shot (calls get_active_valid_clusters) and return the
        execution statistics; safe at any point for a partial snapshot.

          n_grow_one_step                   growth steps this shot
          max_active_invalid                peak active and not valid clusters
                                            (paused included), after seeding
          max_growing                       peak clusters grown in one loop pass
          max_total_heap_size               peak sum of heap sizes (stale entries
                                            included), end of each step
          n_active_valid_clusters           final active valid clusters
          n_total_clusters                  clusters ever seeded
          n_total_logical_errors            logical-error null vectors in the
                                            active valid clusters
          n_clusters_with_logical_error     active valid clusters with one
          max_cluster_check_nodes           peak check nodes of one cluster
          max_cluster_fault_nodes           peak fault nodes of one cluster
          max_cluster_candidate_fault_nodes peak len(dist) of one cluster
          max_cluster_boundary_check_nodes  peak currently-boundary checks;
                                            None unless track_boundary
          first_round_logical_error_anywhere   earliest such round, or None
          per_cluster_first_round_logical_error {id: round | None}, active only
          current_round, total_rounds
        """
        self.get_active_valid_clusters()

        valid_clusters = list(self.active_valid_clusters.values())

        first_le_rounds = [
            cl.first_round_with_logical_error
            for cl in self.clusters
            if cl.first_round_with_logical_error is not None
        ]

        max_cluster_check_nodes = (
            max((len(cl.check_nodes) for cl in self.clusters), default=0)
        )
        max_cluster_fault_nodes = (
            max((len(cl.fault_nodes) for cl in self.clusters), default=0)
        )
        max_cluster_candidate_fault_nodes = (
            max((len(cl.dist) for cl in self.clusters), default=0)
        )
        if self.track_boundary:
            max_cluster_boundary_check_nodes: Optional[int] = max(
                (cl.peak_boundary_check_nodes for cl in self.clusters),
                default=0,
            )
        else:
            max_cluster_boundary_check_nodes = None

        return {
            'n_grow_one_step'                      : self.n_grow_one_step,
            'max_active_invalid'                   : self.max_active_invalid,
            'max_growing'                          : self.max_growing,
            'max_total_heap_size'                  : self.max_total_heap_size,

            'n_active_valid_clusters'              : len(valid_clusters),
            'n_total_clusters'                     : len(self.clusters),
            'n_total_logical_errors'               : sum(
                cl.rref.n_logical_errors for cl in valid_clusters
            ),
            'n_clusters_with_logical_error'        : sum(
                1 for cl in valid_clusters
                if cl.rref.n_logical_errors > 0
            ),
            'max_cluster_check_nodes'              : max_cluster_check_nodes,
            'max_cluster_fault_nodes'              : max_cluster_fault_nodes,
            'max_cluster_candidate_fault_nodes'    : max_cluster_candidate_fault_nodes,
            'max_cluster_boundary_check_nodes'     : max_cluster_boundary_check_nodes,

            'first_round_logical_error_anywhere'   : (
                min(first_le_rounds) if first_le_rounds else None
            ),
            'per_cluster_first_round_logical_error': {
                cl.cluster_id: cl.first_round_with_logical_error
                for cl in self.clusters
                if cl.active
            },

            'current_round'                        : self.current_round,
            'total_rounds'                         : self._total_rounds,
        }
