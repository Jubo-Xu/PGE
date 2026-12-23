"""
clustering_jit_hardware.py - golden model of the v1 hardware clustering (grow block + RREF).

Same driver-facing API as clustering_jit.ClusteringJIT (begin_shot /
feed_round / compute_gap / get_active_valid_clusters / get_shot_stats, runs
under drivers.sync.run_sync) with the hardware algorithm inside: a global dp
table per check (min virtual weight of an absorbed adjacent fault, 0 at a
seed), candidates vw(j) = min over boundary checks c of vw_add(dp[c], w_j)
read from each check's fault list sorted by (weight, id) through a per-check
availability mask (first m available entries are exact), the m = bits_per_step
smallest by (vw, id); per-cluster IncrementalRREFHardware with the direct
prior-weight gap; QuantConfig fixed point (float mode = reference).
Streaming: commit-then-pause (connecting faults always commit, paused partners
are merged and their wake round inherited, only future faults are dropped),
the grown cluster survives a merge, cluster ids = creation order = hardware
slots.  No logical check nodes (obs_det_type=None).  Gap types: binary,
prior_weight and the four simple gaps; hamming / weight_diff raise.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Ensure same-folder imports work regardless of how this file is invoked.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from incremental_rref_hardware import IncrementalRREFHardware  # type: ignore
from quantization_hardware import QuantConfig, Number           # type: ignore


# ---------------------------------------------------------------------------
# Cluster state
# ---------------------------------------------------------------------------

class ClusterStateJITHardware:
    """One growing cluster: ClusterStateJIT without the heap (dp and availability
    are engine state) and without the gap mins (owned by rref.min_gap)."""

    __slots__ = (
        'cluster_id', 'seed_check', 'active', 'valid',
        'fault_nodes', 'check_nodes', 'boundary_check_nodes', 'enclosed_syndromes',
        'cluster_check_idx_to_pcm_check_idx', 'pcm_check_idx_to_cluster_check_idx',
        'cluster_fault_idx_to_pcm_fault_idx',
        'rref',
        # Overgrow
        'overgrow_budget',
        # JIT streaming
        'paused', 'unblock_round',
        # Simple-gap running counters (gap / vw domains).
        'absorbed_weight_sum', 'absorbed_max_vw',
        # Diagnostics
        'first_round_with_logical_error',
        'peak_boundary_check_nodes',
        'n_absorbed_clusters',   # clusters merged into this one, transitive
    )

    def __init__(self, cluster_id: int, n_logical: int,
                 quant: QuantConfig) -> None:
        self.cluster_id = cluster_id
        self.seed_check: int = -1        # set by _init_each_cluster
        self.active: bool = True
        self.valid:  bool = False

        self.fault_nodes:          set[int] = set()
        self.check_nodes:          set[int] = set()
        self.boundary_check_nodes: set[int] = set()
        self.enclosed_syndromes:   set[int] = set()

        self.cluster_check_idx_to_pcm_check_idx: list[int]      = []
        self.pcm_check_idx_to_cluster_check_idx: dict[int, int] = {}
        self.cluster_fault_idx_to_pcm_fault_idx: list[int]      = []

        self.rref: IncrementalRREFHardware = IncrementalRREFHardware(
            n_logical=n_logical, quant=quant,
        )

        # Overgrow: -1 = not yet syndrome-valid; > 0 = steps remaining; 0 = valid.
        self.overgrow_budget: int = -1

        self.paused: bool = False
        self.unblock_round: int = -1

        self.absorbed_weight_sum: Number = quant.zero_weight   # gap domain
        self.absorbed_max_vw:     Number = quant.zero_weight   # vw domain

        self.first_round_with_logical_error: Optional[int] = None
        self.peak_boundary_check_nodes: int = 0
        self.n_absorbed_clusters: int = 0


# ---------------------------------------------------------------------------
# ClusteringJITHardware
# ---------------------------------------------------------------------------

class ClusteringJITHardware:
    """
    Hardware-model streaming clustering (see the module header).

    pcm: ParityCheckMatricesJIT-like (H, L, error_data, time_round,
    total_rounds; no logical check nodes).  quant: None = float mode.
    debug_scan_check: assert the mask scan equals a brute-force scan and the
    ownership invariant after every selection (tests).  track_t_occupancy:
    sample popcount(T) after every add_columns for the occupancy stats
    (O(rows) per transaction; off -> those stats read None).
    """

    # Gap types for which compute_gap_per_obs is available.
    PER_OBS_GAP_TYPES = ('binary', 'prior_weight')

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, pcm,
                 quant: Optional[QuantConfig] = None,
                 debug_scan_check: bool = False,
                 track_t_occupancy: bool = False) -> None:
        self.pcm     = pcm
        self.quant: QuantConfig = quant if quant is not None else QuantConfig.float64()
        self.debug_scan_check = debug_scan_check
        self.track_t_occupancy = track_t_occupancy
        self.n_det   = int(pcm.H.shape[0])
        self.n_fault = int(pcm.H.shape[1])

        n_lcn = int(getattr(pcm, 'n_logical_check_nodes', 0))
        if n_lcn > 0:
            raise ValueError(
                f"ClusteringJITHardware does not support logical check "
                f"nodes (got {n_lcn}); build the DEM with obs_det_type=None."
            )

        if hasattr(pcm, 'L') and pcm.L is not None:
            self.n_logical = int(pcm.L.shape[0])
        else:
            self.n_logical = 0

        if not hasattr(pcm, 'time_round'):
            raise ValueError(
                "ClusteringJITHardware requires a pcm with time_round "
                "(use ParityCheckMatricesJIT.from_DEM)."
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

        self.check_to_faults, self.fault_to_checks, self.weights_raw = \
            self._build_adjacency()

        # Quantized once: weights_gap (weight domain, RREF w_new),
        # weights_cluster_vw (vw domain, candidate generation).
        self.weights_gap: list[Number] = [
            self.quant.quantize_weight(float(w)) for w in self.weights_raw
        ]
        self._cluster_weight_mode: str = 'real'
        self.weights_cluster_vw: list[Number] = [
            self.quant.weight_to_vw(w) for w in self.weights_gap
        ]

        # Per-check fault lists sorted by (w_cluster, id) and the reverse
        # index entry_pos[j] = [(c, position), ...] for the availability clears.
        self.sorted_check_to_faults: list[list[int]] = []
        self.entry_pos: list[list[tuple[int, int]]] = []
        self._rebuild_sorted_adjacency()

        # Per-fault L-column bitmask: bit l of L_col_bits[j] = L[l, j].
        L = pcm.L if self.n_logical > 0 else None
        self.L_col_bits: list[int] = [0] * self.n_fault
        if L is not None:
            for l in range(self.n_logical):
                for j in np.nonzero(L[l])[0]:
                    self.L_col_bits[int(j)] |= 1 << l

        self.ready_round: np.ndarray = self._compute_ready_round()

        self.detectors_in_round: list[list[int]] = [
            [] for _ in range(self._total_rounds)
        ]
        for c in range(self.n_det):
            t = int(self.time_round[c])
            if 0 <= t < self._total_rounds:
                self.detectors_in_round[t].append(c)

        # Per-shot state (initialised by begin_shot).
        self.syndrome: np.ndarray = np.zeros(self.n_det, dtype=np.uint8)
        self.current_round: int = -1
        self.global_check_membership: list[Optional[ClusterStateJITHardware]] = \
            [None] * self.n_det
        self.global_fault_membership: list[Optional[ClusterStateJITHardware]] = \
            [None] * self.n_fault
        self.clusters: list[ClusterStateJITHardware] = []
        self.paused_buckets: list[list[ClusterStateJITHardware]] = []

        # Global dp table and availability masks (engine state, merge-invariant).
        self.dp: list[Number] = [self.quant.vw_inf] * self.n_det
        self.avail_mask: list[int] = [0] * self.n_det

        # Diagnostic: vw at which each fault was absorbed (per shot).
        self.absorb_vw: dict[int, Number] = {}

        self.active_valid_clusters: dict[int, ClusterStateJITHardware] = {}

        # Tunables (pinned per shot by begin_shot).
        self.over_grow_step: int = 0
        self.bits_per_step:  int = 1

    # ------------------------------------------------------------------
    # PCM adjacency + derived tables
    # ------------------------------------------------------------------
    def _build_adjacency(self):
        """Build check<->fault adjacency and raw float weights."""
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

    def _rebuild_sorted_adjacency(self) -> None:
        w = self.weights_cluster_vw
        self.sorted_check_to_faults = [
            sorted(faults, key=lambda j: (w[j], j))
            for faults in self.check_to_faults
        ]
        self.entry_pos = [[] for _ in range(self.n_fault)]
        for c, lst in enumerate(self.sorted_check_to_faults):
            for pos, j in enumerate(lst):
                self.entry_pos[j].append((c, pos))

    def configure_clustering_weights(self, mode: str = 'real') -> None:
        """Switch the growth weights ('real' or 'ones'); gap weights unchanged.
        Call before begin_shot (re-sorts the per-check adjacency rows)."""
        if mode == 'real':
            self.weights_cluster_vw = [
                self.quant.weight_to_vw(w) for w in self.weights_gap
            ]
        elif mode == 'ones':
            one = self.quant.weight_to_vw(self.quant.quantize_weight(1.0))
            self.weights_cluster_vw = [one] * self.n_fault
        else:
            raise ValueError(f"mode must be 'real' or 'ones'; got {mode!r}")
        self._cluster_weight_mode = mode
        self._rebuild_sorted_adjacency()

    def _compute_ready_round(self) -> np.ndarray:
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
        """Reset per-shot state and pin the tunables (ClusteringJIT.begin_shot
        contract); track_boundary is ignored, the boundary peak is always tracked."""
        if bits_per_step < 1:
            raise ValueError(f"bits_per_step must be >= 1, got {bits_per_step}")
        self.over_grow_step = over_grow_step
        self.bits_per_step  = bits_per_step

        self.syndrome = np.zeros(self.n_det, dtype=np.uint8)
        self.current_round = -1
        self.global_check_membership = [None] * self.n_det
        self.global_fault_membership = [None] * self.n_fault
        self.clusters = []
        self._next_cluster_id = 0
        self.paused_buckets = [[] for _ in range(self._total_rounds)]
        self.dp = [self.quant.vw_inf] * self.n_det
        self.avail_mask = [
            (1 << len(self.sorted_check_to_faults[c])) - 1
            for c in range(self.n_det)
        ]
        self.absorb_vw = {}
        self.active_valid_clusters = {}

        # Diagnostics.
        self.n_grow_one_step:              int = 0
        self.max_active_invalid:           int = 0
        self.max_growing:                  int = 0
        self.max_boundary_scan_candidates: int = 0

        # RREF-interface sizing peaks (meaning: get_shot_stats).
        self.n_add_columns_calls:             int = 0
        self.max_new_fault_columns_per_add:   int = 0
        self.max_new_check_rows_per_add:      int = 0
        self.max_column_length_per_add:       int = 0
        self.max_clusters_per_merge:          int = 0
        self.max_absorbed_check_rows_per_merge: int = 0

        # T-matrix occupancy (opt-in), sampled after every add_columns since
        # popcount(T) is not monotone.
        self.max_t_ones_per_cluster:  int = 0
        self.max_t_ones_per_column:   int = 0
        self.t_ones_at_max_rref_rows: int = 0
        self._t_rows_at_peak:         int = 0   # internal pairing key

        # Pooled RREF storage: sums over the active clusters, maximised over steps.
        self.max_total_t_elements:       int = 0
        self.max_total_t_pivot_elements: int = 0
        self.max_total_rref_rows:        int = 0

    def feed_round(self, k: int, syndrome: np.ndarray) -> None:
        """Advance to round k (ClusteringJIT semantics): wake, seed, grow to quiescence."""
        if k <= self.current_round:
            raise ValueError(
                f"feed_round requires k > current_round; "
                f"got k={k}, current_round={self.current_round}"
            )
        self.syndrome = np.asarray(syndrome, dtype=np.uint8)

        for r in range(self.current_round + 1, k + 1):
            if 0 <= r < len(self.paused_buckets):
                for cl in self.paused_buckets[r]:
                    if cl.paused and cl.unblock_round == r:
                        cl.paused = False
                self.paused_buckets[r] = []

            if 0 <= r < len(self.detectors_in_round):
                for c in self.detectors_in_round[r]:
                    if self.syndrome[c] and self.global_check_membership[c] is None:
                        cl = self._init_each_cluster(c)
                        self.clusters.append(cl)

        self.current_round = k

        n_active_invalid = sum(
            1 for cl in self.clusters if cl.active and not cl.valid
        )
        if n_active_invalid > self.max_active_invalid:
            self.max_active_invalid = n_active_invalid

        self._run_outer_loop()

    # ------------------------------------------------------------------
    # Outer growth loop
    # ------------------------------------------------------------------
    def _run_outer_loop(self) -> None:
        invalid = [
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
    def _init_each_cluster(self, seed: int) -> ClusterStateJITHardware:
        # Cluster id = creation order = hardware slot.
        cl = ClusterStateJITHardware(self._next_cluster_id, self.n_logical,
                                     self.quant)
        self._next_cluster_id += 1
        cl.seed_check = seed
        cl.check_nodes.add(seed)
        cl.boundary_check_nodes.add(seed)
        cl.enclosed_syndromes.add(seed)
        self.global_check_membership[seed] = cl
        if self.quant.zero_weight < self.dp[seed]:
            self.dp[seed] = self.quant.zero_weight
        cl.peak_boundary_check_nodes = 1
        return cl

    # ------------------------------------------------------------------
    # Candidate generation: availability-mask scan
    # ------------------------------------------------------------------
    def _select_candidates(self, cl: ClusterStateJITHardware
                           ) -> list[tuple[Number, int]]:
        """The m smallest (vw, j) over the first m available entries of every
        boundary check (vw = vw_add(dp[c], w_j), min per fault), sorted."""
        m = self.bits_per_step
        best: dict[int, Number] = {}
        dp = self.dp
        weights = self.weights_cluster_vw
        vw_add = self.quant.vw_add

        for c in cl.boundary_check_nodes:
            mask = self.avail_mask[c]
            if mask == 0:
                continue
            lst = self.sorted_check_to_faults[c]
            dpc = dp[c]
            got = 0
            while mask and got < m:
                pos = (mask & -mask).bit_length() - 1
                mask &= mask - 1
                j = lst[pos]
                vw = vw_add(dpc, weights[j])
                prev = best.get(j)
                if prev is None or vw < prev:
                    best[j] = vw
                got += 1

        if len(best) > self.max_boundary_scan_candidates:
            self.max_boundary_scan_candidates = len(best)

        selected = sorted(((vw, j) for j, vw in best.items()))[:m]

        if self.debug_scan_check:
            self._assert_matches_full_scan(cl, selected)

        return selected

    def _assert_matches_full_scan(self, cl: ClusterStateJITHardware,
                                  selected: list[tuple[Number, int]]) -> None:
        """Brute-force reference scan over every fault of every boundary check;
        also asserts the ownership invariant."""
        m = self.bits_per_step
        best: dict[int, Number] = {}
        gfm = self.global_fault_membership
        for c in cl.boundary_check_nodes:
            dpc = self.dp[c]
            for j in self.check_to_faults[c]:
                owner = gfm[j]
                if owner is not None:
                    assert owner is cl, (
                        f"invariant violated: fault {j} in check {c}'s list "
                        f"absorbed by a different cluster"
                    )
                    continue
                vw = self.quant.vw_add(dpc, self.weights_cluster_vw[j])
                prev = best.get(j)
                if prev is None or vw < prev:
                    best[j] = vw
        reference = sorted(((vw, j) for j, vw in best.items()))[:m]
        assert selected == reference, (
            f"mask scan != full scan for cluster {cl.cluster_id}:\n"
            f"  mask: {selected}\n  full: {reference}"
        )

    # ------------------------------------------------------------------
    # Build L_rows_new from the precomputed per-fault L bitmasks
    # ------------------------------------------------------------------
    def _build_L_rows_new(self, fault_globals: list[int]) -> Optional[list[int]]:
        if self.n_logical == 0:
            return None
        L_rows_new = [0] * self.n_logical
        for k, j in enumerate(fault_globals):
            bits = self.L_col_bits[j]
            while bits:
                l = (bits & -bits).bit_length() - 1
                L_rows_new[l] |= 1 << k
                bits &= bits - 1
        return L_rows_new

    # ------------------------------------------------------------------
    # RREF-interface sizing instrumentation
    # ------------------------------------------------------------------
    def _record_add_columns_dims(self, n_cols: int, n_new: int,
                                 col_len: int) -> None:
        """Record one add_columns transaction: n_cols new fault columns, n_new
        new check rows, col_len = rows before the call + n_new."""
        self.n_add_columns_calls += 1
        if n_cols > self.max_new_fault_columns_per_add:
            self.max_new_fault_columns_per_add = n_cols
        if n_new > self.max_new_check_rows_per_add:
            self.max_new_check_rows_per_add = n_new
        if col_len > self.max_column_length_per_add:
            self.max_column_length_per_add = col_len

    def _sample_total_rref_storage(self) -> None:
        """Sample the pooled RREF storage over the active clusters at the end of
        a step: sum R_c, sum R_c^2, sum r_c * R_c (r_c = pivot rows)."""
        total_rows = 0
        total_sq   = 0
        total_piv  = 0
        for cl in self.clusters:
            if not cl.active:
                continue
            R = cl.rref.n_checks
            if R == 0:
                continue
            total_rows += R
            total_sq   += R * R
            total_piv  += (R - cl.rref.b.bit_count()) * R

        if total_rows > self.max_total_rref_rows:
            self.max_total_rref_rows = total_rows
        if total_sq > self.max_total_t_elements:
            self.max_total_t_elements = total_sq
        if total_piv > self.max_total_t_pivot_elements:
            self.max_total_t_pivot_elements = total_piv

    def _sample_t_occupancy(self, rref) -> None:
        """Sample popcount(T) of one cluster after an add_columns (opt-in)."""
        if not self.track_t_occupancy:
            return
        ones = 0
        col_peak = 0
        for col in rref.T_cols:
            pc = col.bit_count()
            ones += pc
            if pc > col_peak:
                col_peak = pc
        if ones > self.max_t_ones_per_cluster:
            self.max_t_ones_per_cluster = ones
        if col_peak > self.max_t_ones_per_column:
            self.max_t_ones_per_column = col_peak
        # Pair the ones-count with the widest T seen (density at the row capacity).
        rows = rref.n_checks
        if (rows > self._t_rows_at_peak
                or (rows == self._t_rows_at_peak
                    and ones > self.t_ones_at_max_rref_rows)):
            self._t_rows_at_peak = rows
            self.t_ones_at_max_rref_rows = ones

    # ------------------------------------------------------------------
    # Absorption bookkeeping shared by add/merge paths
    # ------------------------------------------------------------------
    def _register_absorbed_fault(self, cl: ClusterStateJITHardware,
                                 vw: Number, j: int) -> None:
        """Membership, counters, dp min-update and availability clears for one absorbed fault."""
        cl.fault_nodes.add(j)
        cl.cluster_fault_idx_to_pcm_fault_idx.append(j)
        self.global_fault_membership[j] = cl
        self.absorb_vw[j] = vw
        cl.absorbed_weight_sum = self.quant.gap_add(
            cl.absorbed_weight_sum,
            self.quant.weight_to_gap(self.weights_gap[j]),
        )
        if vw > cl.absorbed_max_vw:
            cl.absorbed_max_vw = vw
        # dp always min-compares (needed for bits_per_step > 1).
        for c in self.fault_to_checks[j]:
            if vw < self.dp[c]:
                self.dp[c] = vw
        for c, pos in self.entry_pos[j]:
            self.avail_mask[c] &= ~(1 << pos)

    # ------------------------------------------------------------------
    # Boundary maintenance: demotion after absorption (always on)
    # ------------------------------------------------------------------
    def _update_boundary_after_absorb(self,
                                      cl: ClusterStateJITHardware,
                                      newly_absorbed) -> None:
        """Drop boundary checks whose adjacent faults are all absorbed; sample the peak."""
        gfm = self.global_fault_membership
        boundary = cl.boundary_check_nodes

        candidates: set[int] = set()
        for j in newly_absorbed:
            for c in self.fault_to_checks[j]:
                if c in boundary:
                    candidates.add(c)

        for c in candidates:
            if all(gfm[k] is cl for k in self.check_to_faults[c]):
                boundary.discard(c)

        size = len(boundary)
        if size > cl.peak_boundary_check_nodes:
            cl.peak_boundary_check_nodes = size

    # ------------------------------------------------------------------
    # Batch add of free faults
    # ------------------------------------------------------------------
    def _add_fault_batch(self,
                         cl: ClusterStateJITHardware,
                         faults: list[tuple[Number, int]]) -> None:
        if not faults:
            return

        syndrome = self.syndrome
        gcm = self.global_check_membership

        # New RREF check rows over all faults, in discovery order.
        all_new_for_rref: list[int] = []
        seen_new: set[int] = set()
        for _, j in faults:
            for c in self.fault_to_checks[j]:
                if c not in cl.pcm_check_idx_to_cluster_check_idx and c not in seen_new:
                    all_new_for_rref.append(c)
                    seen_new.add(c)

        n_existing = cl.rref.n_checks
        for offset, c in enumerate(all_new_for_rref):
            cl.pcm_check_idx_to_cluster_check_idx[c] = n_existing + offset
            cl.cluster_check_idx_to_pcm_check_idx.append(c)
            if c not in cl.check_nodes:
                cl.check_nodes.add(c)
                cl.boundary_check_nodes.add(c)
                gcm[c] = cl

        n_full = n_existing + len(all_new_for_rref)
        columns: list[np.ndarray] = []
        for _, j in faults:
            h_j = np.zeros(n_full, dtype=np.uint8)
            for c in self.fault_to_checks[j]:
                h_j[cl.pcm_check_idx_to_cluster_check_idx[c]] = 1
            columns.append(h_j)

        s_extra = (
            np.array([syndrome[c] for c in all_new_for_rref], dtype=np.uint8)
            if all_new_for_rref else None
        )

        fault_globals = [j for _, j in faults]
        L_rows_new = self._build_L_rows_new(fault_globals)
        w_new = [self.weights_gap[j] for j in fault_globals]

        self._record_add_columns_dims(
            n_cols=len(faults), n_new=len(all_new_for_rref), col_len=n_full,
        )
        cl.rref.add_columns(columns, s_extra,
                            L_rows_new=L_rows_new, w_new=w_new)
        self._sample_t_occupancy(cl.rref)

        for vw, j in faults:
            self._register_absorbed_fault(cl, vw, j)

        self._update_boundary_after_absorb(cl, fault_globals)

    # ------------------------------------------------------------------
    # Batch commit: structural merge + ONE add_columns, selection order
    # ------------------------------------------------------------------
    def _commit_batch(self, cl: ClusterStateJITHardware,
                      merge_set: set[ClusterStateJITHardware],
                      faults: list[tuple[Number, int]]
                      ) -> ClusterStateJITHardware:
        """The step's single commit: structural merge of the collision partners,
        then one add_columns with every absorbed fault in selection order."""
        if merge_set:
            cl = self._merge_structural(cl, merge_set)
        if faults:
            self._add_fault_batch(cl, faults)
        return cl

    def _merge_structural(self, cl: ClusterStateJITHardware,
                          others: set[ClusterStateJITHardware]
                          ) -> ClusterStateJITHardware:
        """Fuse the collision partners into cl (block-diagonal RREF concat plus
        bookkeeping, no fault columns); cl, the cluster being grown, survives."""
        gcm = self.global_check_membership
        gfm = self.global_fault_membership

        # Partners id-sorted only for a deterministic concat order.
        larger  = cl
        smaller = sorted((o for o in others if o.active),
                         key=lambda c: c.cluster_id)
        all_involved = [larger] + smaller

        if len(all_involved) > self.max_clusters_per_merge:
            self.max_clusters_per_merge = len(all_involved)
        rows_absorbed = sum(o.rref.n_checks for o in smaller)
        if rows_absorbed > self.max_absorbed_check_rows_per_merge:
            self.max_absorbed_check_rows_per_merge = rows_absorbed

        unified_check_list: list[int]      = list(larger.cluster_check_idx_to_pcm_check_idx)
        unified_check_map:  dict[int, int] = dict(larger.pcm_check_idx_to_cluster_check_idx)
        offset = larger.rref.n_checks
        merged_rref = larger.rref

        for other in smaller:
            for c, local in other.pcm_check_idx_to_cluster_check_idx.items():
                unified_check_map[c] = offset + local
            unified_check_list.extend(other.cluster_check_idx_to_pcm_check_idx)
            merged_rref = IncrementalRREFHardware.merge(
                merged_rref, other.rref, connecting_edges=[],
            )
            offset += other.rref.n_checks

        larger.rref = merged_rref
        larger.cluster_check_idx_to_pcm_check_idx = unified_check_list
        larger.pcm_check_idx_to_cluster_check_idx = unified_check_map

        for other in smaller:
            for j2 in other.cluster_fault_idx_to_pcm_fault_idx:
                larger.fault_nodes.add(j2)
                larger.cluster_fault_idx_to_pcm_fault_idx.append(j2)
                gfm[j2] = larger
            for c in other.check_nodes:
                larger.check_nodes.add(c)
                gcm[c] = larger
            for c in other.boundary_check_nodes:
                larger.boundary_check_nodes.add(c)
            for s in other.enclosed_syndromes:
                larger.enclosed_syndromes.add(s)
            larger.absorbed_weight_sum = self.quant.gap_add(
                larger.absorbed_weight_sum, other.absorbed_weight_sum,
            )
            if other.absorbed_max_vw > larger.absorbed_max_vw:
                larger.absorbed_max_vw = other.absorbed_max_vw
            if other.first_round_with_logical_error is not None:
                if (larger.first_round_with_logical_error is None
                        or other.first_round_with_logical_error
                        < larger.first_round_with_logical_error):
                    larger.first_round_with_logical_error = \
                        other.first_round_with_logical_error
            if other.peak_boundary_check_nodes > larger.peak_boundary_check_nodes:
                larger.peak_boundary_check_nodes = other.peak_boundary_check_nodes
            larger.n_absorbed_clusters += other.n_absorbed_clusters + 1
            other.active = False

        # Boundary sweep over the faults that changed hands.
        newly_absorbed: list[int] = []
        for other in smaller:
            newly_absorbed.extend(other.cluster_fault_idx_to_pcm_fault_idx)
        self._update_boundary_after_absorb(larger, newly_absorbed)

        return larger

    # ------------------------------------------------------------------
    # Pause (commit-then-pause: self-pause only, no cascade)
    # ------------------------------------------------------------------
    def _pause_until(self, cl: ClusterStateJITHardware,
                     unblock_round: int) -> None:
        # cl was unpaused on entry: exactly one bucket entry per paused cluster.
        cl.paused = True
        cl.unblock_round = unblock_round
        self.paused_buckets[unblock_round].append(cl)

    # ------------------------------------------------------------------
    # Cluster validity
    # ------------------------------------------------------------------
    def _cluster_syndrome_valid(self, cl: ClusterStateJITHardware) -> bool:
        """Syndrome-valid; a cluster with no fault is never valid (the seed row
        enters the RREF only with the first fault; hardware: no verdict yet)."""
        return bool(cl.fault_nodes) and cl.rref.is_valid()

    # ------------------------------------------------------------------
    # Growth step
    # ------------------------------------------------------------------
    def _grow_one_step(self, cl: ClusterStateJITHardware
                       ) -> ClusterStateJITHardware:
        """One growth step: select, classify, commit (merge + absorb), pause, over-grow countdown."""
        self.n_grow_one_step += 1

        gcm = self.global_check_membership
        ready_round = self.ready_round
        current_round = self.current_round

        selected = self._select_candidates(cl)

        absorb_faults: list[tuple[Number, int]]     = []   # selection order
        merge_set:     set[ClusterStateJITHardware] = set()
        pause_unblock_round: int = -1   # -1 => no pause

        for vw, j in selected:
            # Future fault: the only kind not absorbed; the cluster pauses after the commit.
            if ready_round[j] > current_round:
                pause_unblock_round = max(
                    pause_unblock_round, int(ready_round[j])
                )
                continue

            colliding: set[ClusterStateJITHardware] = set()
            for c in self.fault_to_checks[j]:
                owner = gcm[c]
                if owner is not None and owner is not cl:
                    colliding.add(owner)

            if colliding:
                # Connecting fault: merge now, paused partners included (wake round inherited).
                for o in colliding:
                    if o.paused and o.unblock_round > pause_unblock_round:
                        pause_unblock_round = o.unblock_round
                merge_set.update(colliding)
            absorb_faults.append((vw, j))

        # Termination guard: invalid, unpaused and nothing to scan can never
        # progress (syndrome not in the image).  A valid cluster draining its
        # over-grow budget on an exhausted component is fine.
        if (not selected and pause_unblock_round < 0 and not cl.paused
                and not self._cluster_syndrome_valid(cl)):
            raise RuntimeError(
                f"cluster {cl.cluster_id} cannot become valid: candidate "
                f"scan is empty but syndrome is not in image(H_cluster). "
                f"Input syndrome is inconsistent with the PCM."
            )

        pre_n_le = (
            cl.rref.n_logical_errors
            + sum(o.rref.n_logical_errors for o in merge_set)
        )

        cl = self._commit_batch(cl, merge_set, absorb_faults)

        if (cl.rref.n_logical_errors > pre_n_le
                and cl.first_round_with_logical_error is None):
            cl.first_round_with_logical_error = self.current_round

        if pause_unblock_round >= 0:
            self._pause_until(cl, pause_unblock_round)

        is_neutral = self._cluster_syndrome_valid(cl)
        if not is_neutral:
            cl.overgrow_budget = -1
        elif cl.overgrow_budget < 0:
            cl.overgrow_budget = self.over_grow_step
        elif cl.overgrow_budget > 0:
            cl.overgrow_budget -= 1

        cl.valid = (cl.overgrow_budget == 0)

        self._sample_total_rref_storage()

        return cl

    # ------------------------------------------------------------------
    # Finalisation
    # ------------------------------------------------------------------
    def get_active_valid_clusters(self) -> None:
        self.active_valid_clusters = {
            cl.cluster_id: cl
            for cl in self.clusters
            if cl.active and cl.valid
        }

    @property
    def active_clusters(self) -> list[ClusterStateJITHardware]:
        return [cl for cl in self.clusters if cl.active]

    # ====================================================================
    # Gap computation (read-only: rref.min_gap is maintained inline)
    # ====================================================================

    def compute_gap(self,
                    gap_type:  str,
                    aggregate: str  = 'min',
                    normalize: bool = False,
                    asb:       bool = False) -> float:
        """Block gap in float nats over the active valid clusters
        (ClusteringJIT.compute_gap conventions; hamming / weight_diff unsupported)."""
        valid = [cl for cl in self.clusters if cl.active and cl.valid]

        if gap_type == 'binary':
            for cl in valid:
                if cl.rref.has_logical_error:
                    return float('-inf')
            return float('inf')

        if gap_type == 'prior_weight':
            contribs = [cl.rref.min_gap for cl in valid
                        if cl.rref.has_logical_error]
            gap = self.quant.gap_to_float(
                self._aggregate_gap_domain(contribs, aggregate)
            )
        elif gap_type == 'fault_prior_weight':
            raws = [self.quant.gap_to_float(cl.absorbed_weight_sum)
                    for cl in valid]
            gap = self._invert_raw_agg(self._aggregate_float(raws, aggregate))
        elif gap_type == 'fault_virtual_weight':
            raws = [self.quant.vw_to_float(cl.absorbed_max_vw)
                    for cl in valid]
            gap = self._invert_raw_agg(self._aggregate_float(raws, aggregate))
        elif gap_type == 'num_check':
            raws = [float(len(cl.check_nodes)) for cl in valid]
            gap = self._invert_raw_agg(self._aggregate_float(raws, aggregate))
        elif gap_type == 'num_fault':
            raws = [float(len(cl.fault_nodes)) for cl in valid]
            gap = self._invert_raw_agg(self._aggregate_float(raws, aggregate))
        elif gap_type in ('hamming', 'weight_diff'):
            raise NotImplementedError(
                f"gap_type {gap_type!r} requires null-space vectors, which "
                f"the v1 hardware model does not construct "
                f"(supported: binary, prior_weight, fault_prior_weight, "
                f"fault_virtual_weight, num_check, num_fault)"
            )
        else:
            raise ValueError(
                f"unknown gap_type {gap_type!r}; expected one of 'binary', "
                f"'prior_weight', 'fault_prior_weight', "
                f"'fault_virtual_weight', 'num_check', 'num_fault'"
            )

        is_simple = gap_type in {
            'fault_prior_weight', 'fault_virtual_weight',
            'num_check', 'num_fault',
        }
        if normalize and not is_simple and gap not in (float('inf'), float('-inf')):
            n_total = sum(cl.rref.n_logical_errors for cl in valid)
            if n_total > 0:
                gap = gap / math.sqrt(n_total)
        return gap

    def compute_gap_per_obs(self,
                            gap_type:  str,
                            aggregate: str  = 'min',
                            normalize: bool = False) -> list[float]:
        """Per-observable gaps (float nats; entry l over the null vectors flipping
        l), binary and prior_weight only; normalize divides by sqrt(count of l)."""
        valid = [cl for cl in self.clusters if cl.active and cl.valid]
        n = self.n_logical
        if gap_type == 'binary':
            mask = 0
            for cl in valid:
                mask |= cl.rref.logical_error_mask
            return [float('-inf') if (mask >> l) & 1 else float('inf')
                    for l in range(n)]
        if gap_type != 'prior_weight':
            raise NotImplementedError(
                f"compute_gap_per_obs supports 'binary' and 'prior_weight' in "
                f"the hardware model; got {gap_type!r}")
        out: list[float] = []
        for l in range(n):
            contribs = [cl.rref.min_gap_obs[l] for cl in valid
                        if cl.rref.n_logical_errors_obs[l] > 0]
            gap = self.quant.gap_to_float(
                self._aggregate_gap_domain(contribs, aggregate))
            if normalize and gap != float('inf'):
                n_l = sum(cl.rref.n_logical_errors_obs[l] for cl in valid)
                if n_l > 0:
                    gap = gap / math.sqrt(n_l)
            out.append(gap)
        return out

    # ------------------------------------------------------------------
    # Aggregation helpers
    # ------------------------------------------------------------------
    def _aggregate_gap_domain(self, contribs: list, aggregate: str):
        """Aggregate in the gap domain ('sum' = saturating gap_add); empty -> gap_inf."""
        if not contribs:
            return self.quant.gap_inf
        if aggregate == 'min':
            return min(contribs)
        if aggregate == 'max':
            return max(contribs)
        if aggregate == 'sum':
            acc = contribs[0]
            for x in contribs[1:]:
                acc = self.quant.gap_add(acc, x)
            return acc
        raise ValueError(
            f"unknown aggregate {aggregate!r}; expected 'min', 'sum', or 'max'"
        )

    @staticmethod
    def _aggregate_float(contribs: list[float], aggregate: str) -> float:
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
        if raw_agg == float('inf'):
            return float('inf')
        if raw_agg <= 0.0:
            return float('inf')
        return 1.0 / raw_agg

    # ====================================================================
    # Diagnostics
    # ====================================================================

    def get_shot_stats(self) -> dict:
        """
        Finalise the shot and return its statistics (ClusteringJIT keys where
        the metric survives).  Every max_* field is a peak over the shot.
          max_boundary_scan_candidates      peak distinct candidates in one step
          n_add_columns_calls               RREF transactions
          max_new_fault_columns_per_add     new fault columns in one transaction (<= bits_per_step)
          max_new_check_rows_per_add        new check rows appended by one transaction
          max_column_length_per_add         widest column of one transaction
          max_clusters_per_merge            clusters fused in one merge (survivor included)
          max_absorbed_check_rows_per_merge rows the concat appends to the survivor in one merge
          max_cluster_rref_rows             peak rref.n_checks of any cluster (row capacity R;
                                            <= max_cluster_check_nodes, equal at the peak)
          max_total_rref_rows               peak sum R_c over the active clusters (pooled rows)
          max_total_t_elements              peak sum R_c^2 (pooled dense T)
          max_total_t_pivot_elements        peak sum r_c * R_c, r_c = pivot rows (identity columns free)
          max_t_ones_per_cluster            peak popcount(T) of a cluster (None unless track_t_occupancy)
          max_t_ones_per_column             peak popcount of one T column (same)
          t_ones_at_max_rref_rows           popcount of the widest T seen (same; density = / R^2)
          max_absorbed_clusters_per_valid_cluster  clusters merged into one survivor, transitive
        """
        self.get_active_valid_clusters()
        valid_clusters = list(self.active_valid_clusters.values())

        first_le_rounds = [
            cl.first_round_with_logical_error
            for cl in self.clusters
            if cl.first_round_with_logical_error is not None
        ]

        return {
            # Counter-style metrics.
            'n_grow_one_step'                      : self.n_grow_one_step,
            'max_active_invalid'                   : self.max_active_invalid,
            'max_growing'                          : self.max_growing,
            'max_boundary_scan_candidates'         : self.max_boundary_scan_candidates,

            # RREF-interface sizing metrics.
            'n_add_columns_calls'                  : self.n_add_columns_calls,
            'max_new_fault_columns_per_add'        : self.max_new_fault_columns_per_add,
            'max_new_check_rows_per_add'           : self.max_new_check_rows_per_add,
            'max_column_length_per_add'            : self.max_column_length_per_add,
            'max_clusters_per_merge'               : self.max_clusters_per_merge,
            'max_absorbed_check_rows_per_merge'    : self.max_absorbed_check_rows_per_merge,
            # Rows only grow, so the end-of-shot scan over all clusters is the peak.
            'max_cluster_rref_rows'                : max(
                (cl.rref.n_checks for cl in self.clusters), default=0
            ),

            # Pooled RREF storage (peak concurrent demand across clusters).
            'max_total_rref_rows'                  : self.max_total_rref_rows,
            'max_total_t_elements'                 : self.max_total_t_elements,
            'max_total_t_pivot_elements'           : self.max_total_t_pivot_elements,

            # T-matrix occupancy: None when off, so the aggregator skips it.
            'max_t_ones_per_cluster'               : (
                self.max_t_ones_per_cluster if self.track_t_occupancy else None
            ),
            'max_t_ones_per_column'                : (
                self.max_t_ones_per_column if self.track_t_occupancy else None
            ),
            't_ones_at_max_rref_rows'              : (
                self.t_ones_at_max_rref_rows if self.track_t_occupancy else None
            ),

            # Final-state metrics.
            'n_active_valid_clusters'              : len(valid_clusters),
            'n_total_clusters'                     : len(self.clusters),
            'n_total_logical_errors'               : sum(
                cl.rref.n_logical_errors for cl in valid_clusters
            ),
            'n_clusters_with_logical_error'        : sum(
                1 for cl in valid_clusters
                if cl.rref.has_logical_error
            ),
            'max_cluster_check_nodes'              : max(
                (len(cl.check_nodes) for cl in self.clusters), default=0
            ),
            'max_cluster_fault_nodes'              : max(
                (len(cl.fault_nodes) for cl in self.clusters), default=0
            ),
            'max_cluster_boundary_check_nodes'     : max(
                (cl.peak_boundary_check_nodes for cl in self.clusters),
                default=0,
            ),
            'max_absorbed_clusters_per_valid_cluster': max(
                (cl.n_absorbed_clusters for cl in valid_clusters),
                default=0,
            ),

            # First-occurrence timestamps.
            'first_round_logical_error_anywhere'   : (
                min(first_le_rounds) if first_le_rounds else None
            ),
            'per_cluster_first_round_logical_error': {
                cl.cluster_id: cl.first_round_with_logical_error
                for cl in self.clusters
                if cl.active
            },

            # Streaming-state context.
            'current_round'                        : self.current_round,
            'total_rounds'                         : self._total_rounds,
        }
