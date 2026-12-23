"""
clustering_jit_global_hardware.py - v1 hardware clustering on the shared,
detector-indexed RREF engine (the model the SystemC emulator and RTL implement).

Subclass of ClusteringJITHardware: the growth algorithm is inherited untouched;
only the RREF changes (one IncrementalRREFGlobal for all clusters, rows numbered
by detector id, merge = OR of det_masks, gap = binary from N_L / LE_mask).  Each
cluster's ``rref`` is a _RREFView forwarding the parent's queries to the engine.
prior_weight / hamming / weight_diff raise (no per-row weights in v1).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from clustering_jit_hardware import (          # type: ignore
    ClusteringJITHardware,
    ClusterStateJITHardware,
)
from rref_global_hardware import IncrementalRREFGlobal   # type: ignore
from quantization_hardware import QuantConfig            # type: ignore


class SlotsExhausted(Exception):
    """Raised inside a seed when no cluster slot is free; caught by
    feed_round, which ends the shot as stuck (the hardware's verdict)."""


class _RREFView:
    """Per-cluster view of the shared engine: exactly the ``cl.rref`` attributes
    the inherited growth code reads.  ``min_gap`` is absent on purpose."""

    __slots__ = ('_engine', '_cid')

    def __init__(self, engine: IncrementalRREFGlobal, cluster_id: int) -> None:
        self._engine = engine
        self._cid = cluster_id

    # --- queries used by the inherited growth loop ---------------------
    def is_valid(self) -> bool:
        return self._engine.is_valid(self._cid)

    @property
    def n_logical_errors(self) -> int:
        return self._engine.n_logical_errors(self._cid)

    @property
    def has_logical_error(self) -> bool:
        return self._engine.n_logical_errors(self._cid) > 0

    # --- queries used by get_shot_stats --------------------------------
    @property
    def n_checks(self) -> int:
        return self._engine.n_checks(self._cid)

    @property
    def n_stabilizers(self) -> int:      # not tracked in v1
        return 0


class ClusterStateGlobal(ClusterStateJITHardware):
    """Cluster state whose ``rref`` is a view onto the shared engine."""

    __slots__ = ('slot_id',)

    def __init__(self, cluster_id: int, n_logical: int, quant: QuantConfig,
                 engine: IncrementalRREFGlobal, slot_id: int) -> None:
        super().__init__(cluster_id, n_logical, quant)
        self.slot_id: int = slot_id
        self.rref = _RREFView(engine, slot_id)      # type: ignore[assignment]


class ClusteringJITGlobalHardware(ClusteringJITHardware):
    """
    Hardware-model clustering driving one shared, detector-indexed RREF.

    pcm: as the parent, no logical check nodes.  quant: number system of the
    clustering weights only.  width: detector index space (default n_det; pass
    B * depth to model the bank relabelling, holes are inert).  max_clusters:
    slots C; merged ids are never recycled, so C must cover every seed of the
    shot (default n_det, cannot overflow); a shot needing more ends stuck
    (= reject) in the round of the failing seed, as the hardware top does.
    debug_scan_check: forwarded to the parent.
    """

    PER_OBS_GAP_TYPES = ('binary',)

    def __init__(self, pcm,
                 quant: Optional[QuantConfig] = None,
                 width: Optional[int] = None,
                 max_clusters: Optional[int] = None,
                 debug_scan_check: bool = False) -> None:
        super().__init__(pcm, quant=quant, debug_scan_check=debug_scan_check)

        self.width: int = int(width) if width is not None else self.n_det
        if self.width < self.n_det:
            raise ValueError(
                f"width {self.width} < n_det {self.n_det}; the index space "
                f"must contain every detector"
            )
        self.max_clusters: int = (int(max_clusters) if max_clusters is not None
                                  else max(1, self.n_det))

        self.engine = IncrementalRREFGlobal(
            width=self.width, n_logical=self.n_logical,
            n_clusters=self.max_clusters,
        )

        # Per-fault detector bitmask (the column a fault contributes).
        self.fault_col: list[int] = []
        for j in range(self.n_fault):
            h = 0
            for c in self.fault_to_checks[j]:
                h |= 1 << c
            self.fault_col.append(h)

    # ------------------------------------------------------------------
    # Per-shot lifecycle
    # ------------------------------------------------------------------
    def begin_shot(self, over_grow_step: int = 0, bits_per_step: int = 1,
                   track_boundary: bool = False) -> None:
        super().begin_shot(over_grow_step=over_grow_step,
                           bits_per_step=bits_per_step,
                           track_boundary=track_boundary)
        self.engine.begin_shot()
        self._next_slot: int = 0
        self.slots_exhausted: bool = False
        self.slots_exhausted_round: Optional[int] = None

    def feed_round(self, k: int, syndrome: np.ndarray) -> None:
        """As the parent; a seed finding no free slot ends the shot as stuck in
        round k and every later round is ignored (the top's behaviour)."""
        if self.slots_exhausted:
            self.current_round = k
            return
        try:
            super().feed_round(k, syndrome)
        except SlotsExhausted:
            self.slots_exhausted = True
            self.slots_exhausted_round = k
            self.current_round = k

    # ------------------------------------------------------------------
    # Cluster creation: allocate an engine slot
    # ------------------------------------------------------------------
    def _init_each_cluster(self, seed: int) -> ClusterStateGlobal:
        if self._next_slot >= self.max_clusters:
            raise SlotsExhausted()
        slot = self._next_slot
        self._next_slot += 1

        cl = ClusterStateGlobal(slot, self.n_logical, self.quant,
                                self.engine, slot)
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
    # Disabled parent instrumentation
    # ------------------------------------------------------------------
    def _sample_total_rref_storage(self) -> None:
        """No-op: T is one shared width x width array, ``get_shot_stats``
        reports ``width`` instead."""
        return

    def _sample_t_occupancy(self, rref) -> None:
        """No-op: the per-cluster T-occupancy metric has no analogue here."""
        return

    # ------------------------------------------------------------------
    # Engine transaction helpers
    # ------------------------------------------------------------------
    def _build_L_new(self, fault_globals: list[int]) -> Optional[list[int]]:
        """``L_new[l]`` bit j = does fault j flip observable l."""
        if self.n_logical == 0:
            return None
        L_new = [0] * self.n_logical
        for j_idx, j in enumerate(fault_globals):
            bits = self.L_col_bits[j]
            while bits:
                l = (bits & -bits).bit_length() - 1
                L_new[l] |= 1 << j_idx
                bits &= bits - 1
        return L_new

    def _s_new_for(self, fault_globals: list[int]) -> int:
        """Syndrome bits of every detector these faults touch (the engine masks
        it down to the newly absorbed detectors)."""
        s_new = 0
        for j in fault_globals:
            for c in self.fault_to_checks[j]:
                if self.syndrome[c]:
                    s_new |= 1 << c
        return s_new

    def _engine_transaction(self, c_ids: list[int],
                            fault_globals: list[int]) -> None:
        columns = [self.fault_col[j] for j in fault_globals]
        self.engine.add_columns(
            c_ids,
            columns,
            self._s_new_for(fault_globals),
            self._build_L_new(fault_globals),
        )

    # ------------------------------------------------------------------
    # Free-fault absorption
    # ------------------------------------------------------------------
    def _add_fault_batch(self, cl: ClusterStateGlobal,
                         faults: list[tuple]) -> None:
        if not faults:
            return

        fault_globals = [j for _, j in faults]
        self._record_add_columns_dims(
            n_cols=len(faults),
            n_new=sum(1 for j in fault_globals
                      for c in self.fault_to_checks[j]) and self._count_new(
                          cl, fault_globals),
            col_len=self.width,
        )

        self._engine_transaction([cl.slot_id], fault_globals)

        # Bookkeeping the growth algorithm needs (ownership, dp, masks).
        gcm = self.global_check_membership
        for j in fault_globals:
            for c in self.fault_to_checks[j]:
                if c not in cl.check_nodes:
                    cl.check_nodes.add(c)
                    cl.boundary_check_nodes.add(c)
                    gcm[c] = cl

        for vw, j in faults:
            self._register_absorbed_fault(cl, vw, j)

        self._update_boundary_after_absorb(cl, fault_globals)

    def _count_new(self, cl: ClusterStateGlobal,
                   fault_globals: list[int]) -> int:
        """New detectors this transaction introduces (diagnostic only)."""
        known = self.engine.det_mask[cl.slot_id]
        touched = 0
        for j in fault_globals:
            touched |= self.fault_col[j]
        return (touched & ~known).bit_count()

    # ------------------------------------------------------------------
    # Batch commit: merge + faults in one engine transaction
    # ------------------------------------------------------------------
    def _commit_batch(self, cl: ClusterStateGlobal,
                      merge_set: set,
                      faults: list[tuple]) -> ClusterStateGlobal:
        """One engine transaction per grow step: det_mask OR over every
        participating slot, then every absorbed fault in selection order (the
        beat stream the hardware sends)."""
        if not merge_set:
            if faults:
                self._add_fault_batch(cl, faults)
            return cl

        gcm = self.global_check_membership
        gfm = self.global_fault_membership

        larger  = cl
        smaller = sorted((o for o in merge_set if o.active),
                         key=lambda c: c.cluster_id)
        all_involved = [larger] + smaller
        if len(all_involved) > self.max_clusters_per_merge:
            self.max_clusters_per_merge = len(all_involved)
        rows_absorbed = sum(self.engine.n_checks(o.slot_id) for o in smaller)
        if rows_absorbed > self.max_absorbed_check_rows_per_merge:
            self.max_absorbed_check_rows_per_merge = rows_absorbed

        fault_globals = [j for _, j in faults]
        if faults:
            self._record_add_columns_dims(
                n_cols=len(faults),
                n_new=self._count_new(larger, fault_globals),
                col_len=self.width,
            )
        self._engine_transaction([c.slot_id for c in all_involved],
                                 fault_globals)

        # Absorb the smaller clusters' bookkeeping into the survivor.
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
                larger.absorbed_weight_sum, other.absorbed_weight_sum)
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

        # Claim the faults' detectors, then register the faults.
        for j in fault_globals:
            for c in self.fault_to_checks[j]:
                if c not in larger.check_nodes:
                    larger.check_nodes.add(c)
                    larger.boundary_check_nodes.add(c)
                    gcm[c] = larger
        for vw, j in faults:
            self._register_absorbed_fault(larger, vw, j)

        newly_absorbed = list(fault_globals)
        for other in smaller:
            newly_absorbed.extend(other.cluster_fault_idx_to_pcm_fault_idx)
        self._update_boundary_after_absorb(larger, newly_absorbed)

        return larger

    # ------------------------------------------------------------------
    # Gap: binary only
    # ------------------------------------------------------------------
    def compute_gap(self, gap_type: str, aggregate: str = 'min',
                    normalize: bool = False, asb: bool = False) -> float:
        if gap_type == 'binary':
            # stuck is a reject; the engine's global N_L is equivalent to
            # scanning the active valid clusters (a logical error is never lost)
            if self.slots_exhausted:
                return float('-inf')
            return float('-inf') if self.engine.has_logical_error else float('inf')
        if gap_type in ('prior_weight', 'hamming', 'weight_diff'):
            raise NotImplementedError(
                f"gap_type {gap_type!r} needs per-row pivot weights, which the "
                f"v1 binary-gap engine does not carry"
            )
        return super().compute_gap(gap_type, aggregate=aggregate,
                                   normalize=normalize, asb=asb)

    def compute_gap_per_obs(self, gap_type: str, aggregate: str = 'min',
                            normalize: bool = False) -> list[float]:
        """Per-observable gaps, 'binary' only: from the engine's LE_mask (bit l
        set -> -inf, else +inf); stuck rejects the whole block."""
        if gap_type == 'binary':
            if self.slots_exhausted:
                return [float('-inf')] * self.n_logical
            mask = self.engine.LE_mask
            return [float('-inf') if (mask >> l) & 1 else float('inf')
                    for l in range(self.n_logical)]
        raise NotImplementedError(
            f"compute_gap_per_obs: the v1 binary-gap engine supports only "
            f"'binary'; got {gap_type!r}")

    # ------------------------------------------------------------------
    # Stats (without the per-cluster T-layout fields)
    # ------------------------------------------------------------------
    def get_shot_stats(self) -> dict:
        self.get_active_valid_clusters()
        valid_clusters = list(self.active_valid_clusters.values())
        first_le = [cl.first_round_with_logical_error for cl in self.clusters
                    if cl.first_round_with_logical_error is not None]

        return {
            'n_grow_one_step':                self.n_grow_one_step,
            'max_active_invalid':             self.max_active_invalid,
            'max_growing':                    self.max_growing,
            'max_boundary_scan_candidates':   self.max_boundary_scan_candidates,

            'n_add_columns_calls':            self.n_add_columns_calls,
            'max_new_fault_columns_per_add':  self.max_new_fault_columns_per_add,
            'max_new_check_rows_per_add':     self.max_new_check_rows_per_add,
            'max_clusters_per_merge':         self.max_clusters_per_merge,
            'max_absorbed_check_rows_per_merge': self.max_absorbed_check_rows_per_merge,

            # v1 engine-level sizing.
            'width':                          self.width,
            'n_cluster_slots_used':           self._next_slot,
            'slots_exhausted':                self.slots_exhausted,
            'slots_exhausted_round':          self.slots_exhausted_round,
            'max_cluster_rref_rows':          max(
                (self.engine.n_checks(cl.slot_id) for cl in self.clusters),
                default=0),

            'n_active_valid_clusters':        len(valid_clusters),
            'n_total_clusters':               len(self.clusters),
            'n_total_logical_errors':         self.engine.N_L,
            'logical_error_mask':             self.engine.LE_mask,
            'n_clusters_with_logical_error':  sum(
                1 for cl in valid_clusters if cl.rref.has_logical_error),
            'max_absorbed_clusters_per_valid_cluster': max(
                (cl.n_absorbed_clusters for cl in valid_clusters), default=0),
            'max_cluster_check_nodes':        max(
                (len(cl.check_nodes) for cl in self.clusters), default=0),
            'max_cluster_fault_nodes':        max(
                (len(cl.fault_nodes) for cl in self.clusters), default=0),
            'max_cluster_boundary_check_nodes': max(
                (cl.peak_boundary_check_nodes for cl in self.clusters),
                default=0),

            'first_round_logical_error_anywhere': (min(first_le) if first_le
                                                   else None),
            'current_round':                  self.current_round,
            'total_rounds':                   self._total_rounds,
        }
