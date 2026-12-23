"""
clustering_overgrow_batch.py - over-grow clustering with several faults per step.

Each growth step takes up to `bits_per_step` candidates: the free ones go in
through one IncrementalRREFBatch.add_columns call, the colliding ones through
one batch merge; validity is checked once after the whole step.  With
over_grow_step=0 and bits_per_step=1 the results (T, U, H, s, s_prime) equal
clustering_overgrow's field for field.
"""

from __future__ import annotations

import heapq
from typing import Optional

import numpy as np

from clustering_overgrow import Clustering as _OriginalClusteringOvergrow
from clustering_overgrow import ClusterStateOvergrow
from clustering import ClusterState
from incremental_rref_batch import IncrementalRREFBatch


class ClusteringOvergrowBatch(_OriginalClusteringOvergrow):
    """Drop-in clustering_overgrow.Clustering with batch growth: run(syndrome, over_grow_step, bits_per_step)."""

    def __init__(self, pcm) -> None:
        super().__init__(pcm)
        self.bits_per_step: int = 1  # set at the start of each run()

    def run(
        self,
        syndrome: np.ndarray,
        over_grow_step: int = 0,
        bits_per_step: int = 1,
    ) -> None:
        """Run clustering; bits_per_step (>= 1) faults per growth step, over_grow_step as in the parent."""
        if bits_per_step < 1:
            raise ValueError(f"bits_per_step must be >= 1, got {bits_per_step}")
        self.bits_per_step = bits_per_step
        super().run(syndrome, over_grow_step=over_grow_step)

    def _init_each_cluster(self, seed: int) -> ClusterStateOvergrow:
        """As the parent, with an IncrementalRREFBatch."""
        cl = super()._init_each_cluster(seed)
        cl.rref = IncrementalRREFBatch()
        return cl

    # -----------------------------------------------------------------------
    # Batch growth step
    # -----------------------------------------------------------------------

    def _grow_one_step(self, cl: ClusterStateOvergrow) -> ClusterStateOvergrow:
        """
        Take up to bits_per_step live candidates: merge on the colliding ones
        first (so free ones land in the survivor), add the free ones in one
        call, check validity once, then the over-grow countdown.  Returns the
        surviving cluster.
        """
        fault_to_checks         = self.fault_to_checks
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership

        free_faults:      list[tuple[float, int]] = []
        collision_faults: list[tuple[float, int]] = []
        merge_set:        set[ClusterState]       = set()

        actions_taken = 0
        while cl.heap and actions_taken < self.bits_per_step:
            vw, j = heapq.heappop(cl.heap)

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
                collision_faults.append((vw, j))
                merge_set.update(colliding)
            else:
                free_faults.append((vw, j))

            actions_taken += 1

        if merge_set:
            connecting_js  = [j  for _,  j in collision_faults]
            connecting_vws = [vw for vw, _ in collision_faults]
            cl = self._merge_batch(cl, merge_set, connecting_js, connecting_vws)

        if free_faults:
            self._add_fault_batch(cl, free_faults)

        is_neutral = cl.rref.is_valid()
        if not is_neutral:
            cl.overgrow_budget = -1
        elif cl.overgrow_budget < 0:
            cl.overgrow_budget = self.over_grow_step
        elif cl.overgrow_budget > 0:
            cl.overgrow_budget -= 1

        cl.valid = (cl.overgrow_budget == 0)
        return cl

    # -----------------------------------------------------------------------
    # Batch free-fault addition
    # -----------------------------------------------------------------------

    def _add_fault_batch(
        self,
        cl: ClusterStateOvergrow,
        faults: list[tuple[float, int]],
    ) -> None:
        """
        Absorb the free faults [(vw, j), ...] into cl with one add_columns call;
        new RREF rows are the union of their unseen checks in discovery order.
        A single fault gives the same fields as _add_fault.
        """
        if not faults:
            return

        syndrome                = self.syndrome
        fault_to_checks         = self.fault_to_checks
        check_to_faults         = self.check_to_faults
        weights                 = self.weights
        global_check_membership = self.global_check_membership
        global_fault_membership = self.global_fault_membership

        regular_per_fault: list[list[int]] = []
        logical_per_fault: list[list[int]] = []
        for _, j in faults:
            regular_j: list[int] = []
            logical_j: list[int] = []
            for c in fault_to_checks[j]:
                if c in self.logical_check_node_set:
                    logical_j.append(c)
                else:
                    regular_j.append(c)
            regular_per_fault.append(regular_j)
            logical_per_fault.append(logical_j)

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

        cl.rref.add_columns(columns, s_extra)

        for vw, j in faults:
            cl.fault_nodes.add(j)
            cl.cluster_fault_idx_to_pcm_fault_idx.append(j)
            global_fault_membership[j] = cl

        for vw, j in faults:
            for c in fault_to_checks[j]:
                for k in check_to_faults[c]:
                    if global_fault_membership[k] is not cl:
                        new_vw = vw + float(weights[k])
                        if new_vw < cl.dist.get(k, float('inf')):
                            cl.dist[k] = new_vw
                            heapq.heappush(cl.heap, (new_vw, k))

    # -----------------------------------------------------------------------
    # Batch merge
    # -----------------------------------------------------------------------

    def _merge_batch(
        self,
        cl: ClusterStateOvergrow,
        others: set[ClusterState],
        connecting_js: list[int],
        connecting_vws: list[float],
    ) -> ClusterState:
        """
        clustering.Clustering._merge with all connecting faults added through
        one add_columns call.  Requires pairwise disjoint check sets and no
        connecting fault in any RREF yet; returns the surviving cluster.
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

        # Block-diagonal RREF merge.
        unified_check_list: list[int]      = list(larger.cluster_check_idx_to_pcm_check_idx)
        unified_check_map:  dict[int, int] = dict(larger.pcm_check_idx_to_cluster_check_idx)
        offset = larger.rref.n_checks
        merged_rref = larger.rref

        for other in smaller:
            for c, local in other.pcm_check_idx_to_cluster_check_idx.items():
                unified_check_map[c] = offset + local
            unified_check_list.extend(other.cluster_check_idx_to_pcm_check_idx)
            merged_rref = IncrementalRREFBatch.merge(merged_rref, other.rref, connecting_edges=[])
            offset += other.rref.n_checks

        # Connecting faults as one batch of columns.
        regular_per_cf: list[list[int]] = []
        logical_per_cf: list[list[int]] = []
        for j in connecting_js:
            regular_j: list[int] = []
            logical_j: list[int] = []
            for c in fault_to_checks[j]:
                if c in self.logical_check_node_set:
                    logical_j.append(c)
                else:
                    regular_j.append(c)
            regular_per_cf.append(regular_j)
            logical_per_cf.append(logical_j)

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

        for cf_idx in range(len(connecting_js)):
            for c in logical_per_cf[cf_idx]:
                larger.check_nodes.add(c)
                global_check_membership[c] = larger

        merged_rref.add_columns(columns, s_extra)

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

        for j in connecting_js:
            larger.fault_nodes.add(j)
            larger.cluster_fault_idx_to_pcm_fault_idx.append(j)
            global_fault_membership[j] = larger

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

        return larger
