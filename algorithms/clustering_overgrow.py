"""
clustering_overgrow.py - clustering.Clustering with an over-grow phase.

A cluster that first becomes valid (syndrome in image(H_cluster)) keeps
growing for `over_grow_step` more steps before it counts as valid, so the
null basis also sees faults near the logical boundary.  over_grow_step=0 is
the base behaviour exactly.
"""

from __future__ import annotations

import heapq
import numpy as np

from clustering import Clustering as _OriginalClustering
from clustering import ClusterState


class ClusterStateOvergrow(ClusterState):
    """ClusterState extended with an over-grow countdown."""

    __slots__ = ('overgrow_budget',)

    def __init__(self, cluster_id: int) -> None:
        super().__init__(cluster_id)
        # -1 = not yet valid, > 0 = over-grow steps left, 0 = done (valid).
        self.overgrow_budget: int = -1


class Clustering(_OriginalClustering):
    """Drop-in Clustering with over-grow; over_grow_step is a run() argument, so one object serves any step count."""

    def __init__(self, pcm) -> None:
        super().__init__(pcm)
        self.over_grow_step: int = 0  # set at the start of each run()

    def run(self, syndrome: np.ndarray, over_grow_step: int = 0) -> None:
        """Run clustering; over_grow_step = extra growth steps after a cluster first becomes valid (0 = base behaviour)."""
        self.over_grow_step = over_grow_step
        super().run(syndrome)

    def _init_each_cluster(self, seed: int) -> ClusterStateOvergrow:
        """As the base class, with a ClusterStateOvergrow."""
        cl = ClusterStateOvergrow(seed)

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

    def _grow_one_step(self, cl: ClusterStateOvergrow) -> ClusterStateOvergrow:
        """Base step, then the over-grow countdown; an invalid result (e.g. after a merge) resets the budget."""
        result = super()._grow_one_step(cl)

        is_neutral = result.valid

        if not is_neutral:
            result.overgrow_budget = -1
        elif result.overgrow_budget < 0:
            result.overgrow_budget = self.over_grow_step
        elif result.overgrow_budget > 0:
            result.overgrow_budget -= 1

        result.valid = (result.overgrow_budget == 0)
        return result
