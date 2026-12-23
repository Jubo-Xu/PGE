"""
prior_gap_estimation_use.py - PriorGapEstimatorUse: the gap from the clusters.

End of the dense reference chain: runs one of the three clustering
implementations on a syndrome and derives the gap from the logical-flipping
null-basis vectors.  Gap types: binary (-inf if any exists, else +inf),
hamming, prior_weight (sum of log((1-p)/p) over the vector's faults) and
weight_diff, the last three per cluster, aggregated by 'min' or 'sum'.
Entry point: execute(syndrome, gap_type, aggregate, over_grow_step, bits_per_step).
"""
from __future__ import annotations

import numpy as np

from prior_gap_estimation import PriorGapEstimator


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------

def _get_clustering_impl(clustering_type: str):
    if clustering_type == 'python_original':
        from clustering import Clustering as ClusteringImpl
        return ClusteringImpl
    if clustering_type == 'python_overgrow':
        from clustering_overgrow import Clustering as ClusteringImpl
        return ClusteringImpl
    if clustering_type == 'python_overgrow_batch':
        from clustering_overgrow_batch import ClusteringOvergrowBatch as ClusteringImpl
        return ClusteringImpl
    raise ValueError(
        f"clustering_type must be one of 'python_original', 'python_overgrow' "
        f"or 'python_overgrow_batch', got {clustering_type!r}"
    )


def _make_run_kwargs(clustering_type: str, over_grow_step: int, bits_per_step: int) -> dict:
    if clustering_type == 'python_overgrow_batch':
        return {'over_grow_step': over_grow_step, 'bits_per_step': bits_per_step}
    if clustering_type == 'python_overgrow':
        return {'over_grow_step': over_grow_step}
    return {}


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class PriorGapEstimatorUse(PriorGapEstimator):
    """
    PriorGapEstimator with a selectable clustering backend (clustering_type:
    'python_original' | 'python_overgrow' | 'python_overgrow_batch') and the
    gap computation; decompose goes to ParityCheckMatrices.from_DEM.
    """

    def __init__(
        self,
        dem,
        clustering_type: str = 'python_original',
        decompose: bool = False,
    ) -> None:
        super().__init__(dem, decompose=decompose)
        self.clustering_type = clustering_type

        ClusteringImpl  = _get_clustering_impl(clustering_type)
        self.Clustering = ClusteringImpl(self.PCM)

    @classmethod
    def from_desaturation(cls, dem, obs_det_type: str = 'per_obs', **kwargs):
        """Estimator over modify_dem_as_desaturation(dem, obs_det_type); kwargs (clustering_type, decompose) go to __init__."""
        modified_dem = cls.modify_dem_as_desaturation(dem, obs_det_type=obs_det_type)
        return cls(modified_dem, **kwargs)

    # ------------------------------------------------------------------
    # Gap types over the regions of create_degenerate_cycle_regions()
    # ------------------------------------------------------------------

    def _gap_binary(self, regions: dict) -> float:
        """-inf if any logical-flipping null vector exists, else +inf."""
        for groups in regions.values():
            if groups['logical_error']:
                return float('-inf')
        return float('inf')

    def _gap_hamming(self, regions: dict, aggregate: str) -> float:
        """Per cluster the minimum Hamming weight of its logical-flipping null vectors; 'min' or 'sum' over clusters."""
        cluster_gaps = []
        for groups in regions.values():
            logical_vecs = groups['logical_error']
            if not logical_vecs:
                continue
            min_hw = min(int(z.sum()) for z, *_ in logical_vecs)
            cluster_gaps.append(float(min_hw))

        if not cluster_gaps:
            return float('inf')
        return min(cluster_gaps) if aggregate == 'min' else sum(cluster_gaps)

    def _gap_prior(self, regions: dict, aggregate: str) -> float:
        """Per cluster the minimum prior weight (sum of the faults' weights) of its logical-flipping null vectors; 'min' or 'sum' over clusters."""
        weights  = self.Clustering.weights
        avc      = self.Clustering.active_valid_clusters
        cluster_gaps = []

        for cl_id, groups in regions.items():
            logical_vecs = groups['logical_error']
            if not logical_vecs:
                continue
            fault_map = avc[cl_id].cluster_fault_idx_to_pcm_fault_idx
            min_pw = min(
                float(sum(weights[fault_map[j]] for j in range(len(z)) if z[j]))
                for z, *_ in logical_vecs
            )
            cluster_gaps.append(min_pw)

        if not cluster_gaps:
            return float('inf')
        return min(cluster_gaps) if aggregate == 'min' else sum(cluster_gaps)

    def _gap_weight_diff(self, regions: dict, aggregate: str, asb: bool = False) -> float:
        """
        Per cluster the minimum of weight(e1 xor z) - weight(e1) over its
        logical-flipping null vectors z, e1 = the RREF pivot solution (negative
        = the RREF solution is the heavier one); asb=True takes the absolute
        value.  'min' or 'sum' over clusters.
        """
        weights = self.Clustering.weights
        avc     = self.Clustering.active_valid_clusters
        cluster_gaps = []

        for cl_id, groups in regions.items():
            logical_vecs = groups['logical_error']
            if not logical_vecs:
                continue
            cl        = avc[cl_id]
            fault_map = cl.cluster_fault_idx_to_pcm_fault_idx
            e1        = self._get_correction(cl)

            min_diff = min(
                float(abs(
                    sum(weights[fault_map[j]] for j in range(len(z)) if z[j] and not e1[j])
                  - sum(weights[fault_map[j]] for j in range(len(z)) if z[j] and     e1[j])
                ) if asb else (
                    sum(weights[fault_map[j]] for j in range(len(z)) if z[j] and not e1[j])
                  - sum(weights[fault_map[j]] for j in range(len(z)) if z[j] and     e1[j])
                ))
                for z, *_ in logical_vecs
            )
            cluster_gaps.append(min_diff)

        if not cluster_gaps:
            return float('inf')
        return min(cluster_gaps) if aggregate == 'min' else sum(cluster_gaps)

    def _compute_gap(self, regions: dict, gap_type: str, aggregate: str,
                     asb: bool = False) -> float:
        if gap_type == 'binary':
            return self._gap_binary(regions)
        if gap_type == 'hamming':
            return self._gap_hamming(regions, aggregate)
        if gap_type == 'prior_weight':
            return self._gap_prior(regions, aggregate)
        if gap_type == 'weight_diff':
            return self._gap_weight_diff(regions, aggregate, asb=asb)
        raise ValueError(
            f"gap_type must be 'binary', 'hamming', 'prior_weight', or 'weight_diff'; "
            f"got {gap_type!r}"
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def execute(
        self,
        syndrome: np.ndarray,
        gap_type: str = 'binary',
        aggregate: str = 'min',
        over_grow_step: int = 0,
        bits_per_step: int = 1,
        asb: bool = False,
        decode: bool = False,
    ):
        """
        Cluster one syndrome (uint8, n_detectors) and return its gap.

        gap_type: 'binary' | 'hamming' | 'prior_weight' | 'weight_diff';
        aggregate: 'min' | 'sum' (ignored for binary); over_grow_step /
        bits_per_step go to the clustering run; asb: |weight_diff|;
        decode: also return the clustering decoder's prediction (required for
        weight_diff).  Returns (gap, nonzero_count), or with decode
        (gap, overall_logical_flip uint8 (n_obs,), nonzero_count); nonzero_count
        = number of logical-flipping null vectors.
        """
        if gap_type == 'weight_diff' and not decode:
            raise ValueError("gap_type='weight_diff' requires decode=True")

        run_kwargs = _make_run_kwargs(self.clustering_type, over_grow_step, bits_per_step)
        regions = self.Clustering.run_and_create_degenerate_cycle_regions(
            syndrome, **run_kwargs
        )
        nonzero_count = sum(len(groups['logical_error']) for groups in regions.values())

        if decode:
            sol = self.get_cluster_solutions()
            overall_logical_flip = sol['overall_logical_flip']

        gap = self._compute_gap(regions, gap_type, aggregate, asb=asb)

        if decode:
            return gap, overall_logical_flip, nonzero_count
        return gap, nonzero_count

    # ------------------------------------------------------------------
    # Clustering-based decoder
    # ------------------------------------------------------------------

    @staticmethod
    def _get_correction(cl) -> np.ndarray:
        """The cluster's RREF pivot solution, in local fault indices."""
        corr = np.zeros(cl.rref.n_bits, dtype=np.uint8)
        for i, pm in enumerate(cl.rref.pivot_map):
            if pm is not None and cl.rref.s_prime[i] == 1:
                corr[pm] = 1
        return corr

    def get_cluster_solutions(self) -> dict:
        """
        Pivot solutions of the active valid clusters of the last execute():
        'local_solutions' {cluster_id: uint8 (n_local_faults,)},
        'logical_flip_per_cluster' {cluster_id: uint8 (n_obs,)},
        'overall_solution' uint8 (n_faults,) in PCM indices,
        'overall_logical_flip' uint8 (n_obs,) = XOR of the per-cluster flips.
        """
        n_faults = self.PCM.H.shape[1]
        n_obs    = self.PCM.L.shape[0]

        local_solutions:          dict[int, np.ndarray] = {}
        logical_flip_per_cluster: dict[int, np.ndarray] = {}
        overall_solution     = np.zeros(n_faults, dtype=np.uint8)
        overall_logical_flip = np.zeros(n_obs,    dtype=np.uint8)

        for cl_id, cl in self.Clustering.active_valid_clusters.items():
            e1   = self._get_correction(cl)
            flip = (cl.L @ e1) % 2 if cl.L is not None else np.zeros(n_obs, dtype=np.uint8)

            local_solutions[cl_id]          = e1
            logical_flip_per_cluster[cl_id] = flip

            for local_j, val in enumerate(e1):
                if val:
                    overall_solution[cl.cluster_fault_idx_to_pcm_fault_idx[local_j]] = 1

            overall_logical_flip ^= flip

        return {
            'local_solutions':          local_solutions,
            'logical_flip_per_cluster': logical_flip_per_cluster,
            'overall_solution':         overall_solution,
            'overall_logical_flip':     overall_logical_flip,
        }
