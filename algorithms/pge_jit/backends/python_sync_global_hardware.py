"""
python_sync_global_hardware.py - backend for the v1 global-index engine
(ClusteringJITGlobalHardware: one detector-indexed RREF, merge = OR of det_mask,
binary gap), the model the SystemC emulator and the RTL implement.

Same protocol as ``python_sync_hardware``.  Visible differences: no
``prior_weight`` (v1 carries no per-row pivot weights); ``track_t_occupancy`` is
accepted and ignored (T is one shared array); ``get_shot_stats`` adds ``width`` /
``n_cluster_slots_used`` and drops the per-cluster T-layout fields.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PGE_JIT_DIR = Path(__file__).resolve().parent.parent
if str(_PGE_JIT_DIR) not in sys.path:
    sys.path.insert(0, str(_PGE_JIT_DIR))

from clustering_jit_global_hardware import (      # noqa: E402
    ClusteringJITGlobalHardware,
)
from quantization_hardware import QuantConfig     # noqa: E402
from drivers.sync import run_sync                 # noqa: E402


SUPPORTED_GAP_TYPES = (
    'binary',
    'fault_prior_weight',
    'fault_virtual_weight',
    'num_check',
    'num_fault',
)

# Gap types for which the per-shot stats also carry per-observable gaps.
SUPPORTED_PER_OBS_GAP_TYPES = ClusteringJITGlobalHardware.PER_OBS_GAP_TYPES

SUPPORTS_T_OCCUPANCY = False


def build_clustering(pcm,
                     quant: QuantConfig | None = None,
                     track_t_occupancy: bool = False,
                     width: int | None = None,
                     max_clusters: int | None = None
                     ) -> ClusteringJITGlobalHardware:
    """Construct the global-index engine.  ``quant`` configures the clustering
    weights only (the binary-gap RREF needs no arithmetic); ``track_t_occupancy``
    is ignored; ``width`` / ``max_clusters`` default to ``n_det`` (always safe:
    at most one seed per detector, ids never recycled)."""
    return ClusteringJITGlobalHardware(
        pcm, quant=quant, width=width, max_clusters=max_clusters,
    )


def run_one_shot(clustering: ClusteringJITGlobalHardware,
                 syndrome: np.ndarray,
                 *,
                 over_grow_step: int = 0,
                 bits_per_step: int = 1,
                 gap_type: str | None = None,
                 aggregate: str = 'min',
                 normalize: bool = False,
                 asb: bool = False,
                 threshold: float | None = None,
                 collect_stats: bool = False,
                 track_boundary: bool = False) -> dict | None:
    """Drive one shot via the synchronous driver."""
    return run_sync(
        clustering, syndrome,
        over_grow_step=over_grow_step,
        bits_per_step=bits_per_step,
        gap_type=gap_type,
        aggregate=aggregate,
        normalize=normalize,
        asb=asb,
        threshold=threshold,
        collect_stats=collect_stats,
        track_boundary=track_boundary,
    )


def run_batch(clustering: ClusteringJITGlobalHardware,
              syndromes_2d: np.ndarray,
              *,
              over_grow_step: int = 0,
              bits_per_step: int = 1,
              gap_type: str | None = None,
              aggregate: str = 'min',
              normalize: bool = False,
              asb: bool = False,
              threshold: float | None = None,
              collect_stats: bool = False,
              track_boundary: bool = False) -> list[dict] | None:
    """Drive a batch of shots (a plain loop over run_one_shot)."""
    syndromes_2d = np.asarray(syndromes_2d, dtype=np.uint8)

    out: list[dict] = []
    for i in range(syndromes_2d.shape[0]):
        shot_stats = run_sync(
            clustering, syndromes_2d[i],
            over_grow_step=over_grow_step,
            bits_per_step=bits_per_step,
            gap_type=gap_type,
            aggregate=aggregate,
            normalize=normalize,
            asb=asb,
            threshold=threshold,
            collect_stats=collect_stats,
            track_boundary=track_boundary,
        )
        if collect_stats:
            out.append(shot_stats)
    return out if collect_stats else None
