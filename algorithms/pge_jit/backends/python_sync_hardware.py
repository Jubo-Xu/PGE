"""
python_sync_hardware.py - backend wiring ClusteringJITHardware + drivers.sync.run_sync.

Same protocol as ``python_sync``; ``build_clustering(pcm, quant=None)`` takes an
optional QuantConfig (None = float mode).  The PCM must be built with
obs_det_type=None (no logical check nodes).  hamming / weight_diff raise
NotImplementedError.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PGE_JIT_DIR = Path(__file__).resolve().parent.parent
if str(_PGE_JIT_DIR) not in sys.path:
    sys.path.insert(0, str(_PGE_JIT_DIR))

from clustering_jit_hardware import ClusteringJITHardware   # noqa: E402
from quantization_hardware import QuantConfig               # noqa: E402
from drivers.sync import run_sync                           # noqa: E402


SUPPORTED_GAP_TYPES = (
    'binary',
    'prior_weight',
    'fault_prior_weight',
    'fault_virtual_weight',
    'num_check',
    'num_fault',
)

# Gap types for which the per-shot stats also carry per-observable gaps.
SUPPORTED_PER_OBS_GAP_TYPES = ClusteringJITHardware.PER_OBS_GAP_TYPES

SUPPORTS_T_OCCUPANCY = True


def build_clustering(pcm,
                     quant: QuantConfig | None = None,
                     track_t_occupancy: bool = False) -> ClusteringJITHardware:
    """Construct a ClusteringJITHardware bound to the PCM.  ``quant=None`` = float
    mode; ``track_t_occupancy`` enables the T ones-count sampling (O(rows) per
    RREF transaction, leave off for benchmarks)."""
    return ClusteringJITHardware(pcm, quant=quant,
                                 track_t_occupancy=track_t_occupancy)


def run_one_shot(clustering: ClusteringJITHardware,
                 syndrome: np.ndarray,
                 *,
                 over_grow_step: int  = 0,
                 bits_per_step:  int  = 1,
                 gap_type:       str | None   = None,
                 aggregate:      str          = 'min',
                 normalize:      bool         = False,
                 asb:            bool         = False,
                 threshold:      float | None = None,
                 collect_stats:  bool         = False,
                 track_boundary: bool         = False) -> dict | None:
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


def run_batch(clustering: ClusteringJITHardware,
              syndromes_2d: np.ndarray,
              *,
              over_grow_step: int  = 0,
              bits_per_step:  int  = 1,
              gap_type:       str | None   = None,
              aggregate:      str          = 'min',
              normalize:      bool         = False,
              asb:            bool         = False,
              threshold:      float | None = None,
              collect_stats:  bool         = False,
              track_boundary: bool         = False) -> list[dict] | None:
    """Drive a batch of shots (plain Python loop over run_one_shot)."""
    syndromes_2d = np.asarray(syndromes_2d, dtype=np.uint8)
    n_shots = syndromes_2d.shape[0]

    out: list[dict] = []
    for i in range(n_shots):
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
