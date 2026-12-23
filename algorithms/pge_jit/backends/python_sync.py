"""
python_sync.py - backend wiring ClusteringJIT + drivers.sync.run_sync.

Backend protocol of ``pge_jit.backends.__init__``; ``run_batch`` is a plain
loop over ``run_one_shot``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Make pge_jit's siblings importable when loaded as pge_jit.backends.python_sync.
_PGE_JIT_DIR = Path(__file__).resolve().parent.parent
if str(_PGE_JIT_DIR) not in sys.path:
    sys.path.insert(0, str(_PGE_JIT_DIR))

from clustering_jit import ClusteringJIT       # noqa: E402
from drivers.sync   import run_sync             # noqa: E402


SUPPORTED_GAP_TYPES = (
    'binary', 'hamming', 'prior_weight', 'weight_diff',
    'fault_prior_weight', 'fault_virtual_weight', 'num_check', 'num_fault',
)

# Gap types for which the per-shot stats also carry per-observable gaps.
SUPPORTED_PER_OBS_GAP_TYPES = ClusteringJIT.PER_OBS_GAP_TYPES

SUPPORTS_T_OCCUPANCY = False


def build_clustering(pcm) -> ClusteringJIT:
    """Construct a ClusteringJIT bound to the supplied ParityCheckMatricesJIT."""
    return ClusteringJIT(pcm)


def run_one_shot(clustering: ClusteringJIT,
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
    """Drive one shot; the stats dict when ``collect_stats``, else None."""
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


def run_batch(clustering: ClusteringJIT,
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
    """Drive a batch of shots (run_sync resets the instance per shot); list of
    stats dicts when ``collect_stats``, else None."""
    syndromes_2d = np.asarray(syndromes_2d, dtype=np.uint8)
    n_shots = syndromes_2d.shape[0]

    if collect_stats:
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
                collect_stats=True,
                track_boundary=track_boundary,
            )
            out.append(shot_stats)
        return out

    for i in range(n_shots):
        run_sync(
            clustering, syndromes_2d[i],
            over_grow_step=over_grow_step,
            bits_per_step=bits_per_step,
            gap_type=gap_type,
            aggregate=aggregate,
            normalize=normalize,
            asb=asb,
            threshold=threshold,
            collect_stats=False,
            track_boundary=track_boundary,
        )
    return None
