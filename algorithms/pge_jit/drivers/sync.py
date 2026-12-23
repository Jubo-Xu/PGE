"""
sync.py - synchronous lock-step driver for the streaming clustering classes.

``begin_shot`` + ``feed_round(0..T-1, syndrome)`` + finalisation once per shot,
every round fed (no early reject); equivalent to the dense
``ClusteringOvergrowBatch.run`` up to merge order on fault-count ties.  With
``collect_stats`` the gap is evaluated after every round (full trajectory even
after a threshold crossing: the crossing round is a diagnostic only).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def run_sync(clustering,
             syndrome:       np.ndarray,
             over_grow_step: int             = 0,
             bits_per_step:  int             = 1,
             gap_type:       Optional[str]   = None,
             aggregate:      str             = 'min',
             normalize:      bool            = False,
             asb:            bool            = False,
             threshold:      Optional[float] = None,
             collect_stats:  bool            = False,
             track_boundary: bool            = False) -> Optional[dict]:
    """
    Drive one shot synchronously; the instance is reset by ``begin_shot``.

    syndrome: uint8 (n_det,), all rounds populated.  over_grow_step /
    bits_per_step / track_boundary go to ``begin_shot`` (track_boundary is a
    diagnostic, O(deg) per absorbed fault).  gap_type / aggregate / normalize /
    asb go to ``compute_gap``; ``threshold`` requires gap_type and only records
    the first crossing (no early reject).  All gap work is skipped unless
    ``collect_stats``.

    Returns None without collect_stats, else ``get_shot_stats()`` plus, when
    gap_type is set:
      gap_trajectory                 gap after each round (len total_rounds)
      final_gap                      gap_trajectory[-1]
      gap_type, aggregate, normalize, asb   echoes of the query
      gap_per_obs_trajectory         per round, per observable; None when
                                     gap_type has no per-observable form
      final_gap_per_obs              its last entry (min == final_gap for 'min')
    and when threshold is set:
      threshold                      echo
      first_round_gap_below_threshold          round or None
      first_round_gap_below_threshold_per_obs  per observable, or None
    """
    if threshold is not None and gap_type is None:
        raise ValueError(
            "threshold is only meaningful when gap_type is set"
        )

    clustering.begin_shot(
        over_grow_step=over_grow_step,
        bits_per_step=bits_per_step,
        track_boundary=track_boundary,
    )

    compute_per_round = collect_stats and gap_type is not None
    compute_per_obs = (compute_per_round
                       and gap_type in getattr(clustering, 'PER_OBS_GAP_TYPES', ()))
    n_obs = getattr(clustering, 'n_logical', 0)

    gap_trajectory: list[float] = []
    first_round_below_threshold: Optional[int] = None
    gap_per_obs_trajectory: list[list[float]] = []
    first_round_below_threshold_per_obs: list[Optional[int]] = [None] * n_obs

    for k in range(clustering._total_rounds):
        clustering.feed_round(k, syndrome)
        if compute_per_round:
            temp_gap = clustering.compute_gap(
                gap_type, aggregate=aggregate,
                normalize=normalize, asb=asb,
            )
            gap_trajectory.append(temp_gap)
            if (threshold is not None
                    and first_round_below_threshold is None
                    and temp_gap < threshold):
                first_round_below_threshold = k
        if compute_per_obs:
            gaps = clustering.compute_gap_per_obs(
                gap_type, aggregate=aggregate, normalize=normalize,
            )
            gap_per_obs_trajectory.append(gaps)
            if threshold is not None:
                for l, g in enumerate(gaps):
                    if (first_round_below_threshold_per_obs[l] is None
                            and g < threshold):
                        first_round_below_threshold_per_obs[l] = k

    if not collect_stats:
        clustering.get_active_valid_clusters()
        return None

    # get_shot_stats finalises active_valid_clusters itself.
    stats = clustering.get_shot_stats()

    if gap_type is not None:
        stats['gap_trajectory'] = gap_trajectory
        stats['final_gap']      = gap_trajectory[-1] if gap_trajectory else float('inf')
        stats['gap_type']       = gap_type
        stats['aggregate']      = aggregate
        stats['normalize']      = normalize
        stats['asb']            = asb
        if compute_per_obs:
            stats['gap_per_obs_trajectory'] = gap_per_obs_trajectory
            stats['final_gap_per_obs']      = (gap_per_obs_trajectory[-1]
                                               if gap_per_obs_trajectory
                                               else [float('inf')] * n_obs)
        else:
            stats['gap_per_obs_trajectory'] = None
            stats['final_gap_per_obs']      = None

    if threshold is not None:
        stats['threshold'] = threshold
        stats['first_round_gap_below_threshold'] = first_round_below_threshold
        stats['first_round_gap_below_threshold_per_obs'] = (
            first_round_below_threshold_per_obs if compute_per_obs else None
        )

    return stats
