"""
pge_jit.backends - pluggable streaming-clustering backends.

Each backend module exposes:
  build_clustering(pcm) -> clustering instance for one shot at a time
  run_one_shot(clustering, syndrome, *, over_grow_step, bits_per_step, gap_type,
               aggregate, normalize, asb, threshold, collect_stats) -> dict | None
      stats dict (get_shot_stats() plus gap_trajectory / final_gap /
      threshold-crossing fields) when collect_stats, else None
  run_batch(clustering, syndromes_2d, *, same kwargs) -> list[dict] | None
and the capability constants runners check before spawning workers:
  SUPPORTED_GAP_TYPES          gap_type strings the backend computes
  SUPPORTED_PER_OBS_GAP_TYPES  gap types whose stats also carry the per-observable
                               fields (None for the others)
  SUPPORTS_T_OCCUPANCY         whether build_clustering honours track_t_occupancy

Backends: python_sync (ClusteringJIT, the reference), python_sync_hardware
(ClusteringJITHardware: per-cluster RREF, fixed point; prior_weight and binary),
python_sync_global_hardware (ClusteringJITGlobalHardware: the v1 design of the
SystemC emulator and RTL, one detector-indexed RREF, binary gap only).
"""
