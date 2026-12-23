# result/tables

Flat tables computed by `experiments/analyze/collect.py` from the batch sweeps under
`runs/<protocol>/<cell>/sweep/<sample key>/` (see `experiments/README.md`).  Every
row carries raw counts (`accepted`, `errors`) so confidence intervals can be computed
later; `ler` columns are `errors / accepted`.  Common columns: `protocol`, `cell`
(instance name), `family` (surface, color, bb, cultivation), `n` (BB block length),
`d` (code distance; cultivation: d2), `d1` (cultivation only), `rounds`, `p`.

- `cells.csv`: one row per cell. `shots`, `n_qubits`, `n_detectors`, `n_faults`,
  `n_rounds` (streaming rounds), `n_observables`, `masks` (yes when the instance has
  postselection masks), `decoders` (decode runs present as `<decoder>__mask<m>`),
  `ogs` (over-grow values with a sweep).
- `case_a.csv`: one row per (cell, decoder, mask, over-grow) from the `A_` sweeps.
  `base_*`: PGE accept-all (= the decoder alone under the mask). `strict_*`: PGE rejects
  every flagged shot; `strict_keep` is of the mask's candidates. `catch_rate` = 1 -
  strict_errors / base_errors. `mean_term_round` over candidates at the strict point.
  `ref_*`: the gap-alone sweep under the same mask (the `ref_decoder`'s own verdicts),
  at the strictest threshold keeping at least `strict_accepted` shots; empty when the
  cell has no gap decoder.
- `case_a_cells.csv`: cells = shots x observables, instances with several observables
  only. `block_*`: block gating (one verdict per shot), `per_obs_*`: per-observable
  gating, both at the strict point; `*_keep` is of `base_cells`.
- `ref_curves.csv`: every threshold row of each gap-alone sweep (`accept_rule` tells
  whether higher or lower values are accepted).
- `pge_curves.csv`: the prior-weight threshold curve within one PGE run (`A_` and `B_`
  sweeps), subsampled to about 20 rows per run, loosest first.
- `case_b.csv`: cultivation, decoder with every shot decoded. `rule`: `jit` (accept
  all), `mask_<name>` (direct postselection), `pge_strict` (one row per `ogs`).
  `keep` is of all shots. `catch_rate` is against the `jit` errors.
- `case_c.csv`: one row per (cell, over-grow, keep `target`). `r` = early-rejected
  fraction. `gap_*`: the tier-2 gap alone at the strictest threshold keeping >= target.
  `matched_*`: PGE strict then the gap, at the strictest tier-2 threshold keeping at
  least `gap_accepted` shots (`matched_reachable` false when PGE alone keeps fewer).
  `same_thr_*`: PGE strict in front of the gap at `tier2_threshold` (the gap's own
  point); `overlap` = fraction of PGE's rejects the gap would also have rejected.
- `cost.csv`: one row per (cell, over-grow) from the PGE run config and result:
  `core_seconds_per_shot` = sum over the view's chunks of seconds x workers, per shot (`workers` lists the chunks' pool sizes), `flagged_fraction` over all
  shots, `mean_term_round_strict` from the sweep under `term_mask`, cluster size
  columns from `max_cluster_check_nodes`.  The seconds are wall time of a pool on a
  shared machine (the over-grow 15 runs shared it with tesseract), so they are a
  rough cost indication, not a measurement; cluster size and termination are exact.

Last collected 2026-11-14 from 77 cells under `experiments/runs/`.
