# Hardware latency, v6, emulator batch run (2026-11-15)

`hardware/emulator` `pge_batch` (cycle-accurate SystemC, == RTL) on the 15 synthesized designs of
`../synthesis_v6/`, each clocked at its own v6 Fmax.

- Shots: the first 1000 shots of each design's s1 sample (the sample the synthesis stream comes
  from), run as 20 parts of 50 shots; shots are independent (round 0 of a shot is pushed when the
  previous shot's result and reset are done).
- PGE: over-grow 15, 4 bits per step, 16 banks, quant 4,8,16,16, C by the rule (bundle table sets);
  v6 options stage2 steps 1, no FIFO bypass, late verdict, seed register.
- Arrival: one syndrome round every 1 us and every 1 ms, i.e. round(Fmax) and round(1000 Fmax)
  cycles.
- `summary.csv` / `summary.txt`: per design and period, counts, `verdict_differs` (vs
  the golden model, which grows each round to quiescence before the next: at 1 ms always 0; at 1 us
  the hardware has rounds queued and seeds them before growing, a schedule effect, not an error),
  time from the last round's arrival to the result (`after_last`) for accepted shots and for every
  shot finishing at or after the last round, the lead of early rejects (how long before the last
  round they finish) and the reset walk. All times in microseconds.
- Raw per-shot CSVs (regenerable, not tracked): `experiments/runs/hw_latency/v6/<instance>/
  part*/ogs<k>/p<cycles>_dl/shots.csv`.

Error rates are the highest campaign p of each code (synthesis grid), so most BB shots are rejected.

## p = 0.001 on the same hardware (`*_p0.001.*`)

The same 15 designs at p = 0.001 (cultivation d5d11 was already at 0.001: same tables, same rows).
Each p = 0.001 instance is compiled with the synthesized design's banks, bps, quant and C (forced,
not the rule) and the first 1000 shots of stream s1 are run as above.  Every p = 0.001 table set
has the synthesized geometry (W, RREF depth, entries, DMAX, C, banks, m checked equal), so only
memory contents differ and the v6 Fmax is used unchanged.  Raw outputs (regenerable):
`experiments/runs/hw_latency/v6_p001/`.

Both runs are reproduced by `experiments/generate/run_hw_latency.py` (`--family v6_p001`, the
default, or `--family v6 --p <grid p>`); `experiments/analyze/plot_latency.py` reads them and
writes `result/figures/latency/` (the `latency_1ms_summary.csv` there is the newer form of
`summary*.csv`, with the deadline columns).
