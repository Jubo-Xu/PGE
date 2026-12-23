# Synthesis results, hardware v6 (2026-11-15)

The v6 RTL (commit 7ab2fd7; options stage2 steps 1, no FIFO bypass, late verdict, seed register)
on the same 15 designs as the v1 baseline in `../synthesis/` (same table sets, streams, geometry,
part xcvp1902-vsva6865-2MP-e-S, Vivado 2024.2, 5 ns target, out-of-context synth + impl).

- `results.csv / results.json / table.md / hierarchy.csv`: `hardware/synth/collect_synth.py` over the
  15 v6 bundles: `experiments/runs/synth_v6g/<set>__v6` (13), `experiments/runs/synth_v6/<set>__v6`
  (surface d11), `experiments/runs/synth_v6gc2/<set>__v6_cong2` (surface d9).
- `comparison_v1_v6.{csv,md}`: v1 vs v6 per design (Fmax, LUT, FF, BRAM, run time).

Flows: every design uses the default flow except surface d9, which failed routing with the default
flow (657 overlaps in one hot spot) and was implemented with `gen_synth.py --impl congestion`
(synth AlternateRoutability, opt Explore, place Explore + GPlace.ReduceCongestion.high +
DPlace.ReducePinDensity.high, phys_opt AggressiveExplore, route AlternateCLBRouting, post-route
phys_opt). Its Fmax is therefore not strictly comparable with the other rows.

Simulations: behavioural XSim of 10 shots per design, 0 verdict / round mismatches against the
model; no post-synthesis simulations at this stage (the netlists are saved in the run folders).
