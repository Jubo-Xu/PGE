# hardware/synth

Vivado synthesis of the PGE top for one table set, plus the batch testbench on
the RTL and on the synthesized netlist.  The flow and the commands are in
[`../README.md`](../README.md) (section 5).

- `gen_synth.py <table set> --stream <stream> --out-dir DIR [options]` builds a
  self-contained bundle `DIR/<set>/`: `src/` (RTL), `top/pge_top.sv` (the set's
  literal parameters), `mem/` (images), `sim/` (testbench + stream),
  `tcl/synth.tcl`, `sim_behav.sh`, `sim_post.sh`, `bundle.json`.
- `check_bundle.sh DIR/<set>` runs the bundle's testbench with Verilator.
- `run_synth.sh DIR [<set> ...]` runs `synth`, `sim_behav`, `sim_post` per
  bundle (each skipped when its `runs/<stage>/summary.json` exists), locally or
  on a remote host (`vivado.env`, copy from `vivado.env.example`).
- `collect_synth.py DIR --out OUT` tabulates circuit, geometry, utilization,
  Fmax and the simulation outcomes (`results.csv`, `table.md`, `hierarchy.csv`).
