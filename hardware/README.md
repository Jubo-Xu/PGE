# hardware

The PGE hardware implementation and its flow: a compiler turns a circuit into
memory images, a cycle-accurate SystemC model and the SystemVerilog RTL run the
same vectors and shot streams, Vivado synthesizes the RTL for one circuit.

```
hardware/
├── compiler/pge/        stim circuit or DEM + hardware config -> table set (memory images, manifest, report)
├── emulator/            SystemC model of every block, unit tests (ctest), tools/pge_batch (shot stream -> latency)
├── rtl/                 SystemVerilog sources (src/), testbenches, scripts/vsim.sh, scripts/pge_batch.sh
├── synth/               Vivado flow: gen_synth.py, run_synth.sh, collect_synth.py
└── verification/pge/    vector generators, generated vectors and shot streams shared by emulator and RTL tests
```

The flow for one circuit is compile (1) -> shot stream (4) -> SystemC or
RTL batch run (4) -> Vivado bundle (5).  Sections 2 and 3 are the unit and
vector tests of the model and the RTL.

## 1. Compile a circuit

```
python hardware/compiler/pge/cli.py <circuit> <config.json> [--out DIR] [--banks B] [--ports-per-bank P]
                                    [--time-limit S] [--workers N] [--mem bin|hex]
python hardware/compiler/pge/validate.py <table set>        # the golden model replayed on the images
```

Inputs:

- `<circuit>`: a flattened stim circuit (`.stim`: detector coordinates carry
  the time, no `REPEAT` / `SHIFT_COORDS`; the generators under `protocols/`
  write such files) or a detector error model (`.dem`).  Any path.
- `<config.json>`: the hardware parameters.  `memory.banks` (a power of two)
  and `memory.ports_per_bank`; `engine.max_bits_per_step` (faults added per
  growth step) and `engine.max_clusters` (cluster slots C; `null` = the
  detector count); `quant.frac_bits`, `weight_bits`, `gap_bits`, `vw_bits`
  (the fixed-point widths); `cpsat.time_limit_s`, `num_workers` (the bank
  partition solver).  `name` names the output.  The repository's config is
  `compiler/pge/data/config_b16_m4_q16.json`.  The `--banks`, `--ports-per-bank`,
  `--time-limit` and `--workers` options override the matching field for one
  run without changing the output name; `manifest.json` records the values
  actually used.

Output: `<out>/<config name>__<circuit file name without extension>/` with
`manifest.json` (every geometry parameter the later tools read: width W,
depth, banks, C, rounds, fixed-point widths), `mem/` (one image per table),
`flat/` (the same files linked by bare name, the view the RTL loads), `json/`,
`report.txt`, and copies of the circuit and the config.

```bash
python hardware/compiler/pge/cli.py protocols/surface_code_memory/stim_circuit/surface_d3r3p0.001.stim \
    hardware/compiler/pge/data/config_b16_m4_q16.json --out out/tables --banks 8
python hardware/compiler/pge/validate.py out/tables/pge_b16_m4_q16__surface_d3r3p0.001
```

The partition is CP-SAT; a time-limited solve prints a warning because the
relabelling is then not reproducible across machines.  Raise `--time-limit`
until the status is OPTIMAL for a set you want to keep.
`experiments/generate/run_hw_batch.py` writes such configs for an experiment
instance and sizes C from a sample.

## 2. SystemC model

```bash
cd hardware/emulator && source env.sh
cmake -B build -S . && cmake --build build -j      # SystemC 3.0.1, cmake >= 3.20 (see env.sh)
ctest --test-dir build                             # one test per block + vector-driven runs
```

Every block of the RTL has a SystemC twin with the same ports and latencies;
the RTL is a port of this model, and both consume the vectors under
`verification/pge/`.  ctest only replays those vectors; to run your own shots
through the model use `build/pge_batch` (section 4).

## 3. RTL (Verilator)

```bash
cd hardware/rtl
scripts/vsim.sh testbench/pge/tb_PGE.sv src/lib/*.sv src/pge/*.sv src/pge/rref/*.sv -Wno-MULTITOP \
    -GMEM_DIR='"../verification/pge/tables/pge_b16_m4_q16__surface_d3r3p0.001/flat/"'
```

`vsim.sh <tb.sv> <src.sv>...` builds and runs one testbench; the per-table-set
`-G` parameters are listed in each testbench header (`scripts/pge_params.py`
prints them from a manifest).  The unit testbenches under `testbench/lib` run
from that folder (bare-name memory files).

## 4. Shot streams and latency

Three steps: a table set (section 1), a shot stream, a batch run.

```bash
# shots -> stream: round words in the table set's bank order + the model's verdicts
python hardware/verification/pge/gen_shot_stream.py --tables <table set> --out-dir <stream> \
    --dets shots.b8 --shots 1000 --expected --over-grow 15
# the same stream through the SystemC model and through the RTL
hardware/emulator/build/pge_batch <table set> <stream> --out <dir> --period 200 --over-grow 15
hardware/rtl/scripts/pge_batch.sh <table set> <stream> --out <dir> --period 200 --over-grow 15
```

`--dets` is a stim `b8` detection-event file (one shot after another, the
detectors of a shot bit-packed least significant bit first); from a boolean
numpy array `dets` of shape (shots, detectors) it is
`np.packbits(dets, axis=1, bitorder="little").tobytes()`, and the experiments'
samples store exactly this.  Without `--dets` the generator samples
`--shots` shots from the set's DEM (`--seed`).  `--expected` records the
golden model's verdict and rejection round per shot, which the batch tools
compare against (`--strict` makes a mismatch an error).

Rounds of a shot arrive `--period` cycles apart (or `--gaps g1,g2,...`);
shots are independent.  Both tools write the same files: `shots.csv` (per
shot: verdict, rounds consumed, cycles to the result and after the last round,
agreement with the model), `deadlines.csv` (whether the design had caught up
at every round arrival) and `summary.json` (counts and latency percentiles),
and agree cycle for cycle.  The pipeline options of the synthesized design are
`--stage2-steps 1 --no-fifo-bypass --late-verdict --seed-reg` (both tools).
Verdicts equal the model's exactly on a slow schedule; under fast arrivals the
top seeds buffered rounds before growing, which can move the rejection round.

## 5. Synthesis (Vivado)

```bash
cp hardware/synth/vivado.env.example hardware/synth/vivado.env   # once: where your Vivado is (see below)
python hardware/synth/gen_synth.py <table set> --stream <stream> --out-dir out/synth \
    --stage2-steps 1 --no-fifo-bypass --late-verdict --seed-reg --period-ns 5
hardware/synth/check_bundle.sh out/synth/<set>          # the bundle's testbench here, with Verilator
hardware/synth/run_synth.sh out/synth                   # synth, behavioural and post-synthesis XSim; local or remote
python hardware/synth/collect_synth.py out/synth --out result
```

A bundle is self-contained (RTL, a parameter-free wrapper with the set's
literal parameters, memory images, the batch testbench and its stream,
`tcl/synth.tcl`, XSim scripts), so any Vivado installation can run it.
`run_synth.sh` runs the stages `synth`, `sim_behav`, `sim_post` per bundle,
skipping finished ones, and needs to know where Vivado is: it reads
`hardware/synth/vivado.env`, which is not in the repository (it is machine
specific and gitignored), so copy `vivado.env.example` to that name first and
edit it; the same variables may be exported in the environment instead.
`VIVADO_MODE=local` runs on this machine with the installation's
`settings64.sh`; `VIVADO_MODE=remote` copies each bundle to an ssh host (key
login, rsync on both sides), runs it there and fetches the reports back.
`VIVADO_STAGES="synth"` skips the simulations (the sim stages need XSim, which
ships with Vivado).  `collect_synth.py` tabulates utilization, Fmax and the
simulation outcomes.

Settings used for the paper, recommended unless you have a reason to differ:
Vivado 2024.2, part `xcvp1902-vsva6865-2MP-e-S` (Versal Premium VP1902, the
default `--part`; it needs a licence for that device), out-of-context
synthesis with a 5 ns clock target (`--period-ns 5`; Fmax is read from the
worst slack, so the target only has to be unreachable), the default
implementation flow, 16 banks, fixed point 4.8.16.16 and the four pipeline
options in the command above.  To target another FPGA pass its part number
with `--part`; other Vivado versions are untested.

The paper's designs are built by `experiments/generate/run_hw_synth.py`; their
results are in `experiments/result/synthesis_v6/` and the latency study in
`experiments/result/hw_latency_v6/` (`experiments/README.md`).

Tests: `python -m pytest -q hardware/compiler hardware/verification` and the
ctest above.
