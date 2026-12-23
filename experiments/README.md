# experiments

The software evaluation of PGE: instances from `protocols/`, sampled shots, PGE
and reference-decoder runs, acceptance sweeps, tables and the paper figures.
Two ways to use it: reproduce the paper (artifact evaluation) or run your own
experiments with the same scripts.

Run everything from the repository root with the `pge` conda environment
(`python` below) after `pip install -e algorithms/`.  The figures use the font
*Linux Libertine O* (the ACM template's font), which the environment files do
not install: get it (Debian / Ubuntu package `fonts-linuxlibertine`, or the OTF
files from the Libertine project) and clear matplotlib's font cache
(`rm -r ~/.cache/matplotlib`) before `reproduce.py figures`; with a substitute
font the text extents differ and `plot_case_b.py` stops with "no clear height
for the bracket".

## Artifact evaluation

```bash
python experiments/reproduce.py figures      # every figure from the tracked CSV tables, seconds
python experiments/reproduce.py quick        # one small cell end to end, about a minute
python experiments/reproduce.py full --workers 40   # the whole grid; --dry-run prints every command
```

| Level | Needs | Produces |
|---|---|---|
| `figures` | the repository only | `result/figures_reproduced/<case>/` from `result/figures/<case>/*.csv` (the values plotted in the paper, one CSV per figure); compare with the tracked PDFs |
| `quick` | the environment, the C++ core | the surface-code d = 3 cell at p = 0.001 under `runs/`: instance, 20000 shots, PGE, pymatching and its complementary gap, acceptance sweeps; prints the decoder's LER and PGE's strict operating point |
| `full` | a many-core machine (several hundred core-hours; 64 GB RAM for the pooled BB sweeps), the SystemC emulator built for the latency runs | every campaign, sweep and table under `runs/` and `result/tables/`, the figures in `result/figures/`, the hardware latency runs under `runs/hw_latency/` |

`full` runs the campaign manifests of `campaigns/` in order (the standard grid,
the over-grow sweep, the pooled BB cells, cultivation at over-grow 30 / 50, the
fold-transversal cultivation circuits, the fixed-point ablation), then
`batch_sweep.py`, `collect.py`, the five software figure scripts, the emulator
latency runs of the synthesized designs and `plot_latency.py`.  Every step
skips the outputs it finds, so an interrupted run continues when started
again; `--only TEXT` runs the steps whose name contains TEXT, `--skip-hardware`
leaves the latency runs out.  The campaigns run PGE with the C++ core
(`--backend cpp`); the paper's numbers came from the Python model, which the
core reproduces shot for shot (`tests/test_cpp_core.py`).  The FPGA synthesis
itself is not repeated unless `--with-vivado` is given (Vivado 2024.2,
`hardware/synth/vivado.env`; hours per design): the latency runs clock each
design at the Fmax recorded in `result/synthesis_v6/results.csv`.

Which script makes which figure:

| Figure | Script | Inputs |
|---|---|---|
| case A: LER improvement and rounds saved | `analyze/plot_case_a.py` | `A_` sweeps |
| case B: rejection vs LER against direct post-selection | `analyze/plot_case_b.py` | `B_` sweeps, samples |
| case C: PGE in front of a decoder gap | `analyze/plot_case_c.py` | `C_` sweeps and their runs |
| per-observable flags on BB codes | `analyze/plot_per_obs.py` | PGE runs |
| float vs fixed point | `analyze/plot_quant.py` | paired PGE runs, decode runs |
| hardware latency and deadlines | `analyze/plot_latency.py` | `runs/hw_latency/` |

Each writes `result/figures/<case>/` with the PDF, a PNG and a CSV of every
plotted value; `--from-csv` redraws from that CSV.  `result/tables/` holds the
flat tables of every operating point (`collect.py`; its README defines the
columns), `result/synthesis_v6/` the synthesis results, `result/hw_latency_v6/`
the latency summaries.

## Running your own experiments

```
data/<protocol>/<name>/        instances: meta.json, circuit.stim, dem.dem [, postselect.json, derived DEMs]
runs/<protocol>/<name>/        samples/s<seed>/, pge/<run>/, decode/<run>/, sweep/<sample key>/, hw/
                               (bulk, gitignored; setup_local.sh links it to local disk)
result/                        tables and figures (small, tracked)
campaigns/*.json               manifests: grid x shots x PGE configuration x decoders
```

The chain for one cell, each step a script under `generate/` or `analyze/`:

```bash
python experiments/generate/make_instance.py bb_code_memory -- --code "[[72,12,6]]" --p 0.001
python experiments/generate/sample.py bb_n72d6r6p0.001 --seed 7 --shots 20000
python experiments/generate/run_pge.py bb_n72d6r6p0.001 --seed 7 --shots 20000 --backend cpp --workers 8
python experiments/generate/run_decoder.py bb_n72d6r6p0.001 --seed 7 --shots 20000 --decoder bposd
python experiments/generate/run_decoder.py bb_n72d6r6p0.001 --seed 7 --shots 20000 --decoder bplsd_cluster
python experiments/analyze/acceptance_sweep.py bb_n72d6r6p0.001 --seed 7 --shots 20000 \
    --decode bposd --pge cpp__prior_weight                       # case A: PGE after the decoder
python experiments/analyze/acceptance_sweep.py bb_n72d6r6p0.001 --seed 7 --shots 20000 \
    --decode bplsd_cluster --pge cpp__prior_weight --tier2 bplsd_cluster   # case C: PGE, then a gap
```

- `make_instance.py <protocol> -- <generator args>` runs the protocol's
  `generate.py` into `data/`; the name is the generator's.
- `sample.py` draws a stream of shots: chunk k of stream `s<seed>` is stim seed
  `seed + k`, so a stream can grow without changing a stored shot, and every
  consumer works on "the first n shots of stream s" (`--seed --shots`).
- `run_pge.py` stores the gap trajectory of every shot (and per observable):
  `--backend cpp|python_sync_hardware|python_sync_global_hardware`, `--gap-type`,
  `--ogs` (over-grow), `--bps`, `--quant f,w,g` or `--float`.  No threshold is
  applied: thresholds and masks belong to the analysis.
- `run_decoder.py` stores predictions, errors and the decoder's soft output:
  `pymatching`, `pymatching_gap` (complementary gap), `bposd`, `bplsd_cluster`
  (cluster gap, `postselectors/`), `tesseract`, `chromobius`; `--dem`, `--mask`
  (a protocol's post-selection rule, `none` otherwise), `--decode-all`.
- `acceptance_sweep.py` writes one JSON of operating points under
  `runs/<protocol>/<name>/sweep/`: case A = PGE after the protocol's own
  post-selection; case B = `--mask none` on a `--decode-all` run, PGE replaces
  direct post-selection; case C = `--tier2` a run with a gap soft output.
- `campaign.py <manifest>` runs the chain for every cell of a manifest and
  skips what exists; `batch_sweep.py <manifest> --ogs ...` sweeps every cell;
  `collect.py` turns the sweeps into `result/tables/*.csv`.  A new campaign is
  a new manifest (copy `campaigns/standard.json`).
- Hardware: `run_hw_batch.py <instance> --seed --shots --ogs --period-us --clock-mhz`
  compiles the instance into hardware tables and streams the sample through the
  SystemC model and the Verilator RTL; `run_hw_synth.py` builds Vivado bundles;
  `run_hw_latency.py` is the latency study of the synthesized designs.

Rules the scripts rely on: a mask is a per-shot reject flag and never changes a
DEM; a streaming round is the rank of a detector's time coordinate; a run folder
holds one `chunk<k>.npz` per sample chunk plus `config.json`, computes only the
chunks it lacks, and never recomputes a stored one (`--force`).

Tests: `python -m pytest -q experiments/tests protocols/tests`.
