# PGE: just-in-time logical-ambiguity estimation for fault-tolerant quantum computing

PGE is a just-in-time estimator of *logical ambiguity* for fault-tolerant
quantum computing.  As syndromes arrive, it checks whether the explored fault
space admits competing explanations of the same syndrome with different
logical effects.  It reports such ambiguity separately for each logical
observable, as a flag or a weight-based gap, without decoding or model
training.

PGE works on any detector error model (DEM), so on any code, protocol and
noise model Stim can describe, and it decides early: a shot can be rejected
before its last syndrome round is measured.  A hardware implementation
(compiler, SystemC model, RTL, FPGA synthesis flow) runs the same algorithm
within syndrome-round deadlines.  The method and its evaluation are described
in the paper [arXiv:2612.43791](https://arxiv.org/abs/2612.43791).

The soft information PGE produces can feed a downstream decoder or confidence
estimator, drive post-selection, serve as the input of logical-level error
mitigation on top of QEC, or steer adaptive changes of a protocol while it
runs.  This repository demonstrates post-selection: PGE as an additional
filter behind a protocol's own rules, as an early tier in front of a
decoder-based confidence filter, and as a tunable replacement of a protocol's
reject-on-detection rule.

<p align="center">
  <img src="docs/media/surface_d3.gif" width="32%" alt="PGE on a surface-code memory">
  <img src="docs/media/bb_n72d6r6.gif" width="32%" alt="PGE on a bivariate-bicycle memory">
  <img src="docs/media/cultivation_d3d9.gif" width="32%" alt="PGE on magic-state cultivation">
</p>

Left to right: a d = 3 rotated surface-code memory, a [[72,12,6]]
bivariate-bicycle memory, and colour-code magic-state cultivation (d = 3) with
its escape into a d = 9 surface code; uniform depolarising noise, p = 0.001.
Each animation is one shot: the decoding hypergraph over (x, y, round), the
syndrome frontier rising as rounds arrive, clusters growing from the fired
detectors (an envelope is drawn around a cluster once it is valid), and the
logical-flipping null vector that ends the shot.  Interactive versions of
these and three more are in
[`algorithms/pge/visualization/examples/`](algorithms/pge/visualization/examples/)
(download a page and open it in a browser; everything is inlined).

## Repository layout

```
PGE/
├── algorithms/      the estimator: pip-installable package `pge` (C++ core, Python API, visualisation)
│                    and the Python reference implementations it is checked against
├── experiments/     data generation, analysis and paper figures; reproduce.py for artifact evaluation
├── protocols/       circuit + DEM generators and stored instances (surface, colour, BB, cultivation)
├── postselectors/   third-party confidence post-selectors used as baselines (upstream submodules)
├── hardware/        compiler (DEM -> hardware tables), SystemC model, RTL, Verilator and Vivado flows
└── docs/            architecture notes and the media above
```

Each folder has a README: [`algorithms`](algorithms/README.md) for the API and
the visualisation, [`experiments`](experiments/README.md) for reproducing the
paper and running your own experiments, [`protocols`](protocols/README.md)
and [`postselectors`](postselectors/README.md) for adding a protocol or a
baseline, [`hardware`](hardware/README.md) for the hardware flow.

## Install

```bash
git clone --recurse-submodules https://github.com/Jubo-Xu/PGE.git
cd PGE
conda env create -f environment.yml && conda activate pge   # or: pip install -r requirements.txt
./setup_local.sh                 # applies the submodule patches; outputs stay in the repository
./setup_local.sh /data/$USER     # same, with out/, experiments/runs/ and hardware/emulator/build symlinked to /data/$USER/PGE_outputs
pip install -e algorithms/       # builds the C++ core and installs the `pge` package
```

## Using PGE

```python
import stim, pge

dem = stim.DetectorErrorModel.from_file("protocols/surface_code_memory/stim_dem/surface_d3r3p0.001.dem")
dets = dem.compile_sampler(seed=1).sample(10_000)[0]

est = pge.PGE(dem, over_grow_step=5, bits_per_step=4)   # exploration budget eta = 5, batch beta = 4 (the paper's beta)
res = est.decode_batch(dets)
res.logical_error    # per shot: a logical-flipping null vector was found (the reject flag)
res.gap              # per shot: prior weight of the lightest one, in nats (+inf when none)
res.gap_per_obs      # (shots, n_obs): the same per logical observable
```

The same run as just-in-time post-selection with early termination: the binary
mode decides at the first logical-flipping null vector and stops growing that
shot.

```python
est = pge.PGE(dem, over_grow_step=5, bits_per_step=4, gap_type="binary")
res = est.decode_batch(dets, threshold=0.0, early_stop=True)
res.logical_error       # the same reject flags as above
res.termination_round   # round (from 0) of the decision, -1 = accepted; here 56 % of the
                        # rejected shots are decided before the last round (round 3)
```

`est.stream()` is the online form: feed the rounds one at a time and read the
decision as soon as it is made.  [`algorithms/README.md`](algorithms/README.md)
covers the inputs and outputs, the streaming modes, the fixed-point mode that
matches the hardware bit for bit, and the visualisation tools.

## Artifact evaluation

```bash
python experiments/reproduce.py figures   # every figure and table from the stored results, minutes
python experiments/reproduce.py quick     # the method end to end on one small circuit, about a minute
python experiments/reproduce.py full      # the campaigns; --dry-run prints every command
```

[`experiments/README.md`](experiments/README.md) says what each level needs
and produces, which script makes which figure, and how to run new experiments
with the same scripts.

## Hardware

[`hardware/README.md`](hardware/README.md) walks through the flow: compile a
DEM into the hardware tables, run the SystemC model, run the RTL under
Verilator, synthesise and simulate on an FPGA with Vivado.

## Tests

```bash
bash algorithms/run_tests.sh                                   # reference, pge_jit and pge tests
python -m pytest -q experiments/tests protocols/tests          # experiments and protocols
```

## Citing

If you use PGE in your research, please cite:

```bibtex
@misc{xu2026pge,
      title={Online Logical-Ambiguity Estimation and Postselection for Fault-Tolerant Quantum Computing},
      author={Jubo Xu and Zhenyu Cai and Hongxiang Fan},
      year={2026},
      eprint={2612.43791},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2612.43791},
}
```

## Contact

For any questions or concerns, please [email me](mailto:jx1820@ic.ac.uk).

## License

See [LICENSE](LICENSE).
