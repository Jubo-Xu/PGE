# algorithms/

The PGE estimator in software.  Two layers:

- **`pge/`**: the implementation to use.  A pip-installable package with the
  C++ core (`pge/_core/`, pybind11, OpenMP over shots), the Python API
  (`pge.PGE`), the fixed-point mode that matches the hardware bit for bit, and
  the visualisation tools (`pge/visualization/`).
- **Python references**: the dense numpy chain at the top level and the
  streaming models in `pge_jit/`.  They follow the mathematics one to one
  (`H`, `L`, `T`, the null-space basis are explicit variables), are the golden
  models the C++ core and the hardware are tested against, and are kept for
  completeness.  They are slow (about 1 ms per detection event; the core is
  about 5 us).

```
algorithms/
├── pge/                 the package: _core/ (C++), estimator.py (API), visualization/, tests/
├── pyproject.toml, setup.py
├── pge_jit/             streaming reference models (round-by-round feed, pauses, per-observable gaps,
│                        fixed point) and their tests; clustering_jit_global_hardware.py is the
│                        golden model of the hardware
├── *.py                 dense reference chain: parity_matrix_construct -> incremental_rref(_batch)
│                        -> clustering(_overgrow(_batch)) -> prior_gap_estimation(_use)
├── test_python/         tests of the dense chain
└── run_tests.sh         runs every test group
```

## Install

```bash
pip install -e algorithms/ --no-build-isolation   # g++ >= 13 with OpenMP, pybind11, numpy
```

The build uses `-O3 -march=native`; set `PGE_PORTABLE=1` for an x86-64-v3
binary that runs on other machines, `PGE_DEBUG=1` for a debug build.  Runtime
dependency: numpy.  Stim is optional (a DEM can be given as a `stim.DetectorErrorModel`,
a file path or DEM text); matplotlib and scipy only for the exporter.

## Inputs and outputs

**Input.** A detector error model (flattened, as `stim.Circuit.detector_error_model()`
returns it; detector coordinates are needed only by the visualisation) and
detection events, either a bool array `(shots, n_det)` or Stim's packed `b8`
bytes.  The streaming round of a detector is the rank of its time coordinate
among the DEM's time coordinates.  The C++ core takes any DEM with at most 64
logical observables (one 64-bit flip mask per null vector).

**Parameters** of `pge.PGE(dem, ...)`:

| parameter | meaning | default |
|---|---|---|
| `over_grow_step` | exploration budget eta: growth steps after a cluster explains its syndrome | 0 |
| `bits_per_step` | batch size beta: faults absorbed per growth step | 1 |
| `gap_type` | `binary` (flag), `prior_weight` (weight of the lightest logical null vector), `fault_prior_weight`, `fault_virtual_weight`, `num_check`, `num_fault` | `prior_weight` |
| `aggregate`, `normalize` | how per-cluster gaps combine into the block gap (`min`, `max`, `sum`) | `min`, off |
| `quant` | `None` = float64; `(frac, weight, gap, vw)` bits = the hardware fixed point, e.g. `(4, 8, 16, 16)` | `None` |

**Output** of `decode_batch`, one entry per shot:

| field | meaning |
|---|---|
| `logical_error` | a logical-flipping null vector was found (the reject flag) |
| `gap` | block gap in nats; `+inf` = none found; binary: `-inf` / `+inf` |
| `gap_per_obs` | `(shots, n_obs)`: the same per logical observable (binary and prior_weight) |
| `termination_round` | first round the gap fell below `threshold` (`-1` = never) |
| `n_null_logical`, `n_null_stab`, `n_null_logical_obs` | null-basis vectors found, logical-flipping / stabiliser / per observable |
| `trajectory`, `trajectory_per_obs` | the gap after every round (`trajectory=True`) |
| `stats`, `null_vectors` | per-shot statistics, the null vectors themselves (`stats=True`, `null_vectors="logical"`) |

## Batch use

```python
import stim, pge

dem = stim.DetectorErrorModel.from_file("protocols/surface_code_memory/stim_dem/surface_d3r3p0.001.dem")
dets = dem.compile_sampler(seed=1).sample(100_000)[0]

est = pge.PGE(dem, over_grow_step=5, bits_per_step=4)
res = est.decode_batch(dets, threads=8)
keep = ~res.logical_error                      # post-selection: keep the unflagged shots

est = pge.PGE(dem, over_grow_step=5, bits_per_step=4, gap_type="binary", quant=(4, 8, 16, 16))
res = est.decode_batch(dets, threshold=0.0, early_stop=True)   # the hardware rule: stop at the first flag
res.gap == -float("inf"), res.termination_round                # rejected shots and the round they were rejected in
```

## Streaming use

There are two stream objects over the same engine.

**Cooperative stream: for simulation.**  The whole shot is already known (it
was sampled), the caller feeds it round by round and also owns the clock: the
engine grows only inside `step(budget)`, so a run is deterministic and
reproducible.  `est.split_rounds(dets)` cuts sampled shots into per-round
words.

```python
rounds = est.split_rounds(dets)                # list over rounds of (shots, bytes) words
s = est.stream()                               # threshold 0 for binary, none otherwise
for shot in range(len(dets)):
    s.begin()
    for r in range(est.total_rounds):
        s.feed_round(rounds[r][shot])          # this round arrived
        s.step(budget=50)                      # at most 50 growth steps; returns early when Decided or Idle
        if s.decided:
            break                              # the remaining rounds are never needed
    s.rejected, s.gap, s.result()              # result(): one decode_batch row plus the decision round and step
```

**Threaded stream: the online version.**  The engine runs on its own thread
and works while the next round is still being measured; `begin` and
`feed_round` return at once.  One live shot looks like this:

```python
ts = est.stream(threaded=True)                 # engine thread starts here
ts.begin()                                     # a new shot
for r in range(est.total_rounds):
    bits = measure_round(r)                    # your syndrome source: bool over est.model.round_dets(r)
    if not ts.feed_round(bits):                # returns at once; False = already decided, stop sending
        break
res = ts.next_result()                         # blocks until this shot's decision (often before the last round)
res["rejected"], res["gap"], res["decision_round"], res["t_result"] - res["t_begin"]
ts.close()                                     # or use it as a context manager
```

`feed_round` also takes the packed word, `feed_shot(words)` pushes a whole
shot, several shots may be in flight (`begin` again; results stay in shot
order), and `est.stream(threaded=True, on_result=cb)` delivers each result to
a callback instead.  `ts.wait_idle()` returns once the engine has worked through
every pushed round (a producer that waits for it before the next round gets
exactly the batch result).  Like the FPGA, the threaded stream is timing dependent: a
source slower than the engine reproduces `decode_batch`; a faster one has
later rounds seeded while earlier clusters still grow.
`est.simulate_schedule(dets, period)` measures that effect deterministically
(time counted in growth steps).

## Visualisation

`pge.visualization` records a shot event by event (round arrivals, growth
steps, merges, pauses, null vectors, the decision) and renders the record as a
self-contained interactive web page or as matplotlib figures and videos.

```python
import numpy as np
from pge.visualization import record, write_html

est = pge.PGE(dem, over_grow_step=5, gap_type="binary")
res = est.decode_batch(dets, threshold=0.0, early_stop=True)
sel = list(np.flatnonzero(res.gap == -np.inf)[:2]) + list(np.flatnonzero(res.gap > -np.inf)[:1])
tr = record(est, dets[sel], dem=dem, threshold=0.0, name="surface d3")
write_html(tr, "surface_d3.html")               # open in any browser, works offline
tr.save("surface_d3.json")                      # for the exporter below
```

```bash
python -m pge.visualization.export surface_d3.json --shot 0 --event 12 --view 3d --out step12.pdf
python -m pge.visualization.export surface_d3.json --shot 0 --view slices --out rounds.pdf   # every round of that event
python -m pge.visualization.export surface_d3.json --shot 0 --video shot0.gif --view 3d --every step --fps 3
```

The page shows the decoding hypergraph over (x, y, round), the syndrome
frontier, one colour per cluster (growth in the full colour, over-grow in a
lighter shade), the envelope of a cluster once it is valid, logical-flipping
null vectors in purple, a per-round slice view (S key) and a multi-shot
timeline.  `pge/visualization/examples/` holds six finished pages (surface d3,
BB [[72,12,6]], cultivation 3/9; binary and prior-weight gap).  A page holds
the owner of every detector after every event, so keep it to a few shots
(1-3 MB).

<p align="center"><img src="../docs/media/app_3d.gif" width="92%" alt="the 3D view of the cultivation example page"></p>

The 3D view of `examples/cultivation_d3d9_binary.html` played at 2x and
orbited with the mouse: the shot is rejected at round 7 of 11, four rounds
before its last syndrome round.

<p align="center"><img src="../docs/media/app_slice.gif" width="92%" alt="the slice view of the same page"></p>

The slice view of the same shot: one round at a time, following the event
(a cluster's envelope is cut by the round's plane; triangles mark hyperedges
that continue into other rounds).

## Reference implementations

`parity_matrix_construct.py` builds `H`, `L` and the fault priors from a DEM;
`incremental_rref.py` / `incremental_rref_batch.py` keep the GF(2) RREF of a
growing cluster (transformation `T`, null-space basis `Z`, transformed
syndrome); `clustering.py`, `clustering_overgrow.py`,
`clustering_overgrow_batch.py` grow and merge clusters; `prior_gap_estimation_use.py`
reads the gaps off the logical-flipping null vectors.  `pge_jit/` is the
streaming form: rounds arrive one at a time, clusters pause on faults whose
detectors have not arrived, the gap is available after every round;
`clustering_jit_hardware.py` is the hardware algorithm in float or fixed point,
`clustering_jit_global_hardware.py` the detector-indexed engine the SystemC
model and the RTL implement.  `pge/tests/` compares the core against them shot
for shot on the stored instances (fixed point: bit-identical).

## Tests

```bash
bash algorithms/run_tests.sh                                  # dense chain, pge_jit, pge
cd algorithms && python -m pytest -q pge/tests                # the package alone
```
