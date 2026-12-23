# protocols

Test protocols: one folder per family, each with a `generate.py` that builds
the circuit for arbitrary parameters, and the stored instances the tests and
hardware tables use.

```
<protocol>/generate.py      parameters + --noise {uniform-depolarizing,circuit-level-SI1000} --p --basis --rounds
<protocol>/stim_circuit/    generated circuits (flattened)
<protocol>/stim_dem/        their detector error models (flattened, no decomposition)
common.py                   shared noise model, DEM construction and file layout
```

All protocols build an ideal circuit and apply the cultivation package's
noise model (`gen.NoiseModel`), so instances at the same `p` are comparable.

```bash
python protocols/magic_state_cultivation/generate.py --d1 3 --d2 9 --p 0.001   # cultivation_d3d9p0.001
python protocols/surface_code_memory/generate.py --d 5 --p 0.001               # surface_d5r5p0.001
python protocols/bb_code_memory/generate.py --code "[[72,12,6]]" --p 0.001     # bb_n72d6r6p0.001
```

- `magic_state_cultivation/upstream` is the
  [magic-state-cultivation](https://github.com/Strilanc/magic-state-cultivation)
  submodule; `apply_patches.sh` applies our patches (run by `setup_local.sh`).
- `bb_code_memory/bb_circuit.py` adapts the IBM syndrome-extraction schedule
  from [SlidingWindowDecoder](https://github.com/gongaa/SlidingWindowDecoder) (MIT).
- `fold_surface_cultivation/` is an import, not a generator: the two
  fold-transversal cultivation circuits (fault distance 3 and 5, p = 0.001)
  released with [MSC-data](https://github.com/rohanmehtagithub/MSC-data)
  (CC-BY-4.0), relabelled to dense integer rounds; see its README.

## Adding a protocol

1. Create `protocols/<name>/generate.py` with the shared options
   (`--noise --p --basis --rounds --name --out-dir --no-dem`) plus the
   protocol's own parameters; build the ideal circuit, then call
   `common.add_noise` and `common.write_instance` so the instance lands in
   `stim_circuit/` and `stim_dem/` under the naming rule
   `<protocol>_<params>p<p>` (for example `surface_d5r5p0.001`).  The DEM must
   be flattened with detector time coordinates: the streaming round of a
   detector is the rank of its time coordinate.
2. If the protocol has its own reject rules, add `postselect.py` writing
   `postselect.json` (named detector masks, optional derived DEMs); the
   experiments read it through `experiments/lib/postselect.py`.
3. Store the instances the tests use and add `protocols/tests/test_<name>.py`
   (detector / fault counts, round order, mask sizes).  Add a `parse_cell`
   pattern in `experiments/analyze/collect.py` so the collector can label its
   cells.  `experiments/generate/make_instance.py <name> -- <args>` then
   creates instances under `experiments/data/`.
