# postselectors

Third-party gap estimators that the evaluation can use as a post-selection
signal next to PGE (for instance as the second tier after PGE).  One folder per
estimator, holding its upstream repository as a git submodule plus anything we
need to run it unchanged:

```
postselectors/<name>/
├── upstream/            submodule, pinned; imported from upstream/src, never pip-installed
├── README.md            pin, licence, what we use, how it is wired into experiments/
└── patches/ + apply_patches.sh   only when a patch is unavoidable (none so far)
```

This folder holds only the upstream code.  The glue that runs an estimator
inside the experiments (build it from the instance's DEM, decode a batch of
shots, return the predictions and the confidence value) is a small adapter
class in `experiments/lib/decoders.py`, next to the adapters of the ordinary
decoders.  So every decoder and post-selector is chosen the same way
(`--decoder <name>`) and its runs are stored under the same naming scheme.
The complementary gap of a matching decoder is not third-party code and has no
folder here; `experiments/lib/decoders.py` computes it itself (`pymatching_gap`).

Entries:

- `ldpc_post_selection`: cluster-based post-selection for general QLDPC codes
  (Lee, English, Bartlett, arXiv:2510.05795).  BP+LSD with cluster size / LLR
  norm fractions as the confidence metric.

## Adding one

1. `git submodule add <url> postselectors/<name>/upstream`, pin the commit, set
   `ignore = dirty` in `.gitmodules`; add the checkout to `setup_local.sh`'s
   `init_postselectors`.
2. Write `postselectors/<name>/README.md`: pin, licence, what the estimator
   computes, what its soft output means and in which direction it is better.
3. Add a `Decoder` subclass to `experiments/lib/decoders.py` and register it in
   `DECODERS`: `name`, `default_dem`, `decode(dets) -> (predictions, soft)`,
   and for a thresholdable soft output `soft_is_gap = True` with
   `soft_higher_is_better`.  Import the package from `upstream/src` by path.
4. Pin its extra dependencies in `environment.yml` / `requirements.txt` and add
   a case to `experiments/tests/test_decoders.py`.  The run and sweep scripts
   then accept `--decoder <name>` without further changes.
