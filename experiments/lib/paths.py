"""Repo-relative paths shared by the experiment scripts."""

import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PROTOCOLS = REPO / "protocols"
POSTSELECTORS = REPO / "postselectors"   # third-party gap estimators (submodules under <name>/upstream)
ALGORITHMS = REPO / "algorithms"          # package root of pge_jit.backends.*
PGE_JIT = ALGORITHMS / "pge_jit"          # bare-module imports inside pge_jit
DATA = REPO / "experiments" / "data"      # every generated instance (tests and campaigns; tracked)
RUNS = REPO / "experiments" / "runs"      # samples, PGE and decoder runs: bulk, gitignored
RESULT = REPO / "experiments" / "result"  # analysis outputs: small, tracked
CAMPAIGNS = REPO / "experiments" / "campaigns"   # campaign manifests (tracked)

for _p in (ALGORITHMS, PGE_JIT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
