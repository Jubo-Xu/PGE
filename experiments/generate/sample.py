#!/usr/bin/env python
"""Grow an instance's sample stream to at least a number of shots.

    sample.py <instance> --seed 1 --shots 2000000 [--chunk-shots N] [--runs-root DIR]

<instance> as for Instance.load: an instance folder, <protocol>/<name>, or a
bare name.  Stream runs/<protocol>/<name>/samples/s<seed>/ is created when
missing (chunk size --chunk-shots, default --shots) and grown in whole chunks;
stored chunks are never redrawn.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lib import paths                 # noqa: E402
from lib.instance import Instance     # noqa: E402
from lib.samples import Samples       # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instance")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--shots", type=int, required=True, help="grow the stream to at least this")
    ap.add_argument("--chunk-shots", type=int, help="chunk size of a new stream (default: --shots)")
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    a = ap.parse_args(argv)
    inst = Instance.load(a.instance, a.data_root)
    before = Samples(Samples.dir_for(inst, a.seed, a.runs_root)).available \
        if Samples.dir_for(inst, a.seed, a.runs_root).exists() else 0
    s = Samples.get(inst, a.seed, a.shots, a.runs_root, a.chunk_shots)
    print(f"{s.dir}: {s.available} shots stored in {s.n_chunks} chunk(s) of {s.chunk_shots} "
          f"({s.available - before} drawn now); first {s.shots}: "
          f"{s.dets.any(axis=1).mean():.3f} with a detection event, observable flip rate "
          f"{s.obs.mean(axis=0).round(4).tolist()}")


if __name__ == "__main__":
    main()
