#!/usr/bin/env python
"""Run one PGE configuration over one sample of an instance.

    run_pge.py <instance> --seed 7 --shots 20000
        [--backend python_sync_hardware] [--gap-type prior_weight] [--aggregate min]
        [--normalize] [--ogs 5] [--bps 4] [--quant 4,16,16 | --float] [--ones]
        [--dem raw] [--workers 1] [--chunk 256] [--force]

The sample s<seed>_n<shots> is loaded if it exists and drawn otherwise
(never redrawn: that is sample.py --force).  --force reruns PGE only.
Writes runs/<protocol>/<name>/pge/<run_name>/{config.json,result.npz}.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lib import paths                                   # noqa: E402
from lib.instance import Instance                       # noqa: E402
from lib.samples import Samples                         # noqa: E402
from lib.pge_runner import BACKENDS, HW_QUANT, PGEConfig, PGERun   # noqa: E402


def add_pge_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("PGE configuration")
    g.add_argument("--backend", choices=BACKENDS, default="python_sync_hardware")
    g.add_argument("--gap-type", default="prior_weight")
    g.add_argument("--aggregate", default="min")
    g.add_argument("--normalize", action="store_true")
    g.add_argument("--ogs", type=int, default=5, help="over-grow steps")
    g.add_argument("--bps", type=int, default=4, help="bits per step")
    q = g.add_mutually_exclusive_group()
    q.add_argument("--quant", default="{},{},{}".format(*HW_QUANT),
                   help="frac_bits,weight_bits,gap_bits (default: the hardware config)")
    q.add_argument("--float", action="store_true", help="float mode, no quantization")
    g.add_argument("--ones", action="store_true", help="growth weights all 1")
    g.add_argument("--dem", default="raw", help="instance DEM to run on")


def config_from_args(a: argparse.Namespace) -> PGEConfig:
    quant = None if a.float else tuple(int(x) for x in a.quant.split(","))
    if quant is not None and len(quant) != 3:
        raise SystemExit("--quant takes three integers: frac_bits,weight_bits,gap_bits")
    return PGEConfig(backend=a.backend, gap_type=a.gap_type, aggregate=a.aggregate,
                     normalize=a.normalize, over_grow_step=a.ogs, bits_per_step=a.bps,
                     quant=quant, ones=a.ones, dem_name=a.dem)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instance")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--shots", type=int, required=True)
    add_pge_args(ap)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=256, help="shots per worker task")
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--force", action="store_true", help="recompute the chunks of this view")
    a = ap.parse_args(argv)

    inst = Instance.load(a.instance, a.data_root)
    cfg = config_from_args(a)
    cfg.check()
    samples = Samples.get(inst, a.seed, a.shots, a.runs_root)
    run = PGERun.ensure(inst, samples, cfg, a.runs_root, workers=a.workers,
                        chunk=a.chunk, force=a.force)
    g = run.final_gap
    le = run.arrays.get("n_total_logical_errors")
    gap_note = (f"gap -inf {(g == -np.inf).mean():.3f}" if cfg.gap_type == "binary"
                else f"finite final gap {np.isfinite(g).mean():.3f}")
    print(f"{run.dir}\n  {run.shots} shots, {run.rounds} rounds, chunks computed now "
          f"{run.computed}, {run.seconds:.1f} s; {gap_note}"
          + (f", logical error flagged {(le > 0).mean():.3f}" if le is not None else ""))


if __name__ == "__main__":
    main()
