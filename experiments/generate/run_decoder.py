#!/usr/bin/env python
"""Decode one sample of an instance with one decoder.

    run_decoder.py <instance> --seed 7 --shots 20000 --decoder pymatching
        [--dem NAME] [--mask NAME] [--decode-all]
        [--param det_beam=30 --param sparsify_errors=true ...]
        [--workers 1] [--chunk 256] [--force]

Decoders: pymatching, pymatching_gap, bposd, tesseract (lib/decoders.py).
--dem defaults to the decoder's default for the instance (pymatching:
"matchable" when it exists, else "raw"; others: "raw").  --mask defaults to
that DEM's default_mask, else "none".  Only shots the mask keeps are decoded
unless --decode-all.  The sample is loaded if it exists and drawn otherwise.
Writes runs/<protocol>/<name>/decode/<run_name>/{config.json,result.npz}.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lib import paths                                      # noqa: E402
from lib.instance import Instance                          # noqa: E402
from lib.samples import Samples                            # noqa: E402
from lib.decoders import DECODERS, DecodeConfig, DecodeRun   # noqa: E402


def parse_param(text: str) -> tuple[str, object]:
    """``k=v`` with v read as JSON when it parses (30, 0.5, true), else a string."""
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--param expects key=value, got {text!r}")
    k, v = text.split("=", 1)
    try:
        return k, json.loads(v)
    except json.JSONDecodeError:
        return k, v


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instance")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--decoder", choices=sorted(DECODERS), default="pymatching")
    ap.add_argument("--dem", help="instance DEM to decode on")
    ap.add_argument("--mask", help="postselect mask applied as per-shot reject flags")
    ap.add_argument("--decode-all", action="store_true", help="decode rejected shots too")
    ap.add_argument("--param", type=parse_param, action="append", default=[],
                    help="decoder parameter key=value (repeatable)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=256, help="shots per worker task")
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--force", action="store_true", help="recompute the chunks of this view")
    a = ap.parse_args(argv)

    inst = Instance.load(a.instance, a.data_root)
    cfg = DecodeConfig(decoder=a.decoder, dem_name=a.dem, mask=a.mask,
                       decode_all=a.decode_all, params=tuple(a.param))
    samples = Samples.get(inst, a.seed, a.shots, a.runs_root)
    run = DecodeRun.ensure(inst, samples, cfg, a.runs_root, workers=a.workers,
                           chunk=a.chunk, force=a.force)
    c = run.config
    ler = run.error[run.decoded].mean(axis=0)
    print(f"{run.dir}\n  {run.shots} shots, rejected {int(run.reject.sum())} by mask "
          f"{c['mask']!r}, decoded {int(run.decoded.sum())} on DEM {c['dem']!r}; chunks "
          f"computed now {run.computed}, {run.seconds:.1f} s; LER on decoded "
          f"{np.round(ler, 5).tolist()}"
          + (f"; soft = {c['soft_name']}" if c["soft_name"] else ""))


if __name__ == "__main__":
    main()
