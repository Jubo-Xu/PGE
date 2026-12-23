#!/usr/bin/env python
"""Generate a rotated surface-code memory circuit and its DEM.

The ideal circuit is stim's ``surface_code:rotated_memory_{x,z}`` generator;
noise is the shared model from ``protocols/common.py``.  Writes

    stim_circuit/<name>.stim    flattened noisy circuit
    stim_dem/<name>.dem         flattened DEM (no error decomposition)

Default name: ``surface_d{d}r{rounds}p{p}``; a non-default noise model or
basis is appended.  Example:

    python generate.py --d 5 --p 0.001          -> surface_d5r5p0.001
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import stim

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # common

import common  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, required=True, help="code distance")
    ap.add_argument("--rounds", type=int, help="memory rounds (default: d)")
    ap.add_argument("--noise", choices=common.NOISE_MODELS, default="uniform-depolarizing")
    ap.add_argument("--p", type=float, required=True, help="physical error rate")
    ap.add_argument("--basis", choices=("Z", "X"), default="Z")
    ap.add_argument("--name", help="output name (default derived from the parameters)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE,
                    help="folder that receives stim_circuit/ and stim_dem/ (default: this folder)")
    ap.add_argument("--no-dem", action="store_true", help="write only the circuit")
    args = ap.parse_args(argv)
    if args.rounds is None:
        args.rounds = args.d
    return args


def default_name(a: argparse.Namespace) -> str:
    name = f"surface_d{a.d}r{a.rounds}{common.fmt_p(a.p)}"
    if a.noise != "uniform-depolarizing":
        name += "_si1000"
    if a.basis != "Z":
        name += f"_{a.basis}"
    return name


def build(a: argparse.Namespace) -> stim.Circuit:
    ideal = stim.Circuit.generated(
        f"surface_code:rotated_memory_{a.basis.lower()}", distance=a.d, rounds=a.rounds)
    return common.add_noise(ideal, a.noise, a.p)


def main(argv=None) -> None:
    a = parse_args(argv)
    name = a.name or default_name(a)
    circuit = build(a)
    circ_path, dem_path = common.write_instance(circuit, name, a.out_dir, dem=not a.no_dem)
    common.report(circuit, circ_path, dem_path)


if __name__ == "__main__":
    main()
