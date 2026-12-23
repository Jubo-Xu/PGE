#!/usr/bin/env python
"""Generate a magic-state-cultivation circuit and its DEM.

Builds the circuit with ``circuit_generator.py`` (a library version of the
upstream ``tools/make_circuits``), applies the shared noise model, and writes

    stim_circuit/<name>.stim    flattened noisy circuit
    stim_dem/<name>.dem         flattened DEM (no error decomposition)

Default name: ``cultivation_d{d1}d{d2}p{p}``; non-default options are appended.
The hardware test instance: ``python generate.py --d1 3 --d2 9 --p 0.001``.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # circuit_generator
sys.path.insert(0, str(HERE.parent))   # common

import common                                              # noqa: E402
from circuit_generator import CircuitGenerator            # noqa: E402

CIRCUIT_TYPES = (
    "end2end-inplace-distillation",
    "inject+cultivate",
    "escape-to-big-matchable-code",
    "idle-matchable-code",
    "escape-to-big-color-code",
)
INJECTIONS = ("unitary", "bell", "degenerate")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d1", type=int, required=True, help="colour-code distance")
    ap.add_argument("--d2", type=int, help="surface-code distance after escape "
                    "(required except for inject+cultivate)")
    ap.add_argument("--r-in-escape", type=int, help="rounds while growing (default: d1)")
    ap.add_argument("--rounds", type=int, help="rounds after escape, r_post_escape (default: d1)")
    ap.add_argument("--circuit-type", choices=CIRCUIT_TYPES, default=CIRCUIT_TYPES[0])
    ap.add_argument("--injection", choices=INJECTIONS, default="unitary")
    ap.add_argument("--gateset", choices=("css", "cz"), default="css")
    ap.add_argument("--noise", choices=common.NOISE_MODELS, default="uniform-depolarizing")
    ap.add_argument("--p", type=float, required=True, help="physical error rate")
    ap.add_argument("--basis", choices=("X", "Y", "Z"), default="Y")
    ap.add_argument("--name", help="output name (default derived from the parameters)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE,
                    help="folder that receives stim_circuit/ and stim_dem/ (default: this folder)")
    ap.add_argument("--no-dem", action="store_true", help="write only the circuit")
    args = ap.parse_args(argv)

    if args.circuit_type != "inject+cultivate" and args.d2 is None:
        ap.error("--d2 is required for this circuit type")
    if args.circuit_type in ("end2end-inplace-distillation", "escape-to-big-matchable-code") \
            and args.d2 < 2 * args.d1:
        ap.error("--d2 must be at least 2*d1 for the escape to the surface code (upstream constraint)")
    if args.gateset == "cz" and args.noise != "circuit-level-SI1000":
        ap.error("--gateset cz requires --noise circuit-level-SI1000 (as in upstream tools/make_circuits)")
    if args.r_in_escape is None:
        args.r_in_escape = args.d1
    if args.rounds is None:
        args.rounds = args.d1
    return args


def default_name(a: argparse.Namespace) -> str:
    name = "cultivation"
    if a.circuit_type != CIRCUIT_TYPES[0]:
        name += "_" + a.circuit_type.replace("+", "-")
    name += f"_d{a.d1}"
    if a.d2 is not None:
        name += f"d{a.d2}"
    if a.r_in_escape != a.d1:
        name += f"rin{a.r_in_escape}"
    if a.rounds != a.d1:
        name += f"r{a.rounds}"
    name += common.fmt_p(a.p)
    if a.injection != "unitary":
        name += f"_{a.injection}"
    if a.gateset != "css":
        name += f"_{a.gateset}"
    if a.noise != "uniform-depolarizing":
        name += "_si1000"
    if a.basis != "Y":
        name += f"_{a.basis}"
    return name


def build(a: argparse.Namespace):
    g = CircuitGenerator.from_input_params(
        basis=a.basis, gateset=a.gateset, circuit_type=a.circuit_type,
        noise_model=a.noise, noise_strength=a.p, injection_protocol=a.injection,
        r_in_escape=a.r_in_escape, d1=a.d1, r_post_escape=a.rounds, d2=a.d2)
    g.generate()
    return g.noisy_circuit


def main(argv=None) -> None:
    a = parse_args(argv)
    name = a.name or default_name(a)
    circuit = build(a)
    circ_path, dem_path = common.write_instance(circuit, name, a.out_dir, dem=not a.no_dem)
    common.report(circuit, circ_path, dem_path)


if __name__ == "__main__":
    main()
