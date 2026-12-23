#!/usr/bin/env python
"""Generate a bivariate-bicycle (BB) code memory circuit and its DEM.

The ideal circuit comes from ``bb_circuit.py`` (IBM syndrome-extraction
schedule); noise is the shared model from ``protocols/common.py``.  Writes

    stim_circuit/<name>.stim    flattened noisy circuit
    stim_dem/<name>.dem         flattened DEM (no error decomposition)

Codes: a preset (``--code "[[72,12,6]]"``) or an arbitrary one
(``--l 6 --m 6 --A "x^3+y+y^2" --B "y^3+x+x^2"``).  Default names
``bb_n{n}d{distance}r{rounds}p{p}`` (preset) / ``bb_l{l}m{m}r{rounds}p{p}``
(arbitrary), with ``_both``, ``_si1000``, ``_X`` appended for non-default options.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import stim

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # bb_circuit
sys.path.insert(0, str(HERE.parent))   # common

import common                           # noqa: E402
import bb_circuit as bb                 # noqa: E402


def preset_nkd(name: str) -> tuple[int, int, int]:
    return tuple(int(x) for x in re.fullmatch(r"\[\[(\d+),(\d+),(\d+)\]\]", name).groups())


def preset_distance(name: str) -> int:
    return preset_nkd(name)[2]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", choices=sorted(bb.PRESETS, key=preset_distance),
                    help="preset IBM code")
    ap.add_argument("--l", type=int, help="order of x (arbitrary code)")
    ap.add_argument("--m", type=int, help="order of y (arbitrary code)")
    ap.add_argument("--A", help="polynomial A, three monomials, e.g. 'x^3+y+y^2'")
    ap.add_argument("--B", help="polynomial B, three monomials, e.g. 'y^3+x+x^2'")
    ap.add_argument("--rounds", type=int,
                    help="syndrome-extraction rounds (default: the preset's distance; required for an arbitrary code)")
    ap.add_argument("--detect-both", action="store_true",
                    help="also place comparison detectors on the other basis' checks")
    ap.add_argument("--noise", choices=common.NOISE_MODELS, default="uniform-depolarizing")
    ap.add_argument("--p", type=float, required=True, help="physical error rate")
    ap.add_argument("--basis", choices=("Z", "X"), default="Z")
    ap.add_argument("--name", help="output name (default derived from the parameters)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE,
                    help="folder that receives stim_circuit/ and stim_dem/ (default: this folder)")
    ap.add_argument("--no-dem", action="store_true", help="write only the circuit")
    a = ap.parse_args(argv)

    custom = [a.l, a.m, a.A, a.B]
    if a.code is not None:
        if any(v is not None for v in custom):
            ap.error("--code cannot be combined with --l/--m/--A/--B")
        a.l, a.m, a.A, a.B = bb.PRESETS[a.code]
        if a.rounds is None:
            a.rounds = preset_distance(a.code)
    else:
        if any(v is None for v in custom):
            ap.error("give either --code or all of --l --m --A --B")
        if a.rounds is None:
            ap.error("--rounds is required for an arbitrary code")
    return a


def default_name(a: argparse.Namespace) -> str:
    if a.code is not None:
        n, _, d = preset_nkd(a.code)
        name = f"bb_n{n}d{d}r{a.rounds}{common.fmt_p(a.p)}"
    else:
        name = f"bb_l{a.l}m{a.m}r{a.rounds}{common.fmt_p(a.p)}"
    if a.detect_both:
        name += "_both"
    if a.noise != "uniform-depolarizing":
        name += "_si1000"
    if a.basis != "Z":
        name += f"_{a.basis}"
    return name


def build(a: argparse.Namespace) -> stim.Circuit:
    code = bb.bb_code(a.l, a.m, a.A, a.B)
    print(f"code [[{code.n},{code.k}]]  l={a.l} m={a.m} A={a.A} B={a.B}")
    ideal = bb.memory_circuit(code, rounds=a.rounds, basis=a.basis, detect_both=a.detect_both)
    return common.add_noise(ideal, a.noise, a.p)


def main(argv=None) -> None:
    a = parse_args(argv)
    name = a.name or default_name(a)
    circuit = build(a)
    circ_path, dem_path = common.write_instance(circuit, name, a.out_dir, dem=not a.no_dem)
    common.report(circuit, circ_path, dem_path)


if __name__ == "__main__":
    main()
