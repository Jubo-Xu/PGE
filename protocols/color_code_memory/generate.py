#!/usr/bin/env python
"""Generate a superdense colour-code memory circuit and its DEM.

The ideal circuit is the cultivation package's superdense colour code
(``cultiv._construction._color_code``) compiled from chunks with cultivation's
detector annotation (chromobius basis/colour at coordinate index 3, cultivation
annotation at index 4).  Noise is the shared model from ``protocols/common.py``.  Writes

    stim_circuit/<name>.stim    flattened noisy circuit
    stim_dem/<name>.dem         flattened DEM (no error decomposition)

Default name: ``color_d{d}r{rounds}p{p}``; a non-default noise model or
basis is appended.  Example:

    python generate.py --d 5 --p 0.001          -> color_d5r5p0.001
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
    ap.add_argument("--d", type=int, required=True, help="code distance (odd, >= 3)")
    ap.add_argument("--rounds", type=int, help="memory rounds (default: d)")
    ap.add_argument("--noise", choices=common.NOISE_MODELS, default="uniform-depolarizing")
    ap.add_argument("--p", type=float, required=True, help="physical error rate")
    ap.add_argument("--basis", choices=("Z", "X", "Y"), default="Z")
    ap.add_argument("--name", help="output name (default derived from the parameters)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE,
                    help="folder that receives stim_circuit/ and stim_dem/ (default: this folder)")
    ap.add_argument("--no-dem", action="store_true", help="write only the circuit")
    args = ap.parse_args(argv)
    if args.d % 2 == 0 or args.d < 3:
        ap.error("--d must be an odd distance >= 3")
    if args.rounds is None:
        args.rounds = args.d
    return args


def default_name(a: argparse.Namespace) -> str:
    name = f"color_d{a.d}r{a.rounds}{common.fmt_p(a.p)}"
    if a.noise != "uniform-depolarizing":
        name += "_si1000"
    if a.basis != "Z":
        name += f"_{a.basis}"
    return name


def ideal_circuit(d: int, rounds: int, basis: str) -> stim.Circuit:
    """MPP-initialised logical |basis>, `rounds` superdense cycles, MPP readout."""
    gen = common._import_gen()
    from cultiv._construction._color_code import (make_color_code,
                                                  make_chunk_color_code_superdense_cycle)
    from cultiv._construction._integration import flow_to_extra_coords
    cycle = make_chunk_color_code_superdense_cycle(make_color_code(d), obs_basis=basis)
    chunks = [cycle.mpp_init_chunk(), gen.ChunkLoop([cycle], repetitions=rounds),
              cycle.mpp_end_chunk()]
    return gen.compile_chunks_into_circuit(chunks, flow_to_extra_coords_func=flow_to_extra_coords)


def build(a: argparse.Namespace) -> stim.Circuit:
    return common.add_noise(ideal_circuit(a.d, a.rounds, a.basis), a.noise, a.p)


def main(argv=None) -> None:
    a = parse_args(argv)
    name = a.name or default_name(a)
    circuit = build(a)
    circ_path, dem_path = common.write_instance(circuit, name, a.out_dir, dem=not a.no_dem)
    common.report(circuit, circ_path, dem_path)


if __name__ == "__main__":
    main()
