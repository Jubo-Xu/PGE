#!/usr/bin/env python
"""Import a fold-transversal surface-code cultivation circuit and write its DEM.

Fold-transversal cultivation (Sahay et al., arXiv:2509.05212).  No generator exists
for the fault-distance-5 circuit, so this protocol is an import: ``circuits/`` holds
the circuits released with "The practical cost of magic state cultivation" (Mehta et
al., arXiv:2610.06828, CC-BY-4.0), uniform depolarizing noise at p = 0.001 included.

    stim_circuit/<name>.stim    flattened circuit with dense integer rounds
    stim_dem/<name>.dem         flattened DEM (no error decomposition)

Name: ``fold_f{f}p0.001``.  Detector coordinates are rewritten on import
(``with_dense_rounds``): the source leaves the postselected detectors without
coordinates; every measurement batch becomes one integer round in measurement
order, and a coordinate-less detector gets (-1, -1, round, 1).

    python generate.py --f 3        # fold_f3p0.001: 325 detectors, 8 rounds
    python generate.py --f 5        # fold_f5p0.001: 881 detectors, 16 rounds
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import stim

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # common
import common                           # noqa: E402

SOURCES = {3: "surface_code_cultivation_f3.stim", 5: "surface_code_cultivation_f5.stim"}
P_STORED = 0.001          # the noise strength inside the source files
SYNTHETIC_XY = -1.0       # x = y of a detector that had no coordinates in the source
FLAG_POSTSELECT = 1.0     # coordinate 3 of a postselected detector (source convention)

_MEAS = {"M", "MX", "MY", "MZ", "MR", "MRX", "MRY", "MRZ", "MPP"}


def _n_meas(inst: stim.CircuitInstruction) -> int:
    if inst.name == "MPP":
        return sum(1 for t in inst.targets_copy() if not t.is_combiner)
    return len(inst.targets_copy())


def with_dense_rounds(circuit: stim.Circuit) -> stim.Circuit:
    """Dense integer rounds in measurement order; coordinate-less detectors get
    (-1, -1, round, 1).  The fault list is unchanged."""
    flat = circuit.flattened()
    tick = 0
    meas_tick: list[int] = []
    dets: list[tuple[int, list[float], int]] = []   # (instruction index, args, last tick)
    for i, inst in enumerate(flat):
        if inst.name == "TICK":
            tick += 1
        elif inst.name in _MEAS:
            meas_tick += [tick] * _n_meas(inst)
        elif inst.name == "DETECTOR":
            recs = [len(meas_tick) + t.value for t in inst.targets_copy()]
            if not recs:
                raise ValueError("detector without measurement targets")
            dets.append((i, inst.gate_args_copy(), max(meas_tick[r] for r in recs)))

    # last measurement tick of every coordinate round
    round_end: dict[float, int] = {}
    for _, args, last in dets:
        if len(args) >= 3:
            round_end[args[2]] = max(round_end.get(args[2], -1), last)
    ordered = sorted(round_end)
    if [round_end[t] for t in ordered] != sorted(round_end[t] for t in ordered):
        raise ValueError("coordinate rounds are not in measurement order")

    # coordinate-less batch: after the last coordinate round completed when it is measured
    key: dict[int, tuple[float, int]] = {}      # instruction index -> sort key
    for i, args, last in dets:
        if len(args) >= 3:
            key[i] = (args[2], 0)
        else:
            done = [t for t in ordered if round_end[t] <= last]
            prev = done[-1] if done else -1.0
            key[i] = (prev, last + 1)             # +1: after the round's own detectors
    distinct = sorted(set(key.values()))
    new_round = {k: r for r, k in enumerate(distinct)}

    out = stim.Circuit()
    for i, inst in enumerate(flat):
        if i in key:
            args = inst.gate_args_copy()
            r = float(new_round[key[i]])
            if len(args) >= 3:
                args[2] = r
            else:
                args = [SYNTHETIC_XY, SYNTHETIC_XY, r, FLAG_POSTSELECT]
            out.append("DETECTOR", inst.targets_copy(), args)
        else:
            out.append(inst)
    return out


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f", type=int, choices=sorted(SOURCES), required=True,
                    help="fault distance of the stored circuit")
    ap.add_argument("--p", type=float, default=P_STORED,
                    help=f"physical error rate; only {P_STORED} exists (noise is in the file)")
    ap.add_argument("--name", help="output name (default fold_f{f}p0.001)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE,
                    help="folder that receives stim_circuit/ and stim_dem/ (default: this folder)")
    ap.add_argument("--no-dem", action="store_true", help="write only the circuit")
    args = ap.parse_args(argv)
    if args.p != P_STORED:
        ap.error(f"only p = {P_STORED} is available: the stored circuits carry their noise")
    return args


def default_name(a: argparse.Namespace) -> str:
    return f"fold_f{a.f}{common.fmt_p(a.p)}"


def source_path(f: int) -> pathlib.Path:
    return HERE / "circuits" / SOURCES[f]


def build(a: argparse.Namespace) -> stim.Circuit:
    return with_dense_rounds(stim.Circuit.from_file(str(source_path(a.f))))


def main(argv=None) -> None:
    a = parse_args(argv)
    name = a.name or default_name(a)
    circuit = build(a)
    circ_path, dem_path = common.write_instance(circuit, name, a.out_dir, dem=not a.no_dem)
    common.report(circuit, circ_path, dem_path)


if __name__ == "__main__":
    main()
