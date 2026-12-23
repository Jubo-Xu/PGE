#!/usr/bin/env python3
"""cli.py - entry point for the PGE accelerator compiler.

Stages: parser.py (stim circuit / DEM -> ParsedCircuit), config.py (PGEConfig),
partition.py (checks -> banks, relabelling pi), serializer.py (memfiles +
manifest + report).  Validation is not run here: it samples shots and runs the
Python golden model on the written artifact directory; run it by hand with
`python validate.py results/<config>__<circuit>`.

Usage:
    python cli.py <circuit.stim|.dem> <config.json> [options]
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PGEConfig
from parser import parse
from partition import partition
from serializer import Serializer


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compile a stim circuit + PGE hardware config into "
                    "memfiles, a manifest and a report.")

    ap.add_argument("circuit", help="stim circuit (.stim) or DEM (.dem)")
    ap.add_argument("config",  help="PGE hardware config (.json)")

    ap.add_argument("--control-system-results", default=None,
                    help="control-system compiler results dir.  When given, "
                         "time_round comes from the root board's "
                         "global_index.json — the physically correct arrival "
                         "schedule — instead of the DEM's coords.")
    ap.add_argument("--mem", choices=["bin", "hex"], default="bin",
                    help="memfile radix (default bin, matching the "
                         "control-system compiler)")
    ap.add_argument("--out",
                    default=os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), "results"),
                    help="output root (default <compiler>/results, "
                         "CWD-independent)")

    # Config overrides, for sweeping geometry without editing the json.
    ap.add_argument("--banks", type=int, default=None,
                    help="override memory.banks (power of two)")
    ap.add_argument("--ports-per-bank", type=int, default=None,
                    help="override memory.ports_per_bank")
    ap.add_argument("--time-limit", type=float, default=None,
                    help="override cpsat.time_limit_s")
    ap.add_argument("--workers", type=int, default=None,
                    help="override cpsat.num_workers")
    return ap


def main(argv=None) -> str:
    args = build_arg_parser().parse_args(argv)

    cfg = PGEConfig.from_json_file(args.config)

    # replace() bypasses from_dict's validation, so re-check what it enforced.
    over = {}
    if args.banks is not None:
        over["banks"] = args.banks
    if args.ports_per_bank is not None:
        over["ports_per_bank"] = args.ports_per_bank
    if over:
        cfg = replace(cfg, **over)
        if cfg.banks < 1 or (cfg.banks & (cfg.banks - 1)):
            raise SystemExit(
                f"[cli] --banks must be a power of two, got {cfg.banks}; the "
                f"relabelling encodes pi(c) = offset*B + bank, so 'bank' is a "
                f"bit-slice of the index only when B is a power of two")
        if cfg.ports_per_bank < 1:
            raise SystemExit(
                f"[cli] --ports-per-bank must be >= 1, "
                f"got {cfg.ports_per_bank}")

    # ---- stage 1: parse ----
    parsed = parse(args.circuit,
                   control_system_results=args.control_system_results)
    print(f"[cli] parsed {parsed.n_det} detectors, {parsed.n_fault} faults, "
          f"{parsed.total_rounds} rounds "
          f"(time_round: {parsed.time_round_source})")
    chk = parsed.time_round_check
    if chk is not None and not chk["pure_relabelling"]:
        print(f"[cli] WARNING: control-system rounds are not a pure "
              f"relabelling of the DEM's (one_to_one={chk['one_to_one']}, "
              f"monotone={chk['monotone']}); DEM-based testing will not "
              f"predict deployed behaviour")

    # ---- stage 2: partition + relabel ----
    floor = cfg.min_banks(parsed.max_fault_degree)
    if cfg.banks < floor:
        raise SystemExit(
            f"[cli] banks={cfg.banks} is below the feasible floor {floor} = "
            f"ceil(max_fault_degree {parsed.max_fault_degree} / P "
            f"{cfg.ports_per_bank}); a single fault touching "
            f"{parsed.max_fault_degree} checks cannot be spread over fewer")

    part = partition(
        parsed.fault_to_checks, parsed.n_det, cfg.banks, cfg.ports_per_bank,
        time_limit_s=(args.time_limit if args.time_limit is not None
                      else cfg.cpsat.time_limit_s),
        num_workers=(args.workers if args.workers is not None
                     else cfg.cpsat.num_workers))
    print(f"[cli] partition {part.status} in {part.solve_time:.1f}s: "
          f"depth={part.max_depth} width={part.width} "
          f"({part.width - parsed.n_det} holes, "
          f"{100.0 * (part.width - parsed.n_det) / part.width:.1f}%)")
    if not part.reproducible:
        print("[cli] WARNING: time-limited solve — this relabelling is NOT "
              "reproducible across runs or machines; raise --time-limit until "
              "the status is OPTIMAL before trusting the artifact")

    # ---- stage 3: serialize ----
    root = Serializer(parsed, part, cfg).write(
        args.out, args.circuit, args.config, mem_fmt=args.mem)
    print(f"[cli] artifact -> {root}")
    print(f"[cli] validate with:  python validate.py {root}")
    return root


if __name__ == "__main__":
    main()
