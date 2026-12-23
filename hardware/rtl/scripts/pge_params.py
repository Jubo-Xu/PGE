#!/usr/bin/env python3
"""pge_params.py — the Verilator -G parameter list of a PGE table set.

Derives the geometry parameters of PGE / tb_PGE / tb_PGE_batch from the set's
manifest.json (same derivation as emulator/tests/pge/test_pge.cpp), plus the
per-run parameters of a shot stream when one is given; prints one -GNAME=value
per parameter, ready for vsim.sh / verilator.  C (max_clusters) is a parameter
of PGE / tb_PGE_batch only.

Usage:
    pge_params.py <table set dir> [--stream <stream dir>] [--shots N] [--over-grow K] [--bps m]
"""
from __future__ import annotations

import argparse
import json
import os


def clog2(n: int) -> int:
    b = 0
    while (1 << b) < n:
        b += 1
    return max(1, b)


def table_params(tables_dir: str) -> dict:
    with open(os.path.join(tables_dir, "manifest.json")) as fh:
        man = json.load(fh)
    part, mem, eng = man["partition"], man["memories"], man["engine"]
    p = {
        "BANKS":            int(part["banks"]),
        "DEPTH":            int(part["max_depth"]),
        "DMAX":             int(mem["available"]["word_bits"]),
        "ENTRIES":          int(mem["fault_id_store"]["entry"]["max_depth"]),
        "N_FAULT":          int(man["circuit_stats"]["n_fault"]),
        "FID_W":            int(mem["fault_id_store"]["entry"]["fault_id_bits"]),
        "W_W":              int(mem["fault_id_store"]["entry"]["weight_bits"]),
        "VW_W":             int(eng["quant"]["vw_bits"]),
        "CHECKS_PER_FAULT": int(mem["fault_to_checks"]["entry"]["slots"]),
        "INDEX_W":          int(mem["fault_to_checks"]["entry"]["index_bits"]),
        "POS_W":            int(mem["fault_positions"]["entry"]["slot_bits"]),
        "M":                int(eng["max_bits_per_step"]),
        "SLOT_W":           clog2(int(eng["max_clusters"])),
        "C":                int(eng["max_clusters"]),      # cluster slots (tb_PGE_batch / PGE)
        "N_OBS":            int(man["circuit_stats"]["n_obs"]),
        "ROUND_W":          int(mem["fault_info"]["entry"]["round_bits"]),
        "TOTAL_ROUNDS":     int(man["circuit_stats"]["total_rounds"]),
    }
    if int(mem["fault_info"]["word_bits"]) != p["N_OBS"] + p["ROUND_W"]:
        raise ValueError("fault_info width != n_obs + round_bits")
    p["MEM_DIR"] = os.path.join(os.path.abspath(tables_dir), "flat") + "/"
    return p


def stream_params(stream_dir: str, shots: int | None, over_grow: int | None, bps: int | None) -> dict:
    with open(os.path.join(stream_dir, "manifest.json")) as fh:
        man = json.load(fh)
    exp = man.get("expected")
    n = int(man["n_shots"]) if shots is None else min(int(shots), int(man["n_shots"]))
    og = over_grow if over_grow is not None else (exp["over_grow"] if exp else None)
    if og is None:
        raise ValueError("--over-grow is required (the stream has no expected section)")
    p = {"N_SHOTS": n, "STREAM_SHOTS": int(man["n_shots"]), "OVER_GROW": int(og), "HAS_EXPECTED": 1 if exp else 0,
         "STREAM_DIR": os.path.abspath(stream_dir) + "/",
         "STREAM_TOTAL_ROUNDS": int(man["total_rounds"]), "STREAM_WIDTH": int(man["width"])}
    if bps is not None:
        p["M"] = int(bps)
    elif exp:
        p["M"] = int(exp["m"])
    return p


def params(tables_dir: str, stream_dir: str | None = None, shots: int | None = None,
           over_grow: int | None = None, bps: int | None = None) -> dict:
    p = table_params(tables_dir)
    if stream_dir:
        s = stream_params(stream_dir, shots, over_grow, bps)
        if s.pop("STREAM_TOTAL_ROUNDS") != p["TOTAL_ROUNDS"] or s.pop("STREAM_WIDTH") != p["BANKS"] * p["DEPTH"]:
            raise ValueError("stream was made for a different table set")
        p.update(s)
    return p


def flags(p: dict) -> list[str]:
    """Shell-ready flags; a string parameter keeps its double quotes (-GMEM_DIR='"/path/"'),
    which is how Verilator wants a string -G."""
    out = []
    for k, v in p.items():
        out.append(f"-G{k}='\"{v}\"'" if isinstance(v, str) else f"-G{k}={v}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tables")
    ap.add_argument("--stream")
    ap.add_argument("--shots", type=int)
    ap.add_argument("--over-grow", type=int)
    ap.add_argument("--bps", type=int)
    a = ap.parse_args()
    print(" ".join(flags(params(a.tables, a.stream, a.shots, a.over_grow, a.bps))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
