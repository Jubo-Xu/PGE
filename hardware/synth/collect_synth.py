#!/usr/bin/env python3
"""collect_synth.py - gather the results of gen_synth.py bundles into one table.

One row per bundle: circuit stats, geometry (banks, depth, W, C, entries,
quant), post-route utilization (LUT, logic / memory, FF, BRAM, URAM, DSP),
timing (period, WNS, Fmax = 1 / (period - WNS); 'met' = closed, Fmax a lower
bound) and the two simulations (shots, model mismatches, netlist == RTL).

Usage: collect_synth.py <bundle root> [--out DIR]
       writes results.csv, results.json, table.md, hierarchy.csv (per-block
       utilization from util_hier.rpt) to DIR (default: <bundle root>).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

# report row name (several Vivado families / versions) -> column
UTIL_ROWS = [
    ("lut",       ("CLB LUTs", "Slice LUTs", "LUTs")),
    ("lut_logic", ("LUT as Logic",)),
    ("lut_mem",   ("LUT as Memory",)),
    ("ff",        ("CLB Registers", "Slice Registers", "Registers")),
    ("bram",      ("Block RAM Tile", "RAMB36/FIFO*", "RAMB36")),
    ("uram",      ("URAM", "UltraRAM")),
    ("dsp",       ("DSPs", "DSP Slices", "DSP")),
]
CIRCUIT = ("n_det", "n_fault", "n_obs", "max_fault_degree", "max_check_degree", "total_rounds")
GEOMETRY = ("BANKS", "RREF_DEPTH", "WIDTH", "C", "ENTRIES", "DMAX", "M", "N_FAULT")


def parse_util(path: str) -> dict:
    """Used-count column of the first matching utilization row of each kind."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for ln in f:
            if not ln.startswith("|"):
                continue
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) < 2:
                continue
            name = cells[0]
            for col, names in UTIL_ROWS:
                if col not in out and name in names:
                    try:
                        v = float(cells[1])
                        out[col] = int(v) if v == int(v) else v
                    except ValueError:
                        pass
    return out


def parse_hier(path: str) -> list[dict]:
    """util_hier.rpt rows: instance, module and the numeric columns of the report."""
    rows = []
    if not os.path.exists(path):
        return rows
    header = None
    with open(path) as f:
        for ln in f:
            if not ln.startswith("|"):
                continue
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if header is None:
                if cells[0] == "Instance":
                    header = cells
                continue
            if len(cells) != len(header) or cells[0] == "Instance":
                continue
            row = {"instance": cells[0], "module": cells[1]}
            for k, v in zip(header[2:], cells[2:]):
                try:
                    row[k] = float(v) if "." in v else int(v)
                except ValueError:
                    row[k] = v
            rows.append(row)
    return rows


def load(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def collect(root: str) -> tuple[list[dict], list[dict]]:
    rows, hier = [], []
    for bj in sorted(glob.glob(os.path.join(root, "*", "bundle.json"))):
        b = os.path.dirname(bj)
        info = load(bj)
        name = os.path.basename(b)
        row = {"bundle": name, "instance": info.get("instance"), "part": info["part"],
               "period_ns": info["period_ns"]}
        row.update({k: info["circuit"].get(k) for k in CIRCUIT})
        row.update({k.lower(): info["geometry"].get(k) for k in GEOMETRY})
        row["depth"] = row.pop("rref_depth")
        q = info.get("quant", {})
        row["quant"] = "{}.{}.{}.{}".format(q.get("frac_bits"), q.get("weight_bits"), q.get("gap_bits"), q.get("vw_bits"))
        row["memory_kib"] = round(sum(info.get("memory_kib", {}).values()), 1)
        exp = info.get("experiments") or {}
        row["clusters_rule"] = (exp.get("clusters_rule") or {}).get("slots_quantile")
        syn = load(os.path.join(b, "runs", "synth", "summary.json"))
        if syn:
            row.update(parse_util(os.path.join(b, "runs", "synth", "util_route.rpt")))
            row.update({"wns_ns": syn["wns_ns"], "fmax_mhz": syn["fmax_mhz"],
                        "timing": "met" if syn["timing_met"] else "ok",
                        "crit_start": syn.get("crit_start"), "crit_end": syn.get("crit_end"),
                        "synth_seconds": syn.get("synth_seconds"), "impl_seconds": syn.get("impl_seconds"),
                        "vivado": syn.get("vivado")})
            hrows = parse_hier(os.path.join(b, "runs", "synth", "util_hier.rpt"))
            for h in hrows:   # skip Versal placeholders (ps_wizard) and all-zero rows
                if h["module"].startswith("design_ps_wizard") or h["instance"].startswith("("):
                    continue
                if any(isinstance(v, (int, float)) and v for k, v in h.items() if k not in ("instance", "module")):
                    hier.append({"bundle": name, **h})
            # Versal has no "LUT as Logic / Memory" rows: use the hierarchical report's top row
            top = next((h for h in hrows if h["module"] == "(top)"), None)
            if top:
                row.setdefault("lut_logic", top.get("Logic LUTs"))
                row.setdefault("lut_mem", (top.get("LUTRAMs") or 0) + (top.get("SRLs") or 0))
                row["ramb36"] = top.get("RAMB36"); row["ramb18"] = top.get("RAMB18")
        else:
            row["timing"] = "missing"
        for st in ("sim_behav", "sim_post"):
            s = load(os.path.join(b, "runs", st, "summary.json"))
            if s:
                row[f"{st}_shots"] = s["n_shots"]
                row[f"{st}_mismatches"] = (s["verdict_mismatches"] or 0) + (s["round_mismatches"] or 0)
                row[f"{st}_rejected"] = s["rejected"]
            else:
                row[f"{st}_shots"] = None
        cmp_ = load(os.path.join(b, "runs", "sim_post", "compare.json"))
        row["netlist_matches_rtl"] = None if cmp_ is None else cmp_.get("matches_behav")
        rows.append(row)
    return rows, hier


def write_csv(path: str, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def table_md(rows: list[dict]) -> str:
    cols = [("bundle", "bundle"), ("n_det", "det"), ("n_fault", "faults"), ("max_fault_degree", "max fault deg"),
            ("max_check_degree", "max check deg"), ("banks", "banks"), ("width", "W"), ("c", "C"),
            ("lut", "LUT"), ("lut_logic", "LUT logic"), ("lut_mem", "LUT mem"), ("ff", "FF"),
            ("bram", "BRAM"), ("uram", "URAM"), ("dsp", "DSP"), ("fmax_mhz", "Fmax MHz"), ("timing", "timing"),
            ("sim_behav_mismatches", "RTL sim mism."), ("netlist_matches_rtl", "netlist == RTL")]
    out = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(k) is None else str(r.get(k)) for k, _ in cols) + " |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", help="bundle root (gen_synth.py --out-dir)")
    ap.add_argument("--out", help="output dir (default: the root)")
    a = ap.parse_args()
    out = a.out or a.root
    os.makedirs(out, exist_ok=True)
    rows, hier = collect(a.root)
    write_csv(os.path.join(out, "results.csv"), rows)
    if hier:
        write_csv(os.path.join(out, "hierarchy.csv"), hier)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"root": a.root, "bundles": rows}, f, indent=1)
    with open(os.path.join(out, "table.md"), "w") as f:
        f.write(table_md(rows))
    done = sum(1 for r in rows if r.get("timing") not in (None, "missing"))
    print(f"{len(rows)} bundles, {done} synthesized -> {out}/results.csv, table.md"
          + (", hierarchy.csv" if hier else ""))
    print(table_md(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
