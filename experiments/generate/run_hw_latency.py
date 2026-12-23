#!/usr/bin/env python
"""Hardware latency of the synthesized designs at p = 0.001 (SystemC pge_batch, cycle-identical
to the RTL): every design clocked at its own Fmax, rounds arriving every 1 us and every 1 ms.

    run_hw_latency.py [--designs result/synthesis_v6/results.csv] [--instances a,b,..]
        [--etas 1,2,3,5,8,10,15] [--intervals 1us,1ms] [--shots 1000 --part-shots 50]
        [--family v6_p001] [--workers 40] [--dry-run] [--runs-root R] [--data-root D]

A design row (synthesis results table) gives the table-set geometry (banks, bits per step,
quantisation, C) and its Fmax; the instance measured is the design's circuit at `--p`.  Steps,
each skipped when its output exists:
  1. tables    runs/<proto>/<name>/hw/tables/<set>/ with the synthesized C forced
  2. sample    the first --shots shots of stream s<seed> as b8, cut into parts of --part-shots
               runs/hw_latency/<family>/<name>/part<i>/dets.b8
  3. stream    part<i>/ogs<k>/stream/ (round words + the golden model's verdicts)
  4. batch     part<i>/ogs<k>/p<cycles>_dl/ (shots.csv, deadlines.csv, summary.json) at
               <cycles> = round(Fmax x interval), v6 pipeline options
and runs/hw_latency/<family>/designs.txt (instance, tables, b8, bytes per shot, Fmax, cycles
per 1 us, cycles per 1 ms), the input of analyze/plot_latency.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import pathlib
import re
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lib import paths                                   # noqa: E402
from lib.instance import Instance                       # noqa: E402
from lib.samples import Samples                         # noqa: E402
import run_hw_batch as hb                               # noqa: E402

SET = re.compile(r"^pge_b(\d+)_m(\d+)_q(\d+)\.(\d+)\.(\d+)\.(\d+)_c(\d+)__(.+?)(__v\d+.*)?$")
V6_OPTIONS = ["--stage2-steps", "1", "--no-fifo-bypass", "--late-verdict", "--seed-reg"]
INTERVAL_US = {"1us": 1.0, "1ms": 1000.0}
FAMILY_DIR = {"surface": "surface_code_memory", "color": "color_code_memory", "bb": "bb_code_memory",
              "cultivation": "magic_state_cultivation", "fold": "fold_surface_cultivation"}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def rel(p) -> str:
    """Path relative to the repository when it lies inside it (designs.txt holds no machine paths)."""
    s, r = str(p), str(paths.REPO)
    return s[len(r) + 1:] if s.startswith(r + "/") else s


def designs(table: pathlib.Path, p: float) -> list[dict]:
    """One entry per synthesized design: geometry from the bundle name, Fmax from the row,
    instance = the design's circuit at p."""
    out = []
    for _, r in pd.read_csv(table).iterrows():
        m = SET.match(r.bundle)
        if not m:
            raise ValueError(f"cannot parse the set name {r.bundle}")
        banks, bps = int(m[1]), int(m[2])
        quant = tuple(int(x) for x in m.groups()[2:6])
        c, synth = int(m[7]), m[8]
        name = synth.rsplit("p", 1)[0] + "p" + str(p)
        out.append(dict(name=name, synth=synth, banks=banks, bps=bps, quant=quant, clusters=c,
                        width=int(r.width), fmax=float(r.fmax_mhz),
                        protocol=FAMILY_DIR[name.split("_")[0]]))
    return sorted(out, key=lambda d: d["name"])


def cycles(fmax: float, interval: str) -> int:
    return int(round(fmax * INTERVAL_US[interval]))


def write_parts(b8: pathlib.Path, bytes_per_shot: int, shots: int, part_shots: int,
                root: pathlib.Path) -> list[pathlib.Path]:
    data = b8.read_bytes()
    if len(data) < shots * bytes_per_shot:
        raise ValueError(f"{b8} holds fewer than {shots} shots")
    parts = []
    for i in range(shots // part_shots):
        d = root / f"part{i:02d}"
        f = d / "dets.b8"
        if not f.exists():
            d.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data[i * part_shots * bytes_per_shot:(i + 1) * part_shots * bytes_per_shot])
        parts.append(d)
    return parts


def job(part: pathlib.Path, tables: pathlib.Path, eta: int, bps: int, part_shots: int,
        periods: list[int], emulator: pathlib.Path) -> str:
    """Stream (if missing) + one batch per period (if missing) of one (part, eta)."""
    d = part / f"ogs{eta}"
    stream = d / "stream"
    done = []
    if not (stream / "manifest.json").exists():
        hb.run([sys.executable, hb.STREAM_GEN, "--tables", tables, "--out-dir", stream, "--dets",
                part / "dets.b8", "--shots", part_shots, "--expected", "--over-grow", eta, "--bps", bps])
        done.append("stream")
    for per in periods:
        out = d / f"p{per}_dl"
        if (out / "deadlines.csv").exists() and (out / "summary.json").exists():
            continue
        cmd = [str(emulator), str(tables), str(stream), "--out", str(out), "--period", str(per),
               "--over-grow", str(eta), "--bps", str(bps), *V6_OPTIONS]
        with open(d / f"p{per}_dl.log", "w") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=True)
        done.append(f"p{per}")
    return f"{part.parent.name}/{part.name}/ogs{eta}: " + (" ".join(done) if done else "exists")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--designs", type=pathlib.Path, default=paths.RESULT / "synthesis_v6" / "results.csv",
                    help="synthesis results table (collect_synth.py)")
    ap.add_argument("--p", type=float, default=0.001)
    ap.add_argument("--instances", help="comma list of instance names to run (default: every design)")
    ap.add_argument("--etas", default="1,2,3,5,8,10,15")
    ap.add_argument("--intervals", default="1us,1ms")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--part-shots", type=int, default=50)
    ap.add_argument("--family", default="v6_p001", help="output folder under runs/hw_latency/")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--cpsat-time-limit", type=float, default=600.0)
    ap.add_argument("--cpsat-workers", type=int, default=8)
    ap.add_argument("--emulator-bin", type=pathlib.Path, default=hb.EMULATOR_BIN)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    a = ap.parse_args(argv)
    etas = [int(x) for x in a.etas.split(",")]
    intervals = a.intervals.split(",")
    only = set(a.instances.split(",")) if a.instances else None
    if not a.dry_run and not a.emulator_bin.exists():
        raise SystemExit(f"{a.emulator_bin}: build the emulator first (hardware/emulator/README.md)")

    root = a.runs_root / "hw_latency" / a.family
    root.mkdir(parents=True, exist_ok=True)
    rows = {}
    dfile = root / "designs.txt"
    if dfile.exists():
        for ln in dfile.read_text().splitlines():
            if ln.strip():
                rows[ln.split()[0]] = ln
    for d in designs(a.designs, a.p):
        if only is not None and d["name"] not in only:
            continue
        inst = Instance.load(d["name"], a.data_root)
        hw = hb.hw_root(inst, a.runs_root)
        periods = [cycles(d["fmax"], iv) for iv in intervals]
        n_parts = a.shots // a.part_shots
        log(f"{d['name']}: design {d['synth']} (C {d['clusters']}, {d['fmax']} MHz), "
            f"{n_parts} parts x {a.part_shots} shots, etas {etas}, periods {periods}")
        if a.dry_run:
            continue
        tables = hb.compile_tables(inst, d["banks"], d["bps"], d["quant"], d["clusters"], hw,
                                   a.cpsat_time_limit, a.cpsat_workers)
        width = json.loads((tables / "manifest.json").read_text()).get("partition", {}).get("width")
        if width is not None and int(width) != d["width"]:
            log(f"  WARNING: table width {width} differs from the synthesized design's {d['width']}")
        samples = Samples.get(inst, a.seed, a.shots, a.runs_root)
        b8 = hb.write_b8(samples, hw)
        bytes_per_shot = math.ceil(inst.n_detectors / 8)
        parts = write_parts(b8, bytes_per_shot, a.shots, a.part_shots, root / d["name"])
        rows[d["name"]] = " ".join(map(str, [d["name"], rel(tables), rel(b8), bytes_per_shot, d["fmax"],
                                             cycles(d["fmax"], "1us"), cycles(d["fmax"], "1ms")]))
        dfile.write_text("\n".join(rows[k] for k in sorted(rows)) + "\n")
        t0 = time.time()
        with cf.ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(job, part, tables, eta, d["bps"], a.part_shots, periods, a.emulator_bin)
                    for eta in etas for part in parts]
            n_new = 0
            for f in futs:
                msg = f.result()
                n_new += not msg.endswith("exists")
        log(f"  {len(futs)} jobs, {n_new} computed, {time.time() - t0:.0f} s")
    log("done")


if __name__ == "__main__":
    main()
