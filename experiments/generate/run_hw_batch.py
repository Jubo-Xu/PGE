#!/usr/bin/env python
"""Run the hardware batch tools (SystemC pge_batch, Verilator tb_PGE_batch) on
an experiments sample and store the per-shot latency results.

    run_hw_batch.py <instance> --seed 7 --shots 20000 [--first 2000] --ogs 15
        (--period-us 1.0 --clock-mhz 200 | --gaps-us a,b,.. --clock-mhz 200
         | --period-cycles 200 | --gaps-cycles a,b,..)
        [--banks 16] [--bps 4] [--quant 4,8,16,16] [--clusters auto|N]
        [--clusters-quantile 1e-4] [--clusters-margin 1.5] [--workers 8]
        [--sim both|emulator|rtl] [--strict] [--force] [--runs-root R] [--data-root D]
        [--emulator-bin hardware/emulator/build/pge_batch] [--cpsat-time-limit S]

`--clusters auto` (default) sizes the slot count C from the sample: a golden-model
run over every shot, C = ceil16(1.5 x the 1-1e-4 quantile of slots used), at most
n_det; a shot needing more ends as stuck.  --first N streams only the first N shots
of the sample so the results stay joinable with the software runs.  Three steps,
each skipped when its output exists:
  1. tables   runs/<proto>/<name>/hw/tables/<set>/   <set> = pge_b<B>_m<bps>_q<f>.<w>.<g>.<vw>_c<C>__<name>
  2. stream   runs/<proto>/<name>/hw/streams/<set>/<key>_ogs<K>/   <key> = s<seed>_n<shots>[_first<N>]
              round words (from hw/samples/<key>.b8) + the golden model's verdicts
  3. batch    runs/<proto>/<name>/hw/batch/<sim>__b<B>_q<quant>_c<C>__ogs<K>_bps<m>__<schedule>__<key>/
              shots.csv + summary.json from the tool, config.json from here
Schedule = cycle gap between consecutive rounds (period or total_rounds-1 gaps;
microseconds converted with the clock).  --sim both compares the two CSVs.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lib import paths                                   # noqa: E402
from lib.instance import Instance                       # noqa: E402
from lib.samples import Samples                         # noqa: E402
from lib.pge_runner import PGEConfig, PGERun            # noqa: E402

HW = paths.REPO / "hardware"
COMPILER_CLI = HW / "compiler" / "pge" / "cli.py"
STREAM_GEN = HW / "verification" / "pge" / "gen_shot_stream.py"
EMULATOR_BIN = HW / "emulator" / "build" / "pge_batch"
RTL_SCRIPT = HW / "rtl" / "scripts" / "pge_batch.sh"
DEFAULT_QUANT = (4, 8, 16, 16)    # frac, weight, gap, vw bits
SIMS = ("emulator", "rtl")


def log(msg: str) -> None:
    print(f"[hw_batch] {msg}", flush=True)


def run(cmd: list[str], env: dict | None = None) -> str:
    """Run a tool, echo its output, raise on failure."""
    log("$ " + " ".join(str(c) for c in cmd))
    p = subprocess.run([str(c) for c in cmd], env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout.splitlines():
        # Verilator build log only on failure
        if line.startswith("[verilator] ") and p.returncode == 0 and "%" not in line:
            continue
        print(line)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} exited {p.returncode}")
    return p.stdout


# ---- naming ---------------------------------------------------------------
def config_name(banks: int, bps: int, quant: tuple[int, int, int, int], clusters: int) -> str:
    return f"pge_b{banks}_m{bps}_q{quant[0]}.{quant[1]}.{quant[2]}.{quant[3]}_c{clusters}"


def set_name(inst: Instance, banks: int, bps: int, quant: tuple[int, int, int, int],
             clusters: int) -> str:
    return f"{config_name(banks, bps, quant, clusters)}__{inst.name}"


def hw_root(inst: Instance, runs_root: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(runs_root) / inst.protocol / inst.name / "hw"


def schedule_tag(period: int | None, gaps: list[int] | None) -> str:
    if period is not None:
        return f"p{period}"
    if len(gaps) <= 4:
        return "g" + "-".join(str(g) for g in gaps)
    return "g" + hashlib.sha256(",".join(str(g) for g in gaps).encode()).hexdigest()[:8]


def batch_name(sim: str, banks: int, bps: int, quant, clusters: int, ogs: int,
               period, gaps, sample_key: str) -> str:
    q = "q{}.{}.{}.{}".format(*quant)
    return f"{sim}__b{banks}_{q}_c{clusters}__ogs{ogs}_bps{bps}__{schedule_tag(period, gaps)}__{sample_key}"


# ---- step 0: C from the sample's slot usage ---------------------------------
def size_clusters(inst: Instance, samples: Samples, ogs: int, bps: int, quant,
                  runs_root: pathlib.Path, workers: int, chunk: int,
                  quantile: float = 1e-4, margin: float = 1.5) -> tuple[int, dict]:
    """C = ceil16(margin x the (1 - quantile) quantile of slots used per shot), from a
    golden-model run over the sample (cached like any PGE run)."""
    cfg = PGEConfig(backend="python_sync_global_hardware", gap_type="binary",
                    over_grow_step=ogs, bits_per_step=bps, quant=tuple(quant[:3]))
    path = PGERun.path_for(inst, samples.seed, cfg, runs_root)
    # a campaign run of the per-cluster model on the same shots serves as well
    # (n_total_clusters == slots used; independent of the quantisation)
    pge_dir = pathlib.Path(runs_root) / inst.protocol / inst.name / "pge"
    others = sorted(d for d in pge_dir.glob(f"python_sync_hardware__*__ogs{ogs}_bps{bps}__*__s{samples.seed}")
                    if PGERun(d).available >= samples.shots) if pge_dir.exists() else []
    if path.exists() and not PGERun.missing_chunks(path, samples):
        log(f"slot statistics from {path}")
        run, col = PGERun(path, samples.shots), "n_cluster_slots_used"
    elif others:
        log(f"slot statistics from the campaign run {others[0]}")
        run, col = PGERun(others[0], samples.shots), "n_total_clusters"
    else:
        log(f"slot statistics: golden model over {samples.shots} shots ({workers} workers)")
        run, col = PGERun.ensure(inst, samples, cfg, runs_root, workers=workers, chunk=chunk), "n_cluster_slots_used"
    slots = run.arrays[col].astype(int)
    path = run.dir
    q = int(np.quantile(slots, 1 - quantile))
    c = max(16, -(-int(math.ceil(q * margin)) // 16) * 16)
    c = min(c, inst.n_detectors)
    rule = {"quantile": quantile, "margin": margin, "source_run": str(path.relative_to(runs_root)),
            "slots_quantile": q, "slots_max": int(slots.max()), "slots_mean": float(slots.mean())}
    log(f"slots per shot: mean {rule['slots_mean']:.1f}, q(1-{quantile:g}) {q}, max {rule['slots_max']} "
        f"-> C = {c} (n_det {inst.n_detectors})")
    return c, rule


# ---- step 1: tables -------------------------------------------------------
def compile_tables(inst: Instance, banks: int, bps: int, quant, clusters: int, root: pathlib.Path,
                   time_limit: float | None, cpsat_workers: int | None,
                   force: bool = False) -> pathlib.Path:
    name = set_name(inst, banks, bps, quant, clusters)
    out = root / "tables" / name
    if (out / "manifest.json").exists() and not force:
        log(f"tables exist: {out}")
        return out
    if out.exists():
        shutil.rmtree(out)
    cfg = {
        "name": config_name(banks, bps, quant, clusters), "version": 1,
        "memory": {"banks": banks, "ports_per_bank": 1},
        "engine": {"max_bits_per_step": bps, "max_clusters": int(clusters)},
        "quant": {"frac_bits": quant[0], "weight_bits": quant[1],
                  "gap_bits": quant[2], "vw_bits": quant[3]},
        "cpsat": {"time_limit_s": 60.0 if time_limit is None else float(time_limit),
                  "num_workers": 8 if cpsat_workers is None else int(cpsat_workers)},
    }
    # the compiler names the set after the circuit file: stage a copy named after the instance
    stage = root / "tables" / "_staging" / name
    stage.mkdir(parents=True, exist_ok=True)
    circuit = stage / f"{inst.name}.stim"
    shutil.copyfile(inst.dir / inst.meta["circuit"]["file"], circuit)
    config = stage / f"config_{cfg['name']}.json"
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    run([sys.executable, COMPILER_CLI, circuit, config, "--out", root / "tables"])
    shutil.rmtree(stage.parent)
    if not (out / "manifest.json").exists():
        raise RuntimeError(f"compiler did not produce {out}")
    return out


# ---- step 2: stream -------------------------------------------------------
def write_b8(samples: Samples, root: pathlib.Path) -> pathlib.Path:
    """Dump the packed dets (already stim's b8 layout)."""
    path = root / "samples" / f"{samples.key}.b8"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(samples.dets_packed.tobytes())
    return path


def shots_key(samples: Samples, first: int | None) -> str:
    """The sample key, plus the prefix length when only the first shots run."""
    return samples.key + ("" if first is None or first >= samples.shots else f"_first{first}")


def make_stream(tables: pathlib.Path, samples: Samples, first: int | None, ogs: int, bps: int,
                root: pathlib.Path, force: bool = False) -> pathlib.Path:
    out = root / "streams" / tables.name / f"{shots_key(samples, first)}_ogs{ogs}"
    if (out / "manifest.json").exists() and not force:
        log(f"stream exists: {out}")
        return out
    if out.exists():
        shutil.rmtree(out)
    b8 = write_b8(samples, root)
    n = samples.shots if first is None else min(first, samples.shots)
    run([sys.executable, STREAM_GEN, "--tables", tables, "--out-dir", out, "--dets", b8,
         "--shots", n, "--expected", "--over-grow", ogs, "--bps", bps])
    return out


# ---- step 3: batch --------------------------------------------------------
def run_batch(sim: str, tables: pathlib.Path, stream: pathlib.Path, out: pathlib.Path,
              period: int | None, gaps: list[int] | None, strict: bool,
              emulator_bin: pathlib.Path, build_dir: pathlib.Path) -> float:
    sched = ["--period", period] if period is not None else ["--gaps", ",".join(map(str, gaps))]
    env = None
    if sim == "emulator":
        if not emulator_bin.exists():
            raise FileNotFoundError(f"{emulator_bin}: build the emulator first "
                                    f"(hardware/emulator/README.md)")
        cmd = [emulator_bin, tables, stream, "--out", out, *sched]
    else:
        # the script needs verilator and python3 on PATH: this interpreter's env has both
        env = dict(os.environ)
        env["PATH"] = str(pathlib.Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        if shutil.which("verilator", path=env["PATH"]) is None:
            raise FileNotFoundError("verilator not on PATH (conda env basic_quantum)")
        cmd = ["bash", RTL_SCRIPT, tables, stream, "--out", out, *sched,
               "--quiet", "--build-dir", build_dir]
    if strict:
        cmd.append("--strict")
    t0 = time.time()
    run(cmd, env=env)
    return time.time() - t0


def compare_csv(a: pathlib.Path, b: pathlib.Path) -> dict:
    la = (a / "shots.csv").read_text().splitlines()
    lb = (b / "shots.csv").read_text().splitlines()
    diff = sum(1 for x, y in zip(la, lb) if x != y) + abs(len(la) - len(lb))
    return {"identical": diff == 0, "differing_lines": diff}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instance")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--shots", type=int, required=True, help="the sample s<seed>_n<shots>")
    ap.add_argument("--first", type=int, help="run only the first N shots of that sample "
                    "(per-shot results stay joinable with the software runs on it)")
    ap.add_argument("--ogs", type=int, required=True, help="over-grow steps (model verdicts + tools)")
    g = ap.add_argument_group("hardware configuration (the table set)")
    g.add_argument("--banks", type=int, default=16, help="scan / table banks (power of two)")
    g.add_argument("--bps", type=int, default=4, help="bits per step")
    g.add_argument("--quant", default="{},{},{},{}".format(*DEFAULT_QUANT),
                   help="frac_bits,weight_bits,gap_bits,vw_bits")
    g.add_argument("--clusters", default="auto",
                   help="cluster slots C: 'auto' (from the sample's slot usage) or a number")
    g.add_argument("--clusters-quantile", type=float, default=1e-4)
    g.add_argument("--clusters-margin", type=float, default=1.5)
    g.add_argument("--workers", type=int, default=8, help="golden-model workers for --clusters auto")
    g.add_argument("--chunk", type=int, default=256)
    g.add_argument("--cpsat-time-limit", type=float, help="compiler partition time limit (s)")
    g.add_argument("--cpsat-workers", type=int)
    s = ap.add_argument_group("arrival schedule (gap between consecutive rounds of a shot)")
    x = s.add_mutually_exclusive_group(required=True)
    x.add_argument("--period-us", type=float)
    x.add_argument("--gaps-us", help="total_rounds-1 comma-separated values")
    x.add_argument("--period-cycles", type=int)
    x.add_argument("--gaps-cycles")
    s.add_argument("--clock-mhz", type=float, help="required with --period-us / --gaps-us")
    ap.add_argument("--sim", choices=("both",) + SIMS, default="both")
    ap.add_argument("--strict", action="store_true",
                    help="tool exits non-zero on a reject-round mismatch vs the model")
    ap.add_argument("--emulator-bin", type=pathlib.Path, default=EMULATOR_BIN)
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--force", action="store_true", help="rerun the batch step (not tables/stream)")
    a = ap.parse_args(argv)

    quant = tuple(int(v) for v in a.quant.split(","))
    if len(quant) != 4:
        raise SystemExit("--quant takes four integers: frac_bits,weight_bits,gap_bits,vw_bits")
    if (a.period_us is not None or a.gaps_us is not None) and not a.clock_mhz:
        raise SystemExit("--clock-mhz is required with --period-us / --gaps-us")

    inst = Instance.load(a.instance, a.data_root)
    root = hw_root(inst, a.runs_root)
    period = gaps = None
    if a.period_cycles is not None:
        period = a.period_cycles
    elif a.period_us is not None:
        period = int(round(a.period_us * a.clock_mhz))
    elif a.gaps_cycles is not None:
        gaps = [int(v) for v in a.gaps_cycles.split(",")]
    else:
        gaps = [int(round(float(v) * a.clock_mhz)) for v in a.gaps_us.split(",")]
    if gaps is not None and len(gaps) != inst.total_rounds - 1:
        raise SystemExit(f"{inst.name} has {inst.total_rounds} rounds: "
                         f"{inst.total_rounds - 1} gaps expected, got {len(gaps)}")
    if period is not None and period < 1 or gaps is not None and min(gaps) < 1:
        raise SystemExit("every gap must be at least one cycle")

    if a.first is not None and a.first < 1:
        raise SystemExit("--first must be at least 1")
    samples = Samples.get(inst, a.seed, a.shots, a.runs_root)
    key = shots_key(samples, a.first)
    if a.clusters == "auto":
        clusters, rule = size_clusters(inst, samples, a.ogs, a.bps, quant, a.runs_root,
                                       a.workers, a.chunk, a.clusters_quantile, a.clusters_margin)
    else:
        clusters, rule = int(a.clusters), None
        if not 1 <= clusters <= inst.n_detectors:
            raise SystemExit(f"--clusters must be in 1 .. n_det ({inst.n_detectors})")
    tables = compile_tables(inst, a.banks, a.bps, quant, clusters, root, a.cpsat_time_limit,
                            a.cpsat_workers)
    stream = make_stream(tables, samples, a.first, a.ogs, a.bps, root)

    sims = SIMS if a.sim == "both" else (a.sim,)
    outs = {}
    for sim in sims:
        out = root / "batch" / batch_name(sim, a.banks, a.bps, quant, clusters, a.ogs, period, gaps, key)
        outs[sim] = out
        if (out / "summary.json").exists() and not a.force:
            log(f"batch exists: {out}")
            continue
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        try:
            seconds = run_batch(sim, tables, stream, out, period, gaps, a.strict, a.emulator_bin,
                                root / "vbuild" / f"{tables.name}__{stream.name}")
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)   # no half-written batch folder
            raise
        config = {
            "instance": inst.label, "samples": samples.key, "sim": sim,
            "shots": samples.shots if a.first is None else min(a.first, samples.shots),
            "tables": str(tables.relative_to(a.runs_root)), "stream": str(stream.relative_to(a.runs_root)),
            "banks": a.banks, "bits_per_step": a.bps, "quant": list(quant), "over_grow_step": a.ogs,
            "clusters": clusters, "clusters_rule": rule,
            "clock_mhz": a.clock_mhz, "period_us": a.period_us,
            "gaps_us": None if a.gaps_us is None else [float(v) for v in a.gaps_us.split(",")],
            "period_cycles": period, "gaps_cycles": gaps, "strict": a.strict,
            "seconds": round(seconds, 1), "created": datetime.date.today().isoformat(),
            "argv": sys.argv[1:] if argv is None else list(argv),
        }
        (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        summ = json.loads((out / "summary.json").read_text())
        lat = summ["all"]["latency"]
        log(f"{sim}: {summ['accepted']} accepted, {summ['rejected']} rejected "
            f"({summ['early']} early, {summ['stuck']} stuck), latency mean {lat['mean']:.1f} max {lat['max']} cycles, "
            f"{seconds:.0f} s -> {out}")

    if len(outs) == 2:
        cmp = compare_csv(outs["emulator"], outs["rtl"])
        for out in outs.values():
            cfg = json.loads((out / "config.json").read_text())
            cfg["emulator_vs_rtl"] = cmp
            (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log("emulator vs rtl shots.csv: " + ("identical" if cmp["identical"]
                                           else f"{cmp['differing_lines']} lines differ"))


if __name__ == "__main__":
    main()
