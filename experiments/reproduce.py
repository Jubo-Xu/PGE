#!/usr/bin/env python
"""Artifact evaluation: reproduce the paper's figures at three levels.

    reproduce.py figures [--out DIR]    redraw every figure from the tracked CSV tables into
                                        result/figures_reproduced/ (seconds)
    reproduce.py quick [--workers N]    one small cell end to end: instance, sample, PGE, decoders,
                                        acceptance sweep, summary (about a minute)
    reproduce.py full  [--workers N] [--skip-hardware] [--with-vivado] [--only TEXT]
                                        every campaign, sweep, table and figure (days of CPU time)
    any level: --dry-run lists the commands without running them.

Every step is a script of this folder with its usual arguments, and every step skips the
outputs it already finds (campaigns per run chunk, sweeps per file, hardware per run), so an
interrupted `full` continues where it stopped when started again.  The campaigns of `full` use
the C++ core (`--backend cpp`); the paper's numbers were produced with the Python model, which
the core reproduces shot for shot (experiments/tests/test_cpp_core.py).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib import paths                                    # noqa: E402

GEN, ANA, CAMP = HERE / "generate", HERE / "analyze", HERE / "campaigns"
SYNTH = paths.REPO / "hardware" / "synth"
ALL_OGS = "1,2,3,5,8,10,15,20,30,50"
PLOTS = ["plot_case_a", "plot_case_b", "plot_case_c", "plot_per_obs", "plot_quant", "plot_latency"]
V6_SYNTH = ["--stage2-steps", "1", "--no-fifo-bypass", "--late-verdict", "--seed-reg", "--period-ns", "5",
            "--cpsat-time-limit", "600", "--check"]
# the synthesis grid: the highest campaign p of each code (surface d9 needs the congestion flow)
SYNTH_INSTANCES = ["surface_d3r3p0.003", "surface_d5r5p0.003", "surface_d7r7p0.003", "surface_d11r11p0.003",
                   "color_d3r3p0.002", "color_d5r5p0.002", "color_d7r7p0.002", "color_d9r9p0.002",
                   "color_d11r11p0.002", "bb_n72d6r6p0.003", "bb_n90d10r10p0.003", "bb_n144d12r12p0.003",
                   "cultivation_d3d9r0p0.002", "cultivation_d5d11r0p0.001"]
SYNTH_CONGESTION = ["surface_d9r9p0.003"]
# latency over-grow sweep: the designs up to d9 (d11 at 1 us is far behind the arrivals anyway)
LATENCY_SWEEP = ["surface_d3r3p0.001", "surface_d5r5p0.001", "surface_d7r7p0.001", "surface_d9r9p0.001",
                 "color_d3r3p0.001", "color_d5r5p0.001", "color_d7r7p0.001", "color_d9r9p0.001",
                 "bb_n72d6r6p0.001", "bb_n90d10r10p0.001", "bb_n144d12r12p0.001",
                 "cultivation_d3d9r0p0.001", "cultivation_d5d11r0p0.001"]


class Step:
    def __init__(self, name: str, argv: list, note: str = ""):
        self.name, self.argv, self.note = name, [str(x) for x in argv], note

    def command(self) -> str:
        return " ".join(["python"] + [a.replace(str(paths.REPO) + "/", "") for a in self.argv])


def py(script: pathlib.Path, *args) -> list:
    return [sys.executable, script, *args]


def run_steps(steps: list[Step], dry_run: bool) -> None:
    for i, s in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {s.name}" + (f"  ({s.note})" if s.note else ""), flush=True)
        print("    " + s.command(), flush=True)
        if dry_run:
            continue
        t0 = time.time()
        r = subprocess.run(s.argv, cwd=paths.REPO)
        if r.returncode:
            raise SystemExit(f"step {s.name} failed (exit {r.returncode}); fix and run again: "
                             f"finished work is kept")
        print(f"    done in {time.time() - t0:.0f} s", flush=True)


# ---- levels -------------------------------------------------------------------------------
def figures_steps(out: pathlib.Path) -> list[Step]:
    """Each plot script redraws from the tracked CSVs, copied first so result/figures/ stays as committed."""
    steps = []
    for p in PLOTS:
        case = p[len("plot_"):]
        src, dst = paths.RESULT / "figures" / case, out / case
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.csv"):
            shutil.copyfile(f, dst / f.name)
        steps.append(Step(p, py(ANA / f"{p}.py", "--from-csv", "--out", dst), f"from {src.relative_to(paths.REPO)}/*.csv"))
    return steps


def quick_steps(workers: int) -> list[Step]:
    m = CAMP / "quick.json"
    return [
        Step("campaign quick", py(GEN / "campaign.py", m, "--workers", workers),
             "instance, 20000-shot sample, PGE (C++ core), pymatching and pymatching_gap"),
        Step("sweep quick", py(ANA / "batch_sweep.py", m, "--ogs", "15", "--workers", 2, "--force"),
             "acceptance sweeps A / ref / C of that cell"),
    ]


def quick_summary(runs_root: pathlib.Path) -> None:
    """The strict operating point of the quick cell, from its case A sweep."""
    cell = runs_root / "surface_code_memory" / "surface_d3r3p0.001" / "sweep" / "s7_n20000"
    j = json.loads((cell / "A_pymatching__masknone__ogs15.json").read_text())
    rows = j["block_shots"]
    base, strict = rows[0], rows[-1]
    n, rounds = j["n_candidates"], j["n_rounds"]
    hist = strict["term_round_counts"]
    rejected = n - strict["accepted"]
    rej_hist = hist[:-1] + [rejected - sum(hist[:-1])]
    mean_round = sum((r + 1) * c for r, c in enumerate(rej_hist)) / max(rejected, 1)
    print(f"\nquick cell surface d3, p 0.001, {j['shots']} shots, decoder pymatching, PGE over-grow 15")
    print(f"  decoder alone          LER {base['errors'] / base['accepted']:.2e} ({base['errors']} errors)")
    print(f"  reject every PGE flag  rejects {100 * rejected / n:.1f} %, LER on kept "
          f"{strict['errors'] / strict['accepted']:.2e} ({strict['errors']} errors), "
          f"mean rejection round {mean_round:.2f} of {rounds}")
    print(f"  sweep: {cell / 'A_pymatching__masknone__ogs15.json'}")


def full_steps(workers: int, skip_hardware: bool, with_vivado: bool) -> list[Step]:
    s = []
    cp = ["--backend", "cpp", "--workers", workers]
    manifests = ([CAMP / "standard.json"] + [CAMP / f"ogs{k}.json" for k in (1, 2, 3, 5, 8, 10, 20)]
                 + sorted((CAMP / "bb_pool").glob("ogs*.json"), key=lambda p: int(p.stem[3:]))
                 + sorted((CAMP / "cultivation_ogs").glob("ogs*.json"))
                 + sorted((CAMP / "fold").glob("ogs*.json"), key=lambda p: int(p.stem[3:]))
                 + sorted((CAMP / "quant").glob("ogs*.json"), key=lambda p: int(p.stem[3:])))
    for m in manifests:
        s.append(Step(f"campaign {m.relative_to(CAMP)}", py(GEN / "campaign.py", m, *cp)))
    sw = ["--ogs", ALL_OGS, "--all-shots", "--backend", "cpp"]
    for proto in ("surface_code_memory", "color_code_memory", "magic_state_cultivation"):
        s.append(Step(f"sweeps {proto}", py(ANA / "batch_sweep.py", CAMP / "standard.json", *sw,
                                            "--only", proto, "--workers", min(workers, 24))))
    s.append(Step("sweeps bb_code_memory", py(ANA / "batch_sweep.py", CAMP / "standard.json", *sw,
                                              "--only", "bb_code_memory", "--workers", 1),
                  "one at a time: a 22M-shot BB cell needs ~60 GB"))
    s.append(Step("sweeps fold", py(ANA / "batch_sweep.py", CAMP / "fold" / "ogs1.json", "--ogs", ALL_OGS,
                                    "--backend", "cpp", "--workers", min(workers, 4))))
    s.append(Step("collect", py(ANA / "collect.py"), "result/tables/*.csv (~11 GB peak)"))
    for p in PLOTS[:-1]:
        extra = ["--pge-backend", "cpp"] if p in ("plot_per_obs", "plot_quant") else []
        s.append(Step(p, py(ANA / f"{p}.py", *extra)))
    if skip_hardware:
        return s
    if with_vivado:
        s.append(Step("synthesis bundles", py(GEN / "run_hw_synth.py", *SYNTH_INSTANCES, "--seed", 1,
                                              "--ogs", 15, *V6_SYNTH),
                      "tables, streams, Vivado bundles under runs/synth/"))
        s.append(Step("synthesis bundle d9", py(GEN / "run_hw_synth.py", *SYNTH_CONGESTION, "--seed", 1,
                                                "--ogs", 15, *V6_SYNTH, "--impl", "congestion")))
        s.append(Step("vivado", ["bash", SYNTH / "run_synth.sh", paths.RUNS / "synth"],
                      "hours per design; needs hardware/synth/vivado.env"))
        s.append(Step("collect synthesis", py(SYNTH / "collect_synth.py", paths.RUNS / "synth", "--out",
                                              paths.RESULT / "synthesis_v6")))
    s.append(Step("latency ogs 15", py(GEN / "run_hw_latency.py", "--etas", 15, "--workers", workers),
                  "every synthesized design at p 0.001; Fmax from result/synthesis_v6/results.csv"))
    s.append(Step("latency over-grow sweep", py(GEN / "run_hw_latency.py", "--etas", "1,2,3,5,8,10",
                                                "--instances", ",".join(LATENCY_SWEEP), "--workers", workers)))
    s.append(Step("plot_latency", py(ANA / "plot_latency.py")))
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("level", choices=("figures", "quick", "full"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "figures_reproduced",
                    help="figures: output folder")
    ap.add_argument("--only", help="full: only steps whose name contains this text")
    ap.add_argument("--skip-hardware", action="store_true", help="full: no emulator latency runs")
    ap.add_argument("--with-vivado", action="store_true",
                    help="full: resynthesize the designs (otherwise the tracked synthesis table is used)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.level == "figures":
        steps = figures_steps(a.out)
    elif a.level == "quick":
        steps = quick_steps(a.workers)
    else:
        steps = full_steps(a.workers, a.skip_hardware, a.with_vivado)
        if a.only:
            steps = [s for s in steps if a.only in s.name]
    run_steps(steps, a.dry_run)
    if a.level == "quick" and not a.dry_run:
        quick_summary(paths.RUNS)
    elif a.level == "figures" and not a.dry_run:
        print(f"figures in {a.out}; compare with {paths.RESULT / 'figures'}")


if __name__ == "__main__":
    main()
