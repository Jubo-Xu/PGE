#!/usr/bin/env python
"""Build the synthesis bundles of one or more instances: tables, stream and
`hardware/synth/gen_synth.py` bundle per instance, under runs/synth/.

    run_hw_synth.py <instance> [<instance> ...] --seed 7 --shots 20000 --ogs 15
        [--banks 16] [--bps 4] [--quant 4,8,16,16] [--clusters auto|N] [--workers 8]
        [--part xcvp1902-vsva6865-2MP-e-S] [--period-ns 2.0] [--threads 8]
        [--behav-shots 10] [--post-shots 10] [--sim-period 1000] [--sim-shots 60]
        [--check] [--force] [--runs-root R] [--data-root D]

Per instance (steps and folders as run_hw_batch.py, each skipped when present):
C from the sample, table set, stream of the first --sim-shots shots, then the
bundle `runs/synth/<set name>/` (rebuilt with --force).  --check runs the bundle's
behavioural simulation here with Verilator (hardware/synth/check_bundle.sh).

Then, on or towards the Vivado host:
    hardware/synth/run_synth.sh experiments/runs/synth [<set name> ...]
    python hardware/synth/collect_synth.py experiments/runs/synth --out experiments/result/synthesis
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lib import paths                                   # noqa: E402
from lib.instance import Instance                       # noqa: E402
from lib.samples import Samples                         # noqa: E402
import run_hw_batch as hb                               # noqa: E402

GEN_SYNTH = hb.HW / "synth" / "gen_synth.py"
CHECK_BUNDLE = hb.HW / "synth" / "check_bundle.sh"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--shots", type=int, help="the first N shots of stream s<seed>; default: all stored "
                    "(the campaign's sample)")
    ap.add_argument("--ogs", type=int, required=True, help="over-grow steps")
    g = ap.add_argument_group("hardware configuration (as run_hw_batch)")
    g.add_argument("--banks", type=int, default=16)
    g.add_argument("--bps", type=int, default=4)
    g.add_argument("--quant", default="{},{},{},{}".format(*hb.DEFAULT_QUANT))
    g.add_argument("--clusters", default="auto")
    g.add_argument("--clusters-quantile", type=float, default=1e-4)
    g.add_argument("--clusters-margin", type=float, default=1.5)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--chunk", type=int, default=256)
    g.add_argument("--cpsat-time-limit", type=float)
    g.add_argument("--cpsat-workers", type=int)
    s = ap.add_argument_group("bundle")
    s.add_argument("--part", default="xcvp1902-vsva6865-2MP-e-S")
    s.add_argument("--period-ns", type=float, default=2.0)
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--behav-shots", type=int, default=10)
    s.add_argument("--post-shots", type=int, default=10)
    s.add_argument("--sim-period", type=int, default=1000)
    s.add_argument("--sim-shots", type=int, default=60, help="shots in the bundle's stream (first of the sample)")
    s.add_argument("--stage2-steps", type=int, default=0, help="gen_synth: RREF classify steps per cycle (0 = m)")
    s.add_argument("--no-fifo-bypass", action="store_true", help="gen_synth: store every RREF beat first")
    s.add_argument("--late-verdict", action="store_true", help="gen_synth: cluster verdict one cycle later")
    s.add_argument("--seed-reg", action="store_true", help="gen_synth: registered seed pick")
    s.add_argument("--impl", default="default", help="gen_synth: Vivado implementation flow")
    s.add_argument("--check", action="store_true", help="run the bundle's RTL sim here with Verilator")
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--force", action="store_true", help="rebuild existing bundles")
    a = ap.parse_args(argv)

    quant = tuple(int(v) for v in a.quant.split(","))
    if len(quant) != 4:
        raise SystemExit("--quant takes four integers: frac_bits,weight_bits,gap_bits,vw_bits")
    synth_root = pathlib.Path(a.runs_root) / "synth"
    built = []
    for ref in a.instances:
        inst = Instance.load(ref, a.data_root)
        root = hb.hw_root(inst, a.runs_root)
        if a.shots is None:      # everything stored in the stream
            if not Samples.dir_for(inst, a.seed, a.runs_root).exists():
                raise SystemExit(f"{inst.name}: no stream s{a.seed}; give --shots")
            samples = Samples.open(inst, a.seed, None, a.runs_root)
        else:
            samples = Samples.get(inst, a.seed, a.shots, a.runs_root)
        if a.clusters == "auto":
            clusters, rule = hb.size_clusters(inst, samples, a.ogs, a.bps, quant, a.runs_root,
                                              a.workers, a.chunk, a.clusters_quantile, a.clusters_margin)
        else:
            clusters, rule = int(a.clusters), None
        tables = hb.compile_tables(inst, a.banks, a.bps, quant, clusters, root,
                                   a.cpsat_time_limit, a.cpsat_workers)
        stream = hb.make_stream(tables, samples, min(a.sim_shots, samples.shots), a.ogs, a.bps, root)
        bundle = synth_root / tables.name
        if (bundle / "bundle.json").exists() and not a.force:
            hb.log(f"bundle exists: {bundle}")
        else:
            hb.run([sys.executable, GEN_SYNTH, tables, "--stream", stream, "--out-dir", synth_root,
                    "--part", a.part, "--period-ns", a.period_ns, "--threads", a.threads,
                    "--behav-shots", a.behav_shots, "--post-shots", a.post_shots,
                    "--sim-period", a.sim_period, "--stage2-steps", a.stage2_steps, "--impl", a.impl]
                   + ["--no-fifo-bypass"] * a.no_fifo_bypass + ["--late-verdict"] * a.late_verdict
                   + ["--seed-reg"] * a.seed_reg)
            info = json.loads((bundle / "bundle.json").read_text())
            info["instance"] = inst.label
            info["experiments"] = {"sample": samples.key, "over_grow_step": a.ogs, "clusters": clusters,
                                   "clusters_rule": rule, "tables": str(tables.relative_to(a.runs_root)),
                                   "stream": str(stream.relative_to(a.runs_root))}
            (bundle / "bundle.json").write_text(json.dumps(info, indent=1) + "\n")
        if a.check:   # verilator lives beside this interpreter (conda env)
            env = dict(os.environ)
            env["PATH"] = str(pathlib.Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
            hb.run(["bash", CHECK_BUNDLE, bundle], env=env)
        built.append(bundle)
    hb.log("bundles:\n  " + "\n  ".join(str(b) for b in built))


if __name__ == "__main__":
    main()
