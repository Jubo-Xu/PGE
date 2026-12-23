#!/usr/bin/env python
"""Run a campaign manifest: instances x one sample x PGE x decoders.

    campaign.py <manifest.json> [--only <substring>] [--workers 32] [--chunk 256]
        [--dry-run] [--data-root DATA] [--runs-root RUNS]

Every step (instance, sample chunks, PGE and decode run chunks) is skipped when its
output exists, so the script is restartable and a larger `shots` only grows the
stream and the runs by whole chunks; delete a chunk file to redo it.  Jobs run one
after another with a pool of --workers; failures are logged, exit code 1 if any.
Log: <runs-root>/campaigns/<manifest name>.log (appended).

Manifest (JSON):
    name, seed, pge {PGEConfig fields}, groups [
      {protocol, decoders [<spec>...], points [
        {args [generator args without --p], p <float or list>,
         shots <int or list matching p>, decoders [<spec>...] (optional override)} ]} ]
    decoder spec = "name" | {"decoder": name, "dem", "mask", "decode_all", "params": {}}
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lib import paths                                    # noqa: E402
from lib.instance import Instance                        # noqa: E402
from lib.samples import Samples                          # noqa: E402
from lib.pge_runner import PGEConfig, PGERun             # noqa: E402
from lib.decoders import DecodeConfig, DecodeRun         # noqa: E402


def decode_config(spec) -> DecodeConfig:
    if isinstance(spec, str):
        return DecodeConfig(spec)
    return DecodeConfig(spec["decoder"], spec.get("dem"), spec.get("mask"),
                        bool(spec.get("decode_all", False)),
                        tuple(sorted(spec.get("params", {}).items())))


def expand(manifest: dict) -> list[dict]:
    """One job per (point, p): protocol, generate args, shots, decoder configs."""
    jobs = []
    for g in manifest["groups"]:
        for pt in g["points"]:
            ps = pt["p"] if isinstance(pt["p"], list) else [pt["p"]]
            shots = pt["shots"] if isinstance(pt["shots"], list) else [pt["shots"]] * len(ps)
            if len(shots) != len(ps):
                raise ValueError(f"{g['protocol']} {pt['args']}: shots must match p")
            for p, n in zip(ps, shots):
                jobs.append(dict(protocol=g["protocol"], args=[*pt["args"], "--p", str(p)],
                                 shots=int(n),
                                 decoders=[decode_config(s) for s in pt.get("decoders", g["decoders"])]))
    return jobs


class Log:
    def __init__(self, path: pathlib.Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")

    def __call__(self, msg: str) -> None:
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def find_instance(protocol: str, args: list[str], data_root: pathlib.Path) -> Instance | None:
    """The instance under data_root/<protocol> generated with exactly these args."""
    for meta in pathlib.Path(data_root, protocol).glob("*/meta.json"):
        if json.loads(meta.read_text())["generate"]["args"] == list(args):
            return Instance(meta.parent)
    return None


def run_job(job: dict, pge_cfg: PGEConfig, seed: int, a, log) -> bool:
    """True if every step of the job is done (now or before); a dry run creates nothing."""
    label = f"{job['protocol']} {' '.join(job['args'])} n{job['shots']}"
    ok = True
    try:
        inst = find_instance(job["protocol"], job["args"], a.data_root)
        if inst is None:
            if a.dry_run:
                log(f"{label}: instance pending (sample, pge and decoders too)")
                return True
            t = time.perf_counter()
            inst = Instance.create(job["protocol"], job["args"], a.data_root)
            log(f"{inst.name}: instance created ({time.perf_counter() - t:.1f} s, "
                f"{inst.n_detectors} det, {inst.meta['dems']['raw']['n_faults']} faults)")
        if a.dry_run:
            d = Samples.dir_for(inst, seed, a.runs_root)
            have = d.exists() and Samples(d).available >= job["shots"]
            log(f"{inst.name}: sample s{seed}_n{job['shots']} "
                + ("exists" if have else "pending"))
            if not have:
                return True
            samples = Samples(d, job["shots"])
        else:
            t = time.perf_counter()
            samples = Samples.get(inst, seed, job["shots"], a.runs_root)
            log(f"{inst.name}: sample {samples.key} ({time.perf_counter() - t:.1f} s)")
    except Exception:
        log(f"{label}: FAILED\n{traceback.format_exc()}")
        return False

    steps = [("pge", PGERun.path_for(inst, seed, pge_cfg, a.runs_root),
              lambda: PGERun.ensure(inst, samples, pge_cfg, a.runs_root,
                                    workers=a.workers, chunk=a.chunk))]
    for cfg in job["decoders"]:
        steps.append((cfg.decoder, DecodeRun.path_for(inst, seed, cfg, a.runs_root),
                      lambda cfg=cfg: DecodeRun.ensure(inst, samples, cfg, a.runs_root,
                                                       workers=a.workers, chunk=a.chunk)))
    for name, path, make in steps:
        missing = PGERun.missing_chunks(path, samples)
        if not missing:
            log(f"{inst.name}: {name} exists, skipped")
            continue
        if a.dry_run:
            log(f"{inst.name}: {name} pending -> {path.name} chunks {missing}")
            continue
        t = time.perf_counter()
        try:
            make()
            log(f"{inst.name}: {name} done ({time.perf_counter() - t:.0f} s, chunks {missing})")
        except Exception:
            log(f"{inst.name}: {name} FAILED ({time.perf_counter() - t:.0f} s)\n"
                f"{traceback.format_exc()}")
            ok = False
    return ok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest", type=pathlib.Path)
    ap.add_argument("--only", help="run only jobs whose protocol or args contain this text")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true", help="list the steps, run nothing")
    ap.add_argument("--backend", help="override the manifest's PGE backend (e.g. cpp)")
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    a = ap.parse_args(argv)

    manifest = json.loads(a.manifest.read_text())
    if a.backend:
        manifest["pge"]["backend"] = a.backend
    pge_cfg = PGEConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                           for k, v in manifest["pge"].items()})
    pge_cfg.check()
    jobs = expand(manifest)
    if a.only:
        jobs = [j for j in jobs if a.only in j["protocol"] or a.only in " ".join(j["args"])]
    log = Log(a.runs_root / "campaigns" / f"{manifest['name']}.log")
    log(f"campaign {manifest['name']}: {len(jobs)} jobs, seed {manifest['seed']}, "
        f"PGE {pge_cfg.run_name('')[:-2]}, workers {a.workers}"
        + (", dry run" if a.dry_run else ""))
    failed = [j for j in jobs if not run_job(j, pge_cfg, int(manifest["seed"]), a, log)]
    log(f"campaign {manifest['name']}: {len(jobs) - len(failed)}/{len(jobs)} jobs complete"
        + (", failed: " + "; ".join(" ".join(j["args"]) for j in failed) if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
