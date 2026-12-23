#!/usr/bin/env python
"""Acceptance sweeps for every cell of a campaign and every over-grow value.

    batch_sweep.py <manifest.json> --ogs 1,2,3,5,8,10,15,20 [--workers 24] [--only <text>]
        [--all-shots] [--dry-run] [--force] [--data-root DATA] [--runs-root RUNS]

Layer 1 of the analysis: one `acceptance_sweep.run_sweep` JSON per (cell, analysis,
over-grow) under <runs-root>/<protocol>/<cell>/sweep/<sample key>/<analysis>[__ogs<k>].json.
Sample key s<seed>_n<shots> = the manifest's shots, or with --all-shots the largest
prefix held by the sample and every run of the cell.  Analyses per decode run:
    A_<decoder>__mask<m>     PGE on that decoder's verdicts under its mask (case A)
    B_<decoder>__masknone    mask none, on an instance that has masks (case B; the
                             same run also gives A under the strictest mask)
    ref_<decoder>__mask<m>   the decoder's own gap swept alone (soft_is_gap only)
    C_<decoder>__mask<m>     PGE tier 1 then the decoder's gap tier 2 (soft_is_gap only)
Existing files are skipped (--force redoes them); a missing PGE run is logged and
skipped.  Log: <runs-root>/campaigns/<manifest name>_sweep.log (appended).
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing import Pool

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "generate"))
from lib import paths                                    # noqa: E402
from lib.instance import Instance                        # noqa: E402
from lib.samples import Samples, sample_key              # noqa: E402
from lib.pge_runner import PGEConfig, PGERun             # noqa: E402
from lib.decoders import DecodeRun                       # noqa: E402
from acceptance_sweep import run_sweep                   # noqa: E402
import campaign                                          # noqa: E402


@dataclass(frozen=True)
class Job:
    instance: str          # "<protocol>/<name>"
    key: str               # sample key
    label: str             # analysis name (file stem without the ogs suffix)
    decode: str            # decode run folder name
    mask: str
    pge: str | None        # PGE run folder name (None for the gap-alone reference)
    tier2: str | None      # decode run folder name whose soft column is the tier-2 gap
    ogs: int | None

    @property
    def stem(self) -> str:
        return self.label if self.ogs is None else f"{self.label}__ogs{self.ogs}"


def strictest_mask(inst: Instance) -> str | None:
    """The mask with the most detectors, or None when the instance has no masks."""
    ps = inst.postselect
    names = [m for m in ps.mask_names if m != "none"]
    return max(names, key=lambda m: len(ps.mask(m))) if names else None


def plan(inst: Instance, seed: int, shots: int, decoders: list, pge_runs: dict[int, pathlib.Path],
         runs_root: pathlib.Path) -> list[Job]:
    """Every analysis of one cell, for every over-grow value whose PGE run exists."""
    base = runs_root / inst.protocol / inst.name
    key = sample_key(seed, shots)
    strict = strictest_mask(inst)
    jobs = []
    for cfg in decoders:
        run_dir = base / "decode" / cfg.run_name(inst, f"s{seed}")
        if not run_dir.is_dir() or DecodeRun(run_dir).available < shots:
            continue
        run = DecodeRun(run_dir, 0)        # config only
        run_mask = run.config["mask"]
        is_gap = bool(run.config.get("soft_is_gap"))
        cases = [("A", run_mask)]
        if strict is not None and run_mask == "none":
            cases = [("B", "none"), ("A", strict)]
        for case, mask in cases:
            tag = f"{cfg.decoder}__mask{mask}"
            if is_gap and case == "A":
                jobs.append(Job(inst.label, key, f"ref_{tag}", run.dir.name, mask, None, run.dir.name, None))
            for ogs, pge_dir in sorted(pge_runs.items()):
                jobs.append(Job(inst.label, key, f"{case}_{tag}", run.dir.name, mask,
                                pge_dir.name, None, ogs))
                if is_gap and case == "A":
                    jobs.append(Job(inst.label, key, f"C_{tag}", run.dir.name, mask,
                                    pge_dir.name, run.dir.name, ogs))
    return jobs


def out_path(job: Job, runs_root: pathlib.Path) -> pathlib.Path:
    proto, name = job.instance.split("/")
    return runs_root / proto / name / "sweep" / job.key / (job.stem + ".json")


def run_one(args) -> str:
    job, runs_root, data_root = args
    t0 = time.perf_counter()
    try:
        inst = Instance.load(job.instance, data_root)
        seed, shots = (int(x) for x in job.key[1:].split("_n"))
        samples = Samples.open(inst, seed, shots, runs_root)
        base = runs_root / inst.protocol / inst.name
        decode = DecodeRun(base / "decode" / job.decode, shots)
        pge = None if job.pge is None else PGERun(base / "pge" / job.pge, shots)
        tier2 = None if job.tier2 is None else DecodeRun(base / "decode" / job.tier2, shots)
        out = run_sweep(inst, samples, decode, pge, tier2, job.mask)
        path = out_path(job, runs_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return f"{job.instance} {job.stem}: done ({time.perf_counter() - t0:.0f} s)"
    except Exception:
        return f"{job.instance} {job.stem}: FAILED\n{traceback.format_exc()}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest", type=pathlib.Path)
    ap.add_argument("--ogs", required=True, help="over-grow values, comma separated")
    ap.add_argument("--only", help="only cells whose protocol or args contain this text")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--all-shots", action="store_true",
                    help="per cell, every shot the sample and all its runs hold, not the manifest's")
    ap.add_argument("--dry-run", action="store_true", help="list the sweeps, run nothing")
    ap.add_argument("--force", action="store_true", help="redo sweeps whose file exists")
    ap.add_argument("--backend", help="override the manifest's PGE backend (e.g. cpp)")
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    a = ap.parse_args(argv)

    manifest = json.loads(a.manifest.read_text())
    if a.backend:
        manifest["pge"]["backend"] = a.backend
    seed = int(manifest["seed"])
    ogs_list = [int(x) for x in a.ogs.split(",")]
    base_cfg = {k: (tuple(v) if isinstance(v, list) else v) for k, v in manifest["pge"].items()}
    cells = campaign.expand(manifest)
    if a.only:
        cells = [c for c in cells if a.only in c["protocol"] or a.only in " ".join(c["args"])]
    log = campaign.Log(a.runs_root / "campaigns" / f"{manifest['name']}_sweep.log")

    jobs, skipped = [], 0
    for c in cells:
        inst = campaign.find_instance(c["protocol"], c["args"], a.data_root)
        label = f"{c['protocol']} {' '.join(c['args'])}"
        if inst is None:
            log(f"{label}: no instance, skipped")
            continue
        base = a.runs_root / inst.protocol / inst.name
        pge_dirs = {k: base / "pge" / PGEConfig(**{**base_cfg, "over_grow_step": k}).run_name(f"s{seed}")
                    for k in ogs_list}
        shots = int(c["shots"])
        if a.all_shots:
            sdir = Samples.dir_for(inst, seed, a.runs_root)
            if not sdir.exists():
                log(f"{label}: no sample stream s{seed}, skipped")
                continue
            avail = [Samples(sdir).available]
            avail += [DecodeRun(d).available for cfg in c["decoders"]
                      if (d := base / "decode" / cfg.run_name(inst, f"s{seed}")).is_dir()]
            avail += [PGERun(d).available for d in pge_dirs.values() if d.is_dir()]
            shots = min(avail)
            log(f"{inst.name}: all shots -> {shots}")
        pge_runs = {}
        for k, d in pge_dirs.items():
            if not d.is_dir():
                log(f"{inst.name}: no PGE run for ogs {k}, skipped")
            elif PGERun(d).available < shots:
                log(f"{inst.name}: PGE run for ogs {k} holds fewer than {shots} shots, skipped")
            else:
                pge_runs[k] = d
        for job in plan(inst, seed, shots, c["decoders"], pge_runs, a.runs_root):
            if out_path(job, a.runs_root).exists() and not a.force:
                skipped += 1
            else:
                jobs.append(job)
    log(f"sweeps {manifest['name']}: {len(jobs)} to run, {skipped} exist, ogs {ogs_list}, "
        f"workers {a.workers}" + (", dry run" if a.dry_run else ""))
    if a.dry_run:
        for job in jobs:
            log(f"  pending {job.instance} {job.stem}")
        return
    failed = 0
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(run_one, [(j, a.runs_root, a.data_root) for j in jobs]):
            log(msg)
            failed += "FAILED" in msg
    log(f"sweeps {manifest['name']}: {len(jobs) - failed}/{len(jobs)} done, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
