#!/usr/bin/env python
"""Acceptance-threshold sweep of stored gaps against stored decoder errors,
after a mask: how much is accepted, and the logical error rate on it.

    acceptance_sweep.py <instance> --seed 7 --shots 20000 --decode <decode run>
        [--pge <pge run>] [--tier2 <decode run>] [--mask NAME]
        [--thresholds t,t,... | --max-thresholds 200]
        [--tier2-thresholds t,t,... | --tier2-max-thresholds 50]
        [--runs-root DIR] [--result-root DIR] [--force]

Run names resolve under runs/<protocol>/<instance>/{pge,decode}/ (a unique prefix
is enough); every run is read as its first --shots shots.  The inputs select the case:
  --pge alone      PGE is the gap, after the protocol's mask (A) or mask none (B);
                   "references" holds the mask-only points
  --tier2 alone    the decoder's own gap swept alone (reference curve for A)
  --pge + --tier2  PGE first, the decoder's gap on the shots PGE passes (C):
                   a grid over (PGE threshold, tier-2 threshold)
A tier-2 run must declare soft_is_gap; soft_higher_is_better sets its accept rule
(">=" / "<=") and its thresholds are reported in the decoder's own units.
PGE accepts gap >= threshold; the score is the final gap (= min over rounds) and
the termination round the first round below the threshold (else the last).
Thresholds default to every distinct finite score plus the two extremes,
quantile-subsampled above --max-thresholds; --thresholds gives an explicit list.
Rows: block_shots, block_cells (shots x observables, one verdict per shot),
per_obs_cells (each observable on its own gap, when stored); raw counts kept.

Writes result/<protocol>/<name>/sweep/<sample key>/<file>.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lib import paths                                   # noqa: E402
from lib.instance import Instance                       # noqa: E402
from lib.samples import Samples                         # noqa: E402
from lib.pge_runner import PGERun                       # noqa: E402
from lib.decoders import DecodeRun                      # noqa: E402

INF = float("inf")


# ---------------------------------------------------------------- resolution
def resolve_run(folder: pathlib.Path, name: str, key: str) -> pathlib.Path:
    """<folder>/<name> if it exists, else the unique run there whose name
    starts with <name> and ends with the stream key (s<seed>)."""
    if (folder / name).is_dir():
        return folder / name
    hits = sorted(d for d in folder.iterdir()
                  if d.is_dir() and d.name.startswith(name) and d.name.endswith("__" + key))
    if len(hits) != 1:
        raise FileNotFoundError(f"{name!r} matches {len(hits)} runs in {folder}: "
                                f"{[d.name for d in hits]}")
    return hits[0]


def strip_key(run_name: str, key: str) -> str:
    return run_name[:-len(key) - 2] if run_name.endswith("__" + key) else run_name


# ---------------------------------------------------------------- arithmetic
def thresholds_for(score: np.ndarray, max_n: int) -> np.ndarray:
    """-inf, the distinct finite values (at most max_n, by quantile), +inf, on
    the internal scale (higher = better)."""
    finite = np.unique(score[np.isfinite(score)])
    if len(finite) > max_n:
        finite = np.unique(np.quantile(finite, np.linspace(0, 1, max_n), method="nearest"))
    return np.concatenate(([-INF], finite, [INF])).astype(np.float64)


def sweep(score: np.ndarray, error: np.ndarray, thresholds: np.ndarray,
          n_candidates: int, n_all: int, sign: float = 1.0) -> list[dict]:
    """One row per threshold over 1-D units (shots or cells): accepted count, errors
    among accepted, fractions.  score / thresholds on the internal scale (accept when
    score >= t); the reported threshold is sign * t (the gap's own units)."""
    if np.isnan(score).any():
        raise ValueError("score has NaN among the candidate units")
    order = np.argsort(-score, kind="stable")
    neg = -score[order]                                   # ascending
    cum_err = np.cumsum(error[order].astype(np.int64))
    rows = []
    for t in thresholds:
        k = int(np.searchsorted(neg, -t, side="right"))   # count of score >= t
        errors = int(cum_err[k - 1]) if k else 0
        rows.append({"threshold": float(sign * t), "accepted": k,
                     "accepted_of_candidates": k / n_candidates if n_candidates else 0.0,
                     "accepted_of_all": k / n_all if n_all else 0.0,
                     "errors": errors, "ler": errors / k if k else None})
    return rows


def first_crossing(traj: np.ndarray, t: float) -> np.ndarray:
    """Per shot: first round index with traj < t, else the last round."""
    below = traj < t
    first = below.argmax(axis=1)
    first[~below.any(axis=1)] = traj.shape[1] - 1
    return first


def add_termination(rows: list[dict], traj: np.ndarray) -> None:
    """Termination histogram per row; traj (shots, rounds) for the block rule,
    (shots, rounds, n_obs) for per observable (stop when every observable crossed)."""
    n_rounds = traj.shape[1]
    for row in rows:
        if traj.ndim == 2:
            term = first_crossing(traj, row["threshold"])
        else:
            term = np.stack([first_crossing(traj[:, :, l], row["threshold"])
                             for l in range(traj.shape[2])], axis=1).max(axis=1)
        row["term_round_counts"] = np.bincount(term, minlength=n_rounds).tolist()
        row["mean_term_round"] = float(term.mean()) if len(term) else None


def point(keep: np.ndarray, error: np.ndarray) -> dict:
    """Shot- and cell-level numbers for one fixed accept set (a mask alone)."""
    shots, n_obs = error.shape
    k = int(keep.sum())
    es, ec = int(error[keep].any(axis=1).sum()), int(error[keep].sum())
    return {"accepted": k, "accepted_of_all": k / shots,
            "errors_shots": es, "ler_shots": es / k if k else None,
            "errors_cells": ec, "ler_cells": ec / (k * n_obs) if k else None}


def gap_column(run: DecodeRun) -> tuple[np.ndarray, float]:
    """The run's soft column and its orientation sign (+1 higher = better,
    -1 lower = better); refuses a soft value that is not declared a gap."""
    if not run.config.get("soft_is_gap", False):
        raise ValueError(f"{run.dir.name}: soft {run.config.get('soft_name')!r} is not a gap "
                         f"(decoder does not declare soft_is_gap)")
    sign = 1.0 if run.config.get("soft_higher_is_better", True) else -1.0
    return run.soft.astype(np.float64), sign


def parse_thresholds(values, sign: float) -> np.ndarray | None:
    """Explicit thresholds given in the gap's own units -> internal scale."""
    return None if values is None else sign * np.asarray(values, dtype=np.float64)


def _reject(ps, samples: Samples, name: str) -> np.ndarray:
    """Per-shot reject flags of a mask; an empty mask reads no detector data."""
    if len(ps.mask(name)) == 0:
        return np.zeros(samples.shots, dtype=bool)
    return ps.reject_flags(samples.dets, name)


# ---------------------------------------------------------------- the sweep
def run_sweep(inst: Instance, samples: Samples, decode: DecodeRun, pge: PGERun | None,
              tier2: DecodeRun | None, mask: str,
              thresholds=None, max_thresholds: int = 200,
              tier2_thresholds=None, tier2_max_thresholds: int = 50) -> dict:
    if pge is None and tier2 is None:
        raise ValueError("give --pge, --tier2 or both")
    error = decode.error                                  # (shots, n_obs) bool
    shots, n_obs = error.shape
    ps = inst.postselect
    for run in (decode, pge, tier2):
        if run is not None and not run.on(samples):
            raise ValueError(f"{run.dir.name} ({run.shots} shots of stream s{run.seed}) "
                             f"is not on sample {samples.key}")

    # ---- candidates: shots the mask keeps; every one must have been decoded
    keep = ~_reject(ps, samples, mask)
    missing = int((keep & ~decode.decoded).sum())
    if missing:
        raise ValueError(f"mask {mask!r} keeps {missing} shots that {decode.dir.name} did not "
                         f"decode; use a decode run with mask 'none' or --decode-all")
    n_cand = int(keep.sum())
    err_any = error[keep].any(axis=1)

    # ---- reference points: every mask whose kept shots were all decoded
    references = {}
    for name in ["none"] + [m for m in ps.mask_names if m != "none"]:
        k = ~_reject(ps, samples, name)
        if decode.decoded[k].all():
            references[name] = point(k, error)

    # ---- tier-1 score (internal scale: higher = better)
    traj = po = per_obs = soft = None
    sign1 = sign2 = 1.0
    if pge is not None:
        traj = pge.gap_trajectory.astype(np.float64)              # (shots, rounds)
        block = traj[:, -1]                                        # == min over rounds
        po = pge.gap_per_obs_trajectory
        if po is not None:
            po = po.astype(np.float64)
            per_obs = po[:, -1, :]                                 # (shots, n_obs)
        score_run = strip_key(pge.dir.name, f"s{samples.seed}")
        if tier2 is not None:
            soft, sign2 = gap_column(tier2)
            soft = sign2 * soft
    else:
        block, sign1 = gap_column(tier2)
        block = sign1 * block
        score_run = "gap_" + strip_key(tier2.dir.name, f"s{samples.seed}")
    n_rounds = None if traj is None else traj.shape[1]

    # ---- thresholds over the finest unit available
    cells_score = np.repeat(block[keep], n_obs) if per_obs is None else per_obs[keep].ravel()
    thr = parse_thresholds(thresholds, sign1)
    if thr is None:
        thr = thresholds_for(cells_score, max_thresholds)

    # ---- rows
    block_shots = sweep(block[keep], err_any, thr, n_cand, shots, sign1)
    block_cells = sweep(np.repeat(block[keep], n_obs), error[keep].ravel(), thr,
                        n_cand * n_obs, shots * n_obs, sign1)
    per_obs_cells = (None if per_obs is None else
                     sweep(per_obs[keep].ravel(), error[keep].ravel(), thr,
                           n_cand * n_obs, shots * n_obs, sign1))
    if traj is not None:
        add_termination(block_shots, traj[keep])
        if po is not None:
            add_termination(per_obs_cells, po[keep])

    # ---- tier-2 grid (C): PGE threshold x decoder-gap threshold, shot level
    grid = None
    if soft is not None:
        s2 = soft[keep]
        if np.isnan(s2).any():
            raise ValueError(f"{tier2.dir.name}: gap is NaN on a kept shot")
        thr2 = parse_thresholds(tier2_thresholds, sign2)
        if thr2 is None:
            thr2 = thresholds_for(s2, tier2_max_thresholds)
        b = block[keep]
        # tier-1 thresholds of the grid: explicit list, else at most tier2_max_thresholds
        thr1 = thr if thresholds is not None else thresholds_for(b, tier2_max_thresholds)
        cells = []
        for t1 in thr1:
            passed = b >= t1
            rows = sweep(s2[passed], err_any[passed], thr2, n_cand, shots, sign2)
            cells.append({"threshold": float(sign1 * t1), "early_rejected": int((~passed).sum()),
                          "accepted": [r["accepted"] for r in rows],
                          "errors": [r["errors"] for r in rows],
                          "ler": [r["ler"] for r in rows]})
        grid = {"run": strip_key(tier2.dir.name, f"s{samples.seed}"),
                "soft_name": tier2.config.get("soft_name"),
                "accept_rule": ">=" if sign2 > 0 else "<=",
                "thresholds": (sign2 * thr2).tolist(), "grid": cells}

    return {
        "instance": inst.label, "sample": samples.key, "mask": mask,
        "decode_run": strip_key(decode.dir.name, f"s{samples.seed}"),
        "pge_run": None if pge is None else strip_key(pge.dir.name, f"s{samples.seed}"),
        "score_run": score_run, "accept_rule": ">=" if sign1 > 0 else "<=",
        "n_rounds": n_rounds,
        "shots": shots, "n_observables": n_obs, "n_candidates": n_cand,
        "references": references, "thresholds": (sign1 * thr).tolist(),
        "block_shots": block_shots, "block_cells": block_cells,
        "per_obs_cells": per_obs_cells, "tier2": grid,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def result_path(inst: Instance, out: dict, result_root=paths.RESULT) -> pathlib.Path:
    name = f"{out['score_run']}__on__{out['decode_run']}__mask{out['mask']}"
    if out["tier2"] is not None:
        name += f"__tier2_{out['tier2']['run']}"
    return (pathlib.Path(result_root) / inst.protocol / inst.name / "sweep" / out["sample"]
            / (name + ".json"))


def print_summary(out: dict, max_rows: int = 12) -> None:
    print(f"{out['instance']} {out['sample']}: {out['score_run']} on {out['decode_run']}, "
          f"mask {out['mask']!r}, {out['n_candidates']}/{out['shots']} candidates, "
          f"{out['n_observables']} obs, accept when score {out['accept_rule']} threshold")
    for name, p in out["references"].items():
        print(f"  mask {name:<15} keep {p['accepted_of_all']:.4f}  LER {p['ler_shots']}")
    rows, per = out["block_shots"], out["per_obs_cells"]
    idx = np.unique(np.linspace(0, len(rows) - 1, min(max_rows, len(rows))).astype(int))
    print("  threshold  keep(all)  LER(block)  mean_term" +
          ("   keep(cells)  LER(per_obs)" if per else ""))
    for i in idx:
        b = rows[i]
        ler = "-" if b["ler"] is None else f"{b['ler']:.5f}"
        mt = "-" if b.get("mean_term_round") is None else f"{b['mean_term_round']:.2f}"
        line = f"  {b['threshold']:>9.4g}  {b['accepted_of_all']:.4f}     {ler:<8}  {mt:>6}"
        if per:
            c = per[i]
            cl = "-" if c["ler"] is None else f"{c['ler']:.5f}"
            line += f"     {c['accepted_of_all']:.4f}       {cl}"
        print(line)
    if out["tier2"]:
        g = out["tier2"]
        print(f"  tier 2: {g['run']} ({g['soft_name']}, accept {g['accept_rule']}), "
              f"{len(g['thresholds'])} thresholds x {len(g['grid'])} PGE thresholds; "
              f"at the PGE threshold {g['grid'][-1]['threshold']:g}: "
              f"{g['grid'][-1]['early_rejected']} rejected before decoding")


def parse_list(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.split(",")], dtype=np.float64)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instance")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--decode", required=True, help="decode run (errors); name or unique prefix")
    ap.add_argument("--pge", help="PGE run (tier-1 gap); name or unique prefix")
    ap.add_argument("--tier2", help="decode run whose soft column is a gap (tier 2, or alone)")
    ap.add_argument("--mask", help="mask applied first (default: the decode run's)")
    ap.add_argument("--thresholds", type=parse_list,
                    help="explicit list in the gap's own units, comma separated")
    ap.add_argument("--max-thresholds", type=int, default=200)
    ap.add_argument("--tier2-thresholds", type=parse_list)
    ap.add_argument("--tier2-max-thresholds", type=int, default=50)
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--result-root", type=pathlib.Path, default=paths.RESULT)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    inst = Instance.load(a.instance, a.data_root)
    samples = Samples.open(inst, a.seed, a.shots, a.runs_root)
    stream = f"s{a.seed}"
    base = a.runs_root / inst.protocol / inst.name
    decode = DecodeRun(resolve_run(base / "decode", a.decode, stream), a.shots)
    pge = None if a.pge is None else PGERun(resolve_run(base / "pge", a.pge, stream), a.shots)
    tier2 = None if a.tier2 is None else DecodeRun(resolve_run(base / "decode", a.tier2, stream), a.shots)
    mask = a.mask if a.mask is not None else decode.config["mask"]
    out = run_sweep(inst, samples, decode, pge, tier2, mask, a.thresholds, a.max_thresholds,
                    a.tier2_thresholds, a.tier2_max_thresholds)
    path = result_path(inst, out, a.result_root)
    if path.exists() and not a.force:
        raise FileExistsError(f"{path} exists (use --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print_summary(out)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
