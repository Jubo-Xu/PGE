"""Regression of the C++ core (``pge``) against the stored pge_jit PGE runs.

A stored run ``runs/<protocol>/<name>/pge/<config>__s<seed>/`` is replayed through
``pge.PGE`` on the same sample chunks and compared shot for shot: gap_trajectory and
gap_per_obs_trajectory (fixed point equal; float: C++ cast to float32 within rtol
1e-6, infinities equal), the verdict and the stats columns of ``CPP_COLUMNS``.

    pytest -q experiments/tests/test_cpp_core.py
        the quick guard: a few small runs, first 20000 shots; skipped when not on disk
    python experiments/tests/test_cpp_core.py [--only txt] [--shots N] [--slice N]
                                              [--threads T] [--csv F] [--list]
        the full regression over every stored run (~1 h at 32 threads); exit 1 on
        any mismatch or stuck shot
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
from lib import paths                      # noqa: E402
from lib.instance import Instance          # noqa: E402
from lib.pge_runner import CPP_COLUMNS, PGERun     # noqa: E402

pge = pytest.importorskip("pge")           # pip install -e algorithms/

FLOAT_RTOL = 1e-6

STATS = dict(CPP_COLUMNS)

# quick guard: (run folder relative to runs/, shots)
QUICK = [
    ("surface_code_memory/surface_d3r3p0.001/pge/python_sync_hardware__prior_weight_min__ogs15_bps4__float__s1", 20000),
    ("color_code_memory/color_d3r3p0.001/pge/python_sync_hardware__prior_weight_min__ogs5_bps4__q4.8.16__s1", 20000),
    ("bb_code_memory/bb_n72d6r6p0.001/pge/python_sync_hardware__prior_weight_min__ogs3_bps4__q4.8.16__s1", 20000),
    ("magic_state_cultivation/cultivation_d3d9p0.001/pge/python_sync_global_hardware__binary_min__ogs15_bps4__q4.8.16__s7", 2000),
]


def find_runs(runs_root: pathlib.Path, only: str | None = None) -> list[pathlib.Path]:
    runs = sorted(p.parent for p in runs_root.glob("*/*/pge/*/config.json"))
    if only:
        runs = [r for r in runs if only in str(r.relative_to(runs_root))]
    return runs


def estimator_for(run: PGERun, inst: Instance) -> "pge.PGE":
    cfg = run.config["pge"]
    quant = None if cfg["quant"] is None else tuple(int(x) for x in cfg["quant"])
    return pge.PGE(inst.dem(cfg["dem_name"]), over_grow_step=int(cfg["over_grow_step"]),
                   bits_per_step=int(cfg["bits_per_step"]), gap_type=cfg["gap_type"],
                   aggregate=cfg["aggregate"], normalize=bool(cfg["normalize"]), quant=quant,
                   cluster_weights="ones" if cfg.get("ones") else "real")


def gaps_equal(got: np.ndarray, exp: np.ndarray, exact: bool) -> tuple[np.ndarray, float]:
    """Per-shot mismatch flags and the largest relative difference of the finite values
    (``got`` C++ float64, ``exp`` stored float32; trailing axes flattened)."""
    got = got.reshape(len(got), -1)
    exp = exp.reshape(len(exp), -1).astype(np.float64)
    g32 = got.astype(np.float32).astype(np.float64)
    fin_g, fin_e = np.isfinite(g32), np.isfinite(exp)
    bad = (fin_g != fin_e) | (~fin_g & (g32 != exp))          # inf / -inf must agree
    both = fin_g & fin_e
    with np.errstate(invalid="ignore"):       # inf - inf where both are infinite
        diff = np.abs(g32 - exp)
        if exact:
            bad |= both & (diff != 0)
            rel = diff[both]
        else:
            denom = np.maximum(np.abs(exp), np.finfo(np.float32).tiny)
            rel = (diff / denom)[both]
            bad |= both & (diff > FLOAT_RTOL * denom)
    return bad.any(axis=1), float(rel.max()) if rel.size else 0.0


def check_run(run_dir: pathlib.Path, shots: int | None = None, slice_shots: int = 250_000,
              threads: int = 16) -> dict:
    """Replay one stored run and compare; returns the summary row."""
    run = PGERun(run_dir, shots)
    inst = Instance.load(run.config["instance"])
    est = estimator_for(run, inst)
    exact = run.config["pge"]["quant"] is not None
    samples_dir = run_dir.parents[1] / "samples" / run.config["sample"]
    per_obs = bool(run.config.get("per_obs"))
    n_bad = 0
    max_rel = 0.0
    bad_cols: dict[str, int] = {}
    cpp_seconds = 0.0
    stuck = 0
    for k, lo, hi in run.chunks():
        with np.load(samples_dir / f"chunk{k}.npz") as z:
            packed = z["dets"][:hi - lo]
        with np.load(run.chunk_path(k)) as z:
            stored = {name: z[name][:hi - lo] for name in z.files if name != "meta"}
        for s0 in range(0, hi - lo, slice_shots):
            s1 = min(s0 + slice_shots, hi - lo)
            t0 = time.perf_counter()
            res = est.decode_batch(packed[s0:s1], trajectory=True, per_obs=per_obs, stats=True,
                                   threads=threads)
            cpp_seconds += time.perf_counter() - t0
            stuck += int(res.stuck.sum())
            bad = np.zeros(s1 - s0, dtype=bool)

            def note(col, flags):
                nonlocal bad
                bad |= flags
                if flags.any():
                    bad_cols[col] = bad_cols.get(col, 0) + int(flags.sum())

            b, r = gaps_equal(res.trajectory, stored["gap_trajectory"][s0:s1], exact)
            note("gap_trajectory", b)
            max_rel = max(max_rel, r)
            if per_obs and "gap_per_obs_trajectory" in stored:
                b, r = gaps_equal(res.trajectory_per_obs, stored["gap_per_obs_trajectory"][s0:s1], exact)
                note("gap_per_obs_trajectory", b)
                max_rel = max(max_rel, r)
            for col, (kind, key) in STATS.items():
                if col not in stored:
                    continue
                got = (res.n_null_logical if kind == "result" else res.stats[key]).astype(np.float64)
                exp = stored[col][s0:s1].astype(np.float64)
                if col == "first_round_logical_error_anywhere":
                    exp = np.where(np.isnan(exp), -1.0, exp)
                note(col, got != exp)
            n_bad += int(bad.sum())
    workers = max(int(run.chunk_meta(0).get("workers", 1)), 1)
    return {
        "run": str(run_dir.relative_to(run_dir.parents[3])), "shots": run.shots,
        "chunks": len(run.chunks()), "exact": exact, "max_rel": max_rel, "bad_shots": n_bad,
        "bad_columns": bad_cols, "stuck": stuck,
        "stored_core_s": run.seconds * workers, "cpp_core_s": cpp_seconds * threads,
    }


# ---- the quick guard (pytest) ------------------------------------------------
@pytest.mark.parametrize("rel,shots", QUICK, ids=lambda x: x.split("/")[1] if isinstance(x, str) else str(x))
def test_cpp_core_matches_stored_run(rel, shots):
    run_dir = paths.RUNS / rel
    if not (run_dir / "config.json").exists():
        pytest.skip(f"stored run not on disk: {rel}")
    row = check_run(run_dir, shots, threads=4)
    assert row["stuck"] == 0
    assert row["bad_shots"] == 0, row


def test_gaps_equal_rules():
    inf = np.inf
    got = np.array([[1.0, inf], [2.0, -inf], [3.0, inf]])
    exp = np.array([[1.0, inf], [2.0, inf], [3.0 * (1 + 1e-7), inf]], dtype=np.float32)
    bad, rel = gaps_equal(got, exp, exact=False)
    assert bad.tolist() == [False, True, False] and rel < 1e-6
    bad, _ = gaps_equal(got, exp, exact=True)
    assert bad.tolist() == [False, True, True]


# ---- the full regression (command line) -------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--only", help="substring filter on the run path (protocol/name/pge/run)")
    ap.add_argument("--shots", type=int, help="first N shots of every run (default: all stored)")
    ap.add_argument("--slice", type=int, default=250_000, help="shots per C++ call (memory bound)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--csv", type=pathlib.Path, help="write the table here")
    ap.add_argument("--list", action="store_true", help="list the runs and exit")
    args = ap.parse_args(argv)

    runs = find_runs(args.runs_root, args.only)
    if args.list:
        for r in runs:
            print(r.relative_to(args.runs_root))
        print(f"{len(runs)} runs")
        return 0
    rows = []
    failed = 0
    t_start = time.perf_counter()
    for i, run_dir in enumerate(runs, 1):
        try:
            row = check_run(run_dir, args.shots, args.slice, args.threads)
        except Exception as e:
            row = {"run": str(run_dir.relative_to(args.runs_root)), "error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        if "error" in row:
            failed += 1
            print(f"[{i}/{len(runs)}] {row['run']}: ERROR {row['error']}", flush=True)
            continue
        ok = row["bad_shots"] == 0 and row["stuck"] == 0
        failed += not ok
        speed = row["stored_core_s"] / row["cpp_core_s"] if row["cpp_core_s"] > 0 else float("nan")
        prec = "exact" if row["exact"] else f"max rel {row['max_rel']:.1e}"
        cols = " " + json.dumps(row["bad_columns"]) if row["bad_columns"] else ""
        stuck = f", stuck {row['stuck']}" if row["stuck"] else ""
        print(f"[{i}/{len(runs)}] {'ok  ' if ok else 'FAIL'} {row['run']}: {row['shots']} shots, {prec}, "
              f"bad {row['bad_shots']}{cols}{stuck}, core-s stored {row['stored_core_s']:.0f} "
              f"vs C++ {row['cpp_core_s']:.1f} ({speed:.0f}x)", flush=True)
    print(f"{len(runs) - failed}/{len(runs)} runs match; {time.perf_counter() - t_start:.0f} s")
    if args.csv:
        import csv
        keys = ["run", "shots", "chunks", "exact", "max_rel", "bad_shots", "bad_columns", "stuck",
                "stored_core_s", "cpp_core_s", "error"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in row.items()})
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
