#!/usr/bin/env python
"""Paper figure: how many logical observables PGE flags in a shot (per-observable gap).

    plot_per_obs.py [--runs-root RUNS] [--out result/figures/per_obs] [--pge-backend B]
    plot_per_obs.py --from-csv [--out DIR]    redraw the figure from distribution.csv in DIR

Writes (paper_style.py sizes, PNG preview beside the PDF):
    per_obs_flags.pdf   three panels (BB 72 / 90 / 144, p 0.001): fraction of flagged shots
                        vs number of distinct observables flagged, bars for eta 1, 5, 20
    distribution.csv    every bar (shots with exactly j flagged, fraction of flagged shots)
    table.csv           per (code, eta): counts, mean / median flagged, fractions, run, checks
An observable is flagged when its per-observable prior-weight gap is finite in any round;
distributions are conditioned on >= 1 flagged, normalised per (code, eta).  Per-shot
checks (the script stops on failure): any observable flagged == block gap finite; the
last-round flagged set == the any-round set.  Data: the standard PGE runs on stream s1,
largest common prefix of the three eta runs, read one chunk at a time.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from lib import paths                                     # noqa: E402
from lib.chunked import ChunkedRun                        # noqa: E402
import paper_style as ps                                  # noqa: E402
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.patches import Patch                      # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator  # noqa: E402

FAMILY = "bb_code_memory"
CODES = [("bb_n72d6r6p0.001", "BB [[72,12,6]]"), ("bb_n90d10r10p0.001", "BB [[90,8,10]]"),
         ("bb_n144d12r12p0.001", "BB [[144,12,12]]")]
ETAS = [1, 5, 20]
ETA_COLOR = {1: ps.ETA_COLORS[0], 5: ps.ETA_COLORS[2], 20: ps.ETA_COLORS[4]}
STREAM = "s1"
BACKEND = "python_sync_hardware"     # run-name prefix; --pge-backend cpp for the C++ core's runs
RUN = "{backend}__prior_weight_min__ogs{eta}_bps4__float__" + STREAM


def run_name(eta: int, backend: str = BACKEND) -> str:
    return RUN.format(backend=backend, eta=eta)


# ---- counting ---------------------------------------------------------------------------
def count_flags(per_obs: np.ndarray, block: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Trajectories -> (flagged observables per shot, shots failing check 1, failing check 2)."""
    fin = np.isfinite(per_obs).any(axis=1)
    bad_block = int((fin.any(axis=1) != np.isfinite(block).any(axis=1)).sum())
    bad_last = int((fin != np.isfinite(per_obs[:, -1, :])).any(axis=1).sum())
    return fin.sum(axis=1), bad_block, bad_last


def histogram(run: ChunkedRun) -> tuple[np.ndarray, int, int]:
    """Histogram over 0..n_obs of flagged observables per shot, chunk by chunk, plus check failures."""
    k_obs = int(run.config["n_observables"])
    hist = np.zeros(k_obs + 1, np.int64)
    bad_block = bad_last = 0
    for k, lo, hi in run.chunks():
        with np.load(run.chunk_path(k)) as z:
            per_obs = z["gap_per_obs_trajectory"][: hi - lo]
            block = z["gap_trajectory"][: hi - lo]
        assert per_obs.shape[2] == k_obs, (run.dir, per_obs.shape)
        n, b, l = count_flags(per_obs, block)
        hist += np.bincount(n, minlength=k_obs + 1)
        bad_block, bad_last = bad_block + b, bad_last + l
        del per_obs, block
    return hist, bad_block, bad_last


def summary(hist: np.ndarray) -> dict:
    """Table columns from a 0..n_obs histogram of flagged observables per shot."""
    k_obs = len(hist) - 1
    n, m = int(hist.sum()), int(hist[1:].sum())
    x = np.repeat(np.arange(1, k_obs + 1), hist[1:])
    return dict(n_observables=k_obs, shots=n, flagged_shots=m, flagged_fraction=m / n,
                mean_flagged=x.mean(), median_flagged=float(np.median(x)),
                fewer_than_all_fraction=float((x < k_obs).mean()),
                exactly_one_fraction=float((x == 1).mean()),
                all_flagged_fraction=float((x == k_obs).mean()))


def common_view(runs_root: pathlib.Path, cell: str, etas=ETAS,
                backend: str = BACKEND) -> dict[int, ChunkedRun]:
    """The eta runs of one cell, all viewed as the largest stream prefix every one holds."""
    dirs = {e: runs_root / FAMILY / cell / "pge" / run_name(e, backend) for e in etas}
    for e, d in dirs.items():
        if not (d / "config.json").exists():
            raise FileNotFoundError(f"no PGE run {d}")
    n = min(ChunkedRun(d).available for d in dirs.values())
    runs = {e: ChunkedRun(d, n) for e, d in dirs.items()}
    for e, r in runs.items():
        assert r.config.get("per_obs"), f"{r.dir}: no per-observable gap"
    assert len({(r.seed, r.chunk_shots) for r in runs.values()}) == 1, cell
    return runs


def tables(runs_root: pathlib.Path, backend: str = BACKEND) -> tuple[pd.DataFrame, pd.DataFrame]:
    table, dist = [], []
    for cell, code in CODES:
        for eta, run in common_view(runs_root, cell, backend=backend).items():
            hist, bad_block, bad_last = histogram(run)
            if bad_block or bad_last:
                raise RuntimeError(f"{run.dir}: check failed on {bad_block} (block) / "
                                   f"{bad_last} (last round) shots")
            s = summary(hist)
            table.append(dict(code=code, cell=cell, eta=eta, **s, run=run.dir.name,
                              view=f"{STREAM}_n{run.shots}", mismatch_block=bad_block,
                              mismatch_last_round=bad_last))
            for j, c in enumerate(hist):
                dist.append(dict(code=code, cell=cell, eta=eta, n_observables=s["n_observables"],
                                 n_flagged=j, shots=int(c),
                                 fraction_of_flagged=c / s["flagged_shots"] if j else np.nan))
            print(f"{code} eta {eta}: {s['shots']} shots, {s['flagged_fraction']:.4f} flagged, "
                  f"mean {s['mean_flagged']:.2f}", flush=True)
    return pd.DataFrame(table), pd.DataFrame(dist)


def read_distribution(out: pathlib.Path) -> pd.DataFrame:
    """distribution.csv back as the frame `figure` takes (every code x eta, NaN only at 0 flagged)."""
    dist = pd.read_csv(out / "distribution.csv")
    need = {"code", "cell", "eta", "n_observables", "n_flagged", "shots", "fraction_of_flagged"}
    if missing := need - set(dist.columns):
        raise ValueError(f"{out / 'distribution.csv'}: missing columns {sorted(missing)}")
    f = pd.to_numeric(dist.fraction_of_flagged)
    if f.isna().tolist() != (dist.n_flagged == 0).tolist():
        raise ValueError(f"{out / 'distribution.csv'}: fraction_of_flagged must be NaN exactly at n_flagged 0")
    have = set(zip(dist.cell, dist.eta))
    if missing := {(c, e) for c, _ in CODES for e in ETAS} - have:
        raise ValueError(f"{out / 'distribution.csv'}: missing (cell, eta) {sorted(missing)}")
    return dist.assign(fraction_of_flagged=f)


# ---- figure -----------------------------------------------------------------------------
def figure(dist: pd.DataFrame, out: pathlib.Path) -> pathlib.Path:
    d = dist[dist.n_flagged > 0]
    ymax = np.ceil(d.fraction_of_flagged.max() * 10 + 0.3) / 10
    widths = [int(dist[dist.cell == c].n_observables.iloc[0]) for c, _ in CODES]
    fig = plt.figure(figsize=(ps.COLUMN_WIDTH, 1.4))
    gs = fig.add_gridspec(1, len(CODES), width_ratios=widths, left=0.105, right=0.99,
                          bottom=0.221, top=0.906, wspace=0.07)
    bw = 0.27
    for i, ((cell, code), k) in enumerate(zip(CODES, widths)):
        ax = fig.add_subplot(gs[i])
        for j, eta in enumerate(ETAS):
            h = d[(d.cell == cell) & (d.eta == eta)]
            ax.bar(h.n_flagged + (j - 1) * bw, h.fraction_of_flagged, width=bw * 0.92,
                   color=ETA_COLOR[eta], edgecolor=ps.INK_SECONDARY, linewidth=0.25, zorder=3)
        ax.set_xlim(0.45, k + 0.55)
        ax.xaxis.set_major_locator(FixedLocator([1] + list(range(4, k + 1, 4))))
        ax.xaxis.set_minor_locator(FixedLocator(range(1, k + 1)))
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", which="minor", color=ps.GRID, lw=0.35)
        ax.tick_params(labelsize=5.8, length=2.2, pad=1.5)
        ax.tick_params(axis="x", which="minor", length=1.2)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Fraction of flagged shots", fontsize=6.5, labelpad=1)
        ax.set_title(code, fontsize=6.5, pad=2)
        if i == 1:
            ax.set_xlabel("Logical observables flagged in the shot", fontsize=6.5, labelpad=2)
        handles = [Patch(facecolor=ETA_COLOR[e], edgecolor=ps.INK_SECONDARY, linewidth=0.25)
                   for e in ETAS]
        ps.boxed_legend(ax, handles, [fr"$\eta{{=}}{e}$" for e in ETAS], loc="upper left",
                        fontsize=5.4, handlelength=1.0, handleheight=0.7, handletextpad=0.4,
                        labelspacing=0.25, borderpad=0.3, borderaxespad=0.4, framealpha=0.7)
    return ps.save(fig, out / "per_obs_flags")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "figures" / "per_obs")
    ap.add_argument("--pge-backend", default=BACKEND, help=f"PGE run-name prefix (default {BACKEND})")
    ap.add_argument("--from-csv", action="store_true",
                    help="redraw from distribution.csv in --out (no runs/ access, no tables written)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.from_csv:
        print(figure(read_distribution(a.out), a.out))
        return
    table, dist = tables(a.runs_root, a.pge_backend)
    table.to_csv(a.out / "table.csv", index=False)
    dist.to_csv(a.out / "distribution.csv", index=False)
    print(figure(dist, a.out))


if __name__ == "__main__":
    main()
