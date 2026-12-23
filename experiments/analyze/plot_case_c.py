#!/usr/bin/env python
"""Paper figure for case C (PGE strict as tier 1 in front of an unchanged decoder gap).

    plot_case_c.py [--runs-root RUNS] [--data-root DATA] [--out result/figures/case_c] [--grid]
    plot_case_c.py --from-csv [--out DIR]    redraw the figure from panel_a.csv / panel_b.csv in DIR

Writes (paper_style.py sizes, PNG preview beside the PDF):
    case_c_combined.pdf   (a) cultivation 3/9 p 0.001: LER on accepted shots vs final
                          acceptance a, gap alone and PGE(eta) + gap, each PGE curve ending
                          at a = 1 - r; (b) LER(PGE + gap) / LER(gap alone) vs r / (1 - a)
    panel_a.csv, panel_b.csv   every plotted value with counts, tie ranges, source runs
    case_c_grid.csv       (--grid) every configuration x eta x GRID_TARGETS
Definitions: candidates = the shots the tier-2 decode run decodes; a = accepted /
candidates; r = fraction PGE rejects.  Both workflows accept k = round(a n) shots by one
shared ranking (gap score descending, ties by a fixed random key); rows carry the error
range of any other tie-break.  Per-shot arrays come from the runs named in the C_ sweeps.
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
import collect                                            # noqa: E402
from acceptance_sweep import gap_column                   # noqa: E402
import paper_style as ps                                  # noqa: E402
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

TIE_SEED = 0
FAMILY_FOLDER = {"surface": "surface_code_memory", "color": "color_code_memory",
                 "bb": "bb_code_memory", "cultivation": "magic_state_cultivation"}

# ---- panel (a)
EXAMPLE = "cultivation_d3d9r0p0.001"
ETAS_A = [1, 3, 5, 10, 15]
A_MIN, A_SPLIT = 0.50, 0.88      # line points every 0.01 below A_SPLIT, every 0.005 above
FEW_ERRORS = 10                  # hollow markers below this count

# ---- panel (b)
MIN_GAP_ERRORS = 20              # a point needs this many gap-alone errors (and > 0 PGE + gap)
TRAJECTORIES = [  # (cell, label); the family colour / marker come from paper_style
    ("surface_d5r5p0.002", r"Surface $d{=}5$, $p{=}0.002$"),
    ("cultivation_d3d9r0p0.001", r"Cultivation $d_\mathrm{cultiv}{=}3$, $d_\mathrm{escape}{=}9$"),
    ("bb_n72d6r6p0.001", r"BB [[72,12,6]]"),
]
ETAS_B = {1: "-", 3: (0, (3, 1.6))}                      # eta -> line style
SHARES = [round(x, 3) for x in np.arange(0.05, 0.9501, 0.05)] + [0.975]

# ---- --grid
GRID_TARGETS = [0.999, 0.998, 0.997, 0.995, 0.993, 0.99, 0.985, 0.98, 0.975, 0.97, 0.96,
                0.95, 0.94, 0.93, 0.92, 0.9, 0.88, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5]


# ================================================================ matching
def shared_order(score: np.ndarray, seed: int = TIE_SEED) -> np.ndarray:
    """Candidate indices by score descending, ties broken by a fixed random key."""
    key = np.random.default_rng(seed).random(len(score))
    return np.lexsort((key, -score))


def top_k(err_sorted: np.ndarray, score_sorted: np.ndarray, k: int) -> dict:
    """Accept the first k of a ranked list: errors, boundary score, tie range of the errors."""
    t = score_sorted[k - 1]
    lo = int(np.searchsorted(-score_sorted, -t, side="left"))
    hi = int(np.searchsorted(-score_sorted, -t, side="right"))
    e_out, e_tied, n_tied, pick = int(err_sorted[:lo].sum()), int(err_sorted[lo:hi].sum()), hi - lo, k - lo
    return {"errors": int(err_sorted[:k].sum()), "threshold_score": float(t), "tie_shots": n_tied,
            "errors_min": e_out + max(0, pick - (n_tied - e_tied)),
            "errors_max": e_out + min(pick, e_tied)}


class Matcher:
    """Gap alone vs PGE + gap at equal accepted count; err per candidate, score higher =
    more confident; one Matcher serves every eta (`passed` = PGE's verdict)."""

    def __init__(self, err: np.ndarray, score: np.ndarray, seed: int = TIE_SEED):
        self.n = len(err)
        self.order = shared_order(score, seed)
        self.err, self.score = err, score
        self.e_all, self.s_all = err[self.order], score[self.order]

    def workflow(self, passed: np.ndarray):
        o = self.order[passed[self.order]]
        return self.err[o], self.score[o]

    def point(self, k: int, pge=None) -> dict:
        """k accepted shots; `pge` = workflow(passed) or None for gap alone only."""
        g = top_k(self.e_all, self.s_all, k)
        row = {"accepted": k, "a": k / self.n, **{f"gap_{x}": v for x, v in g.items()}}
        if pge is not None:
            e_p, s_p = pge
            row["feasible"] = k <= len(e_p)
            if row["feasible"]:
                c = top_k(e_p, s_p, k)
                row.update({f"pge_gap_{x}": v for x, v in c.items()})
        return row


def finish(df: pd.DataFrame) -> pd.DataFrame:
    """LERs, ratio and its tie range from the counts."""
    df = df.copy()
    df["gap_ler"] = df.gap_errors / df.accepted
    if "pge_gap_errors" in df:
        df["pge_gap_ler"] = df.pge_gap_errors / df.accepted
        df["ler_ratio"] = df.pge_gap_errors / df.gap_errors.where(df.gap_errors > 0)
        df["ratio_tie_min"] = df.pge_gap_errors_min / df.gap_errors_max.where(df.gap_errors_max > 0)
        df["ratio_tie_max"] = df.pge_gap_errors_max / df.gap_errors_min.where(df.gap_errors_min > 0)
    return df


# ================================================================ data
def largest_view(runs_root: pathlib.Path, cell: str) -> pathlib.Path:
    fam = FAMILY_FOLDER[cell.split("_")[0]]
    views = [v for v in (runs_root / fam / cell / "sweep").glob("s*_n*")
             if any(f.name.startswith("C_") for f in v.glob("*.json"))]
    if not views:
        raise FileNotFoundError(f"no case C sweep for {cell} under {runs_root}")
    return max(views, key=lambda v: int(v.name.split("_n")[1]))


class CaseC:
    """One configuration's candidates, gap and PGE verdicts per eta (from its C_ sweeps)."""

    def __init__(self, view: pathlib.Path, data_root: pathlib.Path, runs_root: pathlib.Path):
        self.cell = collect.Cell(view, data_root, runs_root)
        stems = sorted(self.cell.stems("C"), key=lambda s: self.cell.sweeps[s][0]["ogs"])
        self.sweeps = {self.cell.sweeps[s][0]["ogs"]: self.cell.load(s) for s in stems}
        first = next(iter(self.sweeps.values()))
        self.decode_run = first["decode_run"]
        assert all(s["decode_run"] == self.decode_run for s in self.sweeps.values())
        decode = self.cell.decode_run(self.decode_run)
        self.cand = ~decode.reject
        err = decode.error.any(axis=1)[self.cand]
        soft, sign = gap_column(decode)
        self.sign = sign
        self.matcher = Matcher(err, (sign * soft[self.cand]).astype(np.float64))
        self.info = {**self.cell.id, "sample": self.cell.key, "decoder": first["tier2"]["run"].split("__")[0],
                     "mask": first["mask"], "soft_name": first["tier2"]["soft_name"],
                     "decode_run": self.decode_run, "n_candidates": self.matcher.n}

    @property
    def etas(self):
        return list(self.sweeps)

    def passed(self, eta: int) -> np.ndarray:
        run = self.sweeps[eta]["pge_run"]
        return np.isinf(self.cell.pge_run(run).final_gap.astype(np.float64)[self.cand])

    def rows(self, eta: int, targets, with_end: bool = True) -> pd.DataFrame:
        """Feasible target acceptances, plus the curve's end (every PGE-passed shot) when `with_end`."""
        m = self.matcher
        passed = self.passed(eta)
        pge = m.workflow(passed)
        npass = len(pge[0])
        r = 1 - npass / m.n
        ks = [(float(t), int(round(t * m.n))) for t in targets]
        if with_end:
            ks.append((npass / m.n, npass))
        out = []
        for t, k in ks:
            if 1 <= k <= npass:
                out.append({**self.info, "eta": eta, "pge_run": self.sweeps[eta]["pge_run"],
                            "pge_rejected": m.n - npass, "r": r, "target": t,
                            "curve_end": k == npass, **m.point(k, pge)})
        df = self._units(finish(pd.DataFrame(out).drop_duplicates("accepted")))
        df["budget_share"] = df.r / (1 - df.a)
        return df.sort_values("a").reset_index(drop=True)

    def _units(self, df):
        """boundary scores back in the gap's own units (the ranking uses sign * gap)"""
        for c in ("gap_threshold_score", "pge_gap_threshold_score"):
            if c in df:
                df[c] = self.sign * df[c]
        return df

    def gap_rows(self, targets) -> pd.DataFrame:
        m = self.matcher
        out = [{**self.info, "target": float(t), **m.point(int(round(t * m.n)))} for t in targets]
        return self._units(finish(pd.DataFrame(out))).sort_values("a").reset_index(drop=True)


def panel_a_targets():
    low = [round(A_MIN + 0.01 * i, 4) for i in range(int(round((A_SPLIT - A_MIN) / 0.01)))]
    high = [round(A_SPLIT + 0.005 * i, 4) for i in range(int(round((1 - A_SPLIT) / 0.005)) + 1)]
    return low + high


def trajectory(cc: CaseC, eta: int) -> pd.DataFrame:
    """(b): points at fixed r / (1 - a) plus the end; valid points must be one unbroken run."""
    passed = cc.passed(eta)
    r = 1 - passed.mean()
    h = cc.rows(eta, [1 - r / x for x in SHARES if r / x < 1])
    ok = (h.gap_errors >= MIN_GAP_ERRORS) & (h.pge_gap_errors > 0) & (h.a < 1)
    idx = np.flatnonzero(ok.values)
    if len(idx) == 0 or (np.diff(idx) != 1).any():
        raise ValueError(f"{cc.cell.name} eta {eta}: valid points are not one unbroken run")
    return h[ok]


def grid_table(runs_root, data_root) -> pd.DataFrame:
    """Every case C configuration x eta x GRID_TARGETS (supporting analysis)."""
    out = []
    for fam in FAMILY_FOLDER.values():
        for cdir in sorted((runs_root / fam).glob("*")):
            try:
                view = largest_view(runs_root, cdir.name)
            except (FileNotFoundError, KeyError):
                continue
            cc = CaseC(view, data_root, runs_root)
            print(f"grid: {cc.cell.name} {cc.cell.key}", flush=True)
            for eta in cc.etas:
                passed = cc.passed(eta)
                pge = cc.matcher.workflow(passed)
                r = 1 - len(pge[0]) / cc.matcher.n
                for t in GRID_TARGETS:
                    out.append({**cc.info, "eta": eta, "pge_run": cc.sweeps[eta]["pge_run"], "r": r,
                                "target": t, **cc.matcher.point(int(round(t * cc.matcher.n)), pge)})
            del cc
    df = finish(pd.DataFrame(out))
    df["budget_share"] = df.r / (1 - df.a)
    df["reason"] = ""
    df.loc[~df.feasible, "reason"] = "infeasible (a > 1 - r)"
    f = df.feasible
    df.loc[f & (df.gap_errors < MIN_GAP_ERRORS), "reason"] = f"gap-alone errors < {MIN_GAP_ERRORS}"
    df.loc[f & (df.gap_errors >= MIN_GAP_ERRORS) & (df.pge_gap_errors == 0), "reason"] = "PGE+gap errors = 0"
    return df


# ================================================================ figure
def draw_a(ax, x, y, n_err, col, marker, label, z, stagger, end=None):
    """Line through every point; sparse staggered markers, hollow below FEW_ERRORS, zero counts left out."""
    y = np.where(n_err > 0, y, np.nan)
    ax.plot(x, y, color=col, lw=0.9, zorder=z)
    ax.plot([], [], color=col, lw=0.9, marker=marker, ms=2.4, mew=0, label=label)
    q_low, q_high = (x - A_MIN - stagger) / 0.05, x / 0.01
    show = np.where(x < A_SPLIT - 1e-9, np.abs(q_low - np.round(q_low)) < 1e-3,
                    np.abs(q_high - np.round(q_high)) < 1e-3)
    if end is not None:
        show |= end
    few, many = show & (n_err > 0) & (n_err < FEW_ERRORS), show & (n_err >= FEW_ERRORS)
    ax.plot(x[many], y[many], ls="none", marker=marker, ms=1.9, mew=0, color=col, zorder=z)
    ax.plot(x[few], y[few], ls="none", marker=marker, ms=1.9, mew=0.45, mfc="white", mec=col, zorder=z)


def figure(gap_a: pd.DataFrame, curves_a: dict, traj: dict, out: pathlib.Path) -> pathlib.Path:
    fig = plt.figure(figsize=(ps.COLUMN_WIDTH, 1.7))
    gs = fig.add_gridspec(1, 2, left=0.115, right=0.975, bottom=0.235, top=0.97, wspace=0.34)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for ax in (ax_a, ax_b):
        ax.tick_params(labelsize=5.8, length=2.5, pad=1.5)
        ax.tick_params(which="minor", length=1.5)
    legend_kw = dict(loc="upper left", fontsize=5.2, handlelength=1.6, handletextpad=0.4,
                     labelspacing=0.2, borderpad=0.3, borderaxespad=0.4, framealpha=0.7)

    # (a)
    draw_a(ax_a, gap_a.a.values, gap_a.gap_ler.values, gap_a.gap_errors.values,
           ps.REFERENCE_GREY, "o", "Gap alone", 3, 0.0)
    for i, (eta, h) in enumerate(curves_a.items()):
        draw_a(ax_a, h.a.values, h.pge_gap_ler.values, h.pge_gap_errors.values, ps.ETA_COLORS[i],
               ps.ETA_MARKERS[i], fr"$\eta{{=}}{eta}$, saves {100 * h.r.iloc[0]:.1f}%", 4,
               0.01 * (i + 1), h.curve_end.values)
    ax_a.set_yscale("log")
    ax_a.set_xlim(A_MIN - 0.006, 1.006)
    ax_a.set_ylim(1.5e-6, 8e-3)
    ax_a.xaxis.set_major_locator(FixedLocator([0.5, 0.75, 1.0]))
    ax_a.xaxis.set_minor_locator(FixedLocator([0.6, 0.7, 0.8, 0.9]))
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    ax_a.yaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3]))
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"$10^{{{int(round(np.log10(y)))}}}$"))
    ax_a.set_xlabel("Final acceptance rate", fontsize=6.5, labelpad=2)
    ax_a.set_ylabel("LER on accepted shots", fontsize=6.5, labelpad=1)
    ps.boxed_legend(ax_a, **legend_kw)

    # (b)
    ax_b.axhline(1.0, color=ps.INK_SECONDARY, lw=0.8, ls=(0, (1, 1.3)), zorder=2)
    ax_b.text(0.02, 1.0, "equal LER", transform=blended_transform_factory(ax_b.transAxes, ax_b.transData),
              ha="left", va="bottom", fontsize=5.2, color=ps.INK_SECONDARY)
    for (cell, label) in TRAJECTORIES:
        col, mk = ps.PROTOCOL[FAMILY_FOLDER[cell.split("_")[0]]]
        for eta, ls in ETAS_B.items():
            v = traj[(cell, eta)]
            ax_b.plot(v.budget_share, v.ler_ratio, color=col, ls=ls, lw=0.9, marker=mk, ms=2.2,
                      mew=0, zorder=3)
    ax_b.set_yscale("log")
    ax_b.set_xlim(0, 1.0)
    ax_b.set_ylim(0.15, 30)
    ax_b.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax_b.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10]))
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax_b.set_xlabel(r"PGE share of rejections, $r/(1-a)$", fontsize=6.5, labelpad=2)
    ax_b.set_ylabel(r"LER ratio, PGE+gap / gap alone", fontsize=6.5, labelpad=1)
    handles = [Line2D([], [], color=ps.PROTOCOL[FAMILY_FOLDER[c.split("_")[0]]][0],
                      marker=ps.PROTOCOL[FAMILY_FOLDER[c.split("_")[0]]][1], ms=2.4, lw=0.9)
               for c, _ in TRAJECTORIES]
    handles += [Line2D([], [], color=ps.INK_SECONDARY, ls=ls, lw=0.9) for ls in ETAS_B.values()]
    labels = [l for _, l in TRAJECTORIES] + [fr"$\eta{{=}}{e}$" for e in ETAS_B]
    ps.boxed_legend(ax_b, handles, labels, **legend_kw)

    for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.text(0.5, 0.012, tag, transform=blended_transform_factory(ax.transAxes, fig.transFigure),
                ha="center", va="bottom", fontsize=7)
    return ps.save(fig, out / "case_c_combined.pdf")


# ================================================================ tables
COLS = ["family", "cell", "p", "decoder", "mask", "soft_name", "sample", "n_candidates", "eta",
        "pge_rejected", "r", "target", "a", "accepted", "curve_end", "budget_share",
        "gap_errors", "gap_ler", "pge_gap_errors", "pge_gap_ler", "ler_ratio",
        "ratio_tie_min", "ratio_tie_max", "gap_errors_min", "gap_errors_max",
        "pge_gap_errors_min", "pge_gap_errors_max", "gap_tie_shots", "pge_gap_tie_shots",
        "gap_threshold_score", "pge_gap_threshold_score", "pge_run", "decode_run"]


def read_tables(out: pathlib.Path):
    """Inverse of write_tables: (gap_a, curves_a, traj) from panel_a.csv / panel_b.csv in `out`."""
    pa = pd.read_csv(out / "panel_a.csv")
    pb = pd.read_csv(out / "panel_b.csv")

    def rows(df, mask, what):
        r = df[mask].reset_index(drop=True)
        if r.empty:
            raise ValueError(f"{out}: no rows for {what}")
        return r

    gap_a = rows(pa, pa.series == "gap alone", "gap alone")
    curves_a = {}
    for eta in ETAS_A:
        h = rows(pa, pa.series == f"PGE eta={eta} + gap", f"eta {eta}")
        curves_a[eta] = h.assign(eta=eta, curve_end=h.curve_end.astype(bool))  # object dtype after NaN
    traj = {(c, e): rows(pb, (pb.cell == c) & (pb.eta == e), f"{c} eta {e}")
            for c, _ in TRAJECTORIES for e in ETAS_B}
    return gap_a, curves_a, traj


def write_tables(gap_a, curves_a, traj, out):
    a = [gap_a.assign(series="gap alone", eta="", errors=gap_a.gap_errors, ler=gap_a.gap_ler)]
    for eta, h in curves_a.items():
        a.append(h.assign(series=f"PGE eta={eta} + gap", errors=h.pge_gap_errors, ler=h.pge_gap_ler))
    pa = pd.concat(a, ignore_index=True)
    pa[["series", "errors", "ler"] + [c for c in COLS if c in pa]].to_csv(out / "panel_a.csv", index=False)
    pb = pd.concat([traj[k].assign(label=l) for k, l in
                    (((c, e), l) for c, l in TRAJECTORIES for e in ETAS_B)], ignore_index=True)
    pb[["label"] + [c for c in COLS if c in pb]].to_csv(out / "panel_b.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "figures" / "case_c")
    ap.add_argument("--grid", action="store_true", help="also write case_c_grid.csv (~2 min, ~6 GB peak)")
    ap.add_argument("--from-csv", action="store_true",
                    help="redraw from panel_a.csv / panel_b.csv in --out (no runs/ access, no tables written)")
    a = ap.parse_args(argv)
    if a.from_csv and a.grid:
        ap.error("--grid needs the runs; drop it with --from-csv")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.from_csv:
        print(figure(*read_tables(a.out), a.out))
        return

    cases = {}
    for cell in dict.fromkeys([EXAMPLE] + [c for c, _ in TRAJECTORIES]):
        cases[cell] = CaseC(largest_view(a.runs_root, cell), a.data_root, a.runs_root)
    ex = cases[EXAMPLE]
    targets = panel_a_targets()
    gap_a = ex.gap_rows(targets)
    curves_a = {}
    for eta in ETAS_A:
        curves_a[eta] = ex.rows(eta, targets)
    traj = {(c, e): trajectory(cases[c], e) for c, _ in TRAJECTORIES for e in ETAS_B}
    write_tables(gap_a, curves_a, traj, a.out)
    print(figure(gap_a, curves_a, traj, a.out))
    if a.grid:
        cases.clear()
        g = grid_table(a.runs_root, a.data_root)
        g[[c for c in COLS + ["feasible", "reason"] if c in g]].to_csv(a.out / "case_c_grid.csv", index=False)
        print(a.out / "case_c_grid.csv", len(g), "rows")


if __name__ == "__main__":
    main()
