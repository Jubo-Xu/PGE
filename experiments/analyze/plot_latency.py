#!/usr/bin/env python
"""Latency and throughput of the PGE top from the SystemC emulator (pge_batch, cycle-identical
to the RTL), each design at its own post-route Fmax (v6 synthesis, experiments/result/synthesis_v6/).

Runs: first 1000 shots of stream s1 per instance in 20 parts of 50, one round every
`interval` (1 us or 1 ms in cycles at Fmax), v6 options.  Per shot, `deadlines.csv`:
    boundaries  rounds r >= 1 pushed while the shot was still open
    met         of those, how many found the top caught up (WAIT, consumed == arrived)
    first_missed, max_round_cycles
All deadlines met when met == boundaries.  Panel (b): after_last of accepted shots.
Writes result/figures/latency/: latency_1us.{pdf,png,csv}, latency_1us_split.{pdf,png},
latency_1ms_summary.csv.

    python experiments/analyze/plot_latency.py [--root /data/.../PGE_outputs] [--out D]
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lib import paths                                     # noqa: E402
import paper_style as ps                                  # noqa: E402
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402
from matplotlib.ticker import (FixedFormatter, FixedLocator, LogLocator, NullFormatter,  # noqa: E402
                               NullLocator)

ROOT = paths.RUNS / "hw_latency"       # generate/run_hw_latency.py output
ETAS = (1, 2, 3, 5, 8, 10, 15)
SIM = "SystemC cycle-accurate emulator (pge_batch), cycle-identical to the RTL; no board"
# (run family, designs file, layout of the (part, eta) dir, etas held): v6_p001 = the synthesized
# designs at p = 0.001 (the figure), v6 = the same designs at the synthesis-grid p (1 ms summary only)
RUNS = [
    ("v6_p001", "v6_p001/designs.txt", "{inst}/part{i:02d}/ogs{eta}", ETAS),
    ("v6", "v6/designs.txt", "{inst}/part{i:02d}/ogs{eta}", (15,)),
]
PARTS = 20
# figure configurations: instance, family, colour, marker, label
B, O, A = ps.BLUE_RAMP3, ["#eb6834", "#a8400f"], ps.AQUA
CONFIGS = [
    ("surface_d3r3p0.001", "surface_code_memory", B[0], "o", r"Surface $d{=}3$"),
    ("surface_d5r5p0.001", "surface_code_memory", B[1], "P", r"Surface $d{=}5$"),
    ("surface_d7r7p0.001", "surface_code_memory", B[2], "X", r"Surface $d{=}7$"),
    ("color_d3r3p0.001", "color_code_memory", O[0], "^", r"Colour $d{=}3$"),
    ("color_d5r5p0.001", "color_code_memory", O[1], "v", r"Colour $d{=}5$"),
    ("bb_n72d6r6p0.001", "bb_code_memory", A, "s", "BB [[72,12,6]]"),
    ("cultivation_d3d9r0p0.001", "magic_state_cultivation", "#898781", "D", "Cultivation 3/9"),
    ("cultivation_d5d11r0p0.001", "magic_state_cultivation", "#2b2a27", "*", "Cultivation 5/11"),
]
FS_LEGEND, FS_TICK, FS_LABEL = 5, 6, 7


# ---- data ------------------------------------------------------------------------------

def rel(p) -> str:
    """Path relative to the repository when it lies inside it (what the CSVs record)."""
    s, r = str(p), str(paths.REPO)
    return s[len(r) + 1:] if s.startswith(r + "/") else s


def designs(root: pathlib.Path, rel: str) -> dict:
    out = {}
    for ln in (root / rel).read_text().split("\n"):
        if ln.strip():
            inst, tables, _b8, _nb, fmax, pus, pms = ln.split()
            out[inst] = dict(tables=tables, fmax=float(fmax), cycles={"1us": int(pus), "1ms": int(pms)})
    return out


def p_of(inst: str) -> float:
    return float(inst.rsplit("p", 1)[1])


def load_cell(root, family, layout, inst, eta, d, interval):
    """All parts of one (instance, eta, interval), or None if any part is missing."""
    per = d["cycles"][interval]
    shots, dl, T = [], [], None
    for i in range(PARTS):
        part = root / family / layout.format(inst=inst, i=i, eta=eta)
        run = part / f"p{per}_dl"
        if not (run / "deadlines.csv").exists() or not (run / "summary.json").exists():
            return None
        s, x = pd.read_csv(run / "shots.csv"), pd.read_csv(run / "deadlines.csv")
        if not (s["shot"].to_numpy() == x["shot"].to_numpy()).all():
            raise SystemExit(f"{run}: shots.csv and deadlines.csv disagree on the shot list")
        sm = json.loads((run / "summary.json").read_text())
        if sm["over_grow"] != eta or sm["gaps"] != [per] * (sm["total_rounds"] - 1):
            raise SystemExit(f"{run}: summary does not match eta {eta} / period {per}")
        T = sm["total_rounds"]
        s["part"] = i
        shots.append(s); dl.append(x)
    return pd.concat(shots, ignore_index=True), pd.concat(dl, ignore_index=True), T, per


def summarize(root: pathlib.Path, interval: str, only=None) -> pd.DataFrame:
    rows = []
    for family, dfile, layout, etas in RUNS:
        ds = designs(root, dfile)
        for inst, d in ds.items():
            if only is not None and inst not in only:
                continue
            for eta in etas:
                got = load_cell(root, family, layout, inst, eta, d, interval)
                if got is None:
                    continue
                s, x, T, per = got
                mhz = d["fmax"]
                acc = s[s.accept == 1]
                al = acc.after_last.to_numpy(float) / mhz
                all_met = x.met == x.boundaries
                # an accepted shot must have received and consumed all T rounds
                lost = int(((acc.arrived_round != T) | (acc.consumed_round != T)).sum())
                rows.append(dict(
                    instance=inst, p=p_of(inst), eta=eta, interval=interval, period_cycles=per,
                    fmax_mhz=mhz, interval_us=per / mhz, total_rounds=T, shots=len(s),
                    shots_all_deadlines_met=int(all_met.sum()), fraction_all_deadlines_met=all_met.mean(),
                    boundaries_checked=int(x.boundaries.sum()), boundaries_met=int(x.met.sum()),
                    accepted=len(acc), rejected=int(s.reject.sum()), early_rejects=int(s.early.sum()),
                    stuck=int(s.stuck.sum()), verdict_differs=int((s.verdict_match == 0).sum()),
                    accepted_lost_rounds=lost,
                    acc_after_last_mean_us=al.mean() if len(al) else np.nan,
                    acc_after_last_p99_us=np.percentile(al, 99) if len(al) else np.nan,
                    acc_after_last_max_us=al.max() if len(al) else np.nan,
                    max_round_processing_us=x.max_round_cycles.max() / mhz,
                    min_slack_us=(per - x.max_round_cycles.max()) / mhz,
                    simulation=SIM,
                    source_run=rel(root / family / layout.format(inst=inst, i=0, eta=eta)).replace(
                        "part00", "part{00..19}") + f"/p{per}_dl",
                    tables=rel(d["tables"])))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["instance", "eta"]).reset_index(drop=True)
    return df


# ---- figure ----------------------------------------------------------------------------

def style_axes(ax, ylabel):
    ax.set_xlabel(r"Over-grow $\eta$", fontsize=FS_LABEL, labelpad=1.5)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=1.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ETAS))
    ax.xaxis.set_major_formatter(FixedFormatter([str(e) for e in ETAS]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=FS_TICK, pad=1.5)
    ax.set_xlim(0.85, 17.5)


def plot_deadlines(ax, df):
    for inst, _fam, col, mk, _lab in CONFIGS:
        c = df[df.instance == inst]
        ax.plot(c.eta, 100 * c.fraction_all_deadlines_met, color=col, marker=mk, mfc=col, mec=col,
                ms=3.4, mew=0.6, lw=1.0, clip_on=False, zorder=3)
    style_axes(ax, "Shots meeting all\nround deadlines (%)")
    ax.set_ylim(-4, 102)       # a curve at 0 % clears the axis
    ax.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))


def plot_latency(ax, df, which=("mean", "p99"), ylabel="Latency after final\nsyndrome arrival (µs)"):
    for inst, _fam, col, mk, _lab in CONFIGS:
        c = df[df.instance == inst]
        if "mean" in which:
            ax.plot(c.eta, c.acc_after_last_mean_us, color=col, marker=mk, mfc=col, mec=col,
                    ms=3.4, mew=0.6, lw=1.0, zorder=3)
        if "p99" in which:
            ax.plot(c.eta, c.acc_after_last_p99_us, color=col, marker=mk, mfc="white", mec=col,
                    ms=3.4, mew=0.6, lw=0.9, ls=(0, (3, 1.5)), zorder=2)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=10))
    ax.yaxis.set_minor_formatter(NullFormatter())
    style_axes(ax, ylabel)


def config_handles():
    return [Line2D([], [], color=col, marker=mk, mfc=col, mec=col, ms=3.4, mew=0.6, lw=1.0, label=lab)
            for _i, _f, col, mk, lab in CONFIGS]


def stat_handles():
    k = ps.INK_SECONDARY
    return [Line2D([], [], color=k, marker="o", mfc=k, mec=k, ms=3.0, lw=1.0, label="mean"),
            Line2D([], [], color=k, marker="o", mfc="white", mec=k, ms=3.0, lw=0.9, ls=(0, (3, 1.5)),
                   label="p99")]


def label(ax, s):
    ax.text(0.0, 1.02, s, transform=ax.transAxes, fontsize=FS_LABEL, ha="left", va="bottom",
            fontweight="bold")


def fig_two(df, out):
    """(a) deadlines, (b) mean latency; layout in inches, the figure height set from the
    measured legend height."""
    W = ps.COLUMN_WIDTH
    left, right, wsp = 0.383, 0.05, 0.50          # margins, panel gap (in)
    bottom, ax_h = 0.29, 1.16                     # x-label margin, panel height (in)
    gap, top_pad = 0.05, 0.01                     # panels -> legend, above legend (in)
    ax_w = (W - left - right - wsp) / 2
    fig = plt.figure(figsize=(W, 2.0))
    a, b = fig.add_axes([0, 0, 1, 1]), fig.add_axes([0, 0, 1, 1])
    plot_deadlines(a, df)
    plot_latency(b, df, ("mean",), "Mean latency after final\nsyndrome arrival (µs)")
    # 4 columns x 2 rows, filled column by column
    h = config_handles()
    h = [h[0], h[1], h[2], h[5], h[3], h[4], h[6], h[7]]
    leg = ps.boxed_legend(fig, handles=h, loc="lower left", ncol=4, mode="expand",
                          fontsize=FS_LEGEND, handlelength=1.6, columnspacing=0.5, handletextpad=0.35,
                          borderpad=0.25, labelspacing=0.12, borderaxespad=0.0,
                          bbox_to_anchor=(left, 0, W - left - right, 0), bbox_transform=fig.dpi_scale_trans)
    fig.canvas.draw()
    leg_h = leg.get_window_extent().height / fig.dpi
    H = bottom + ax_h + gap + leg_h + top_pad
    fig.set_size_inches(W, H)
    a.set_position([left / W, bottom / H, ax_w / W, ax_h / H])
    b.set_position([(left + ax_w + wsp) / W, bottom / H, ax_w / W, ax_h / H])
    leg.set_bbox_to_anchor((left, bottom + ax_h + gap, W - left - right, 0),
                           transform=fig.dpi_scale_trans)
    # panel letters level with the x-axis title, left-aligned with the y-axis title
    fig.canvas.draw()
    for ax, s in ((a, "(a)"), (b, "(b)")):
        xl, yl = ax.xaxis.label.get_window_extent(), ax.yaxis.label.get_window_extent()
        x, y = fig.transFigure.inverted().transform((yl.x0, (xl.y0 + xl.y1) / 2))
        fig.text(x, y, s, fontsize=FS_LABEL, ha="left", va="center", fontweight="bold")
    return ps.save(fig, out)


def fig_split(df, out):
    """2 x 2: (a) deadlines | legend, (b) mean | (c) p99 on one shared latency scale."""
    fig, axs = plt.subplots(2, 2, figsize=(ps.COLUMN_WIDTH, 3.0))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.095, top=0.95, wspace=0.42, hspace=0.55)
    plot_deadlines(axs[0, 0], df)
    plot_latency(axs[1, 0], df, ("mean",), "Mean latency after final\nsyndrome arrival (µs)")
    plot_latency(axs[1, 1], df, ("p99",), "p99 latency after final\nsyndrome arrival (µs)")
    lo = np.nanmin(df.acc_after_last_mean_us); hi = np.nanmax(df.acc_after_last_p99_us)
    for ax in axs[1]:
        ax.set_ylim(lo / 1.6, hi * 1.6)
    for ax, s in zip((axs[0, 0], axs[1, 0], axs[1, 1]), ("(a)", "(b)", "(c)")):
        label(ax, s)
    axs[0, 1].axis("off")
    ps.boxed_legend(axs[0, 1], handles=config_handles(), loc="center", ncol=1, fontsize=FS_LEGEND,
                    handlelength=1.8, handletextpad=0.5, borderpad=0.5, labelspacing=0.45)
    return ps.save(fig, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=ROOT)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "figures" / "latency")
    ap.add_argument("--from-csv", action="store_true",
                    help="redraw the figures from <out>/latency_1us.csv (no runs needed)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.from_csv:
        us = pd.read_csv(a.out / "latency_1us.csv")
        print("wrote", fig_two(us, a.out / "latency_1us"))
        print("wrote", fig_split(us, a.out / "latency_1us_split"))
        return
    insts = [c[0] for c in CONFIGS]
    us = summarize(a.root, "1us", set(insts))
    missing = [(i, e) for i in insts for e in ETAS if not ((us.instance == i) & (us.eta == e)).any()]
    if missing:
        raise SystemExit(f"1 us runs missing: {missing}")
    us = us[us.eta.isin(ETAS)]
    us.insert(1, "label", us.instance.map({c[0]: c[4].replace("$", "").replace("{=}", "=") for c in CONFIGS}))
    us.to_csv(a.out / "latency_1us.csv", index=False, float_format="%.6g")
    print("wrote", fig_two(us, a.out / "latency_1us"))
    print("wrote", fig_split(us, a.out / "latency_1us_split"))
    ms = summarize(a.root, "1ms")
    if len(ms):
        ms.to_csv(a.out / "latency_1ms_summary.csv", index=False, float_format="%.6g")
        print(f"1 ms: {len(ms)} cells, {int(ms.shots.sum())} shots, all deadlines met in "
              f"{int((ms.fraction_all_deadlines_met == 1).sum())} cells")
    cols = ["instance", "eta", "shots", "shots_all_deadlines_met", "accepted", "acc_after_last_mean_us",
            "acc_after_last_p99_us", "verdict_differs", "stuck", "accepted_lost_rounds"]
    print(us[cols].to_string(index=False))


if __name__ == "__main__":
    main()
