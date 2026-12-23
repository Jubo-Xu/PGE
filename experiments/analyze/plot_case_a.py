#!/usr/bin/env python
"""Paper figures for case A (PGE on top of the protocol's own decoding / postselection).

    plot_case_a.py [--runs-root RUNS] [--out result/figures/case_a]
    plot_case_a.py --from-csv [--out DIR]    redraw from the CSVs in DIR (no runs/ access)

Writes (paper_style.py sizes, PNG preview beside each PDF):
    ler_improvement.pdf   LER improvement (decoder alone / PGE-kept shots) vs fraction
                          rejected; one line per circuit, one point per over-grow step
    rounds_saved.pdf      dot plot per circuit: rounds saved per rejected shot
                          (1 - rejection round / rounds, from 1) at over-grow 1, 5, 20
    case_a_combined.pdf   the two side by side, one shared circuit legend
    ler_improvement.csv, rounds_saved.csv   every plotted value with counts and sweep
Data: the A_<decoder>__mask<mask>__ogs<k>.json sweeps of each cell's largest view.
Points with fewer than MIN_ERRORS errors are left out; p = 0.001 unless labelled.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from lib import paths           # noqa: E402
import paper_style as ps        # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D             # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

MIN_ERRORS = 5
OVER_GROW_DOTS = (1, 5, 20)

# label: legend / row name; dashed: None | "--" | ":"
CIRCUITS = [
    dict(family="surface_code_memory", cell="surface_d3r3p0.001", decoder="pymatching",
         mask="none", label="Surface $d{=}3$", dashed=None, filled=True),
    dict(family="surface_code_memory", cell="surface_d7r7p0.001", decoder="pymatching",
         mask="none", label="Surface $d{=}7$", dashed="--", filled=False),
    dict(family="surface_code_memory", cell="surface_d7r7p0.002", decoder="pymatching",
         mask="none", label="Surface $d{=}7$, $p{=}0.002$",
         dashed=":", filled=False),
    dict(family="color_code_memory", cell="color_d3r3p0.001", decoder="chromobius",
         mask="none", label="Colour $d{=}3$", dashed=None, filled=True),
    dict(family="bb_code_memory", cell="bb_n72d6r6p0.001", decoder="bposd",
         mask="none", label="BB [[72,12,6]]", dashed=None, filled=True),
    dict(family="magic_state_cultivation", cell="cultivation_d3d9r0p0.001", decoder="pymatching",
         mask="full", label=r"Cultivation $d_\mathrm{cultiv}{=}3$, $d_\mathrm{escape}{=}9$",
         dashed=None, filled=True),
]
ROW_LABEL = {  # rounds-saved row names (one line each)
    "cultivation_d3d9r0p0.001": r"Cultivation $d_\mathrm{cultiv}{=}3$",
}


# ---- data ------------------------------------------------------------------------------

def _view_key(path: pathlib.Path) -> int:
    m = re.fullmatch(r"s\d+_n(\d+)", path.name)
    return int(m.group(1)) if m else -1


def load_circuit(runs_root: pathlib.Path, c: dict) -> dict:
    """Strict points and rejected-shot termination histograms of one circuit, from the
    largest sample view of its cell."""
    views = sorted((runs_root / c["family"] / c["cell"] / "sweep").glob("s*_n*"), key=_view_key)
    if not views:
        raise FileNotFoundError(f"no sweep for {c['cell']} under {runs_root}")
    view = views[-1]
    files = {}
    for f in view.glob(f"A_{c['decoder']}__mask{c['mask']}__ogs*.json"):
        files[int(re.search(r"__ogs(\d+)\.json$", f.name).group(1))] = f
    if not files:
        raise FileNotFoundError(f"no A_{c['decoder']}__mask{c['mask']} sweep in {view}")
    out = dict(view=view.name, points=[])
    for k in sorted(files):
        j = json.loads(files[k].read_text())
        rows, cand, n_rounds = j["block_shots"], j["n_candidates"], j["n_rounds"]
        base, strict = rows[0], rows[-1]
        if not (math.isinf(float(base["threshold"])) and float(base["threshold"]) < 0
                and math.isinf(float(strict["threshold"])) and float(strict["threshold"]) > 0):
            raise ValueError(f"{files[k]}: first / last rows are not accept-all / strict")
        out.setdefault("base", dict(kept=base["accepted"], errors=base["errors"], candidates=cand,
                                    shots=j["shots"]))
        rejected = cand - strict["accepted"]
        # the last bin of term_round_counts also holds every accepted shot
        counts = np.asarray(strict["term_round_counts"], dtype=np.int64)
        hist = np.append(counts[:-1], rejected - counts[:-1].sum())
        if hist.min() < 0 or hist.sum() != rejected:
            raise ValueError(f"{files[k]}: inconsistent termination histogram")
        out["points"].append(dict(ogs=k, sweep=str(files[k].relative_to(runs_root)),
                                  candidates=cand, kept=strict["accepted"], rejected=rejected,
                                  errors=strict["errors"], rounds=n_rounds, reject_hist=hist))
    return out


def load_csv(out: pathlib.Path) -> dict:
    """Rebuild `data` from the tables write_tables put in `out` (no runs/ access).
    Points below MIN_ERRORS exist only in rounds_saved.csv: errors / kept are None."""
    data = {}
    with open(out / "ler_improvement.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            d = data.setdefault(r["cell"], dict(view=r["view"], points={}, base=dict(
                kept=int(r["base_kept"]), errors=int(r["base_errors"]),
                candidates=int(r["candidates"]))))
            d["points"][int(r["over_grow"])] = dict(
                ogs=int(r["over_grow"]), sweep=r["sweep"], candidates=int(r["candidates"]),
                kept=int(r["kept"]), rejected=int(r["rejected"]), errors=int(r["errors"]))
    with open(out / "rounds_saved.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            d = data[r["cell"]]
            q = d["points"].setdefault(int(r["over_grow"]), dict(
                ogs=int(r["over_grow"]), sweep=r["sweep"], candidates=d["base"]["candidates"],
                kept=None, rejected=int(r["rejected"]), errors=None))
            q["rounds"] = int(r["rounds"])
            q["reject_hist"] = np.array([int(x) for x in r["rejected_per_round"].split()],
                                        dtype=np.int64)
    missing = [c["cell"] for c in CIRCUITS if c["cell"] not in data]
    if missing:
        raise FileNotFoundError(f"{out}: no rows for {missing}")
    for d in data.values():
        d["points"] = [d["points"][k] for k in sorted(d["points"])]
    return data


def rounds_saved(hist: np.ndarray, n_rounds: int) -> float:
    """Mean of 1 - r / n_rounds over rejected shots, r = rejection round from 1."""
    r = np.arange(1, n_rounds + 1)
    return float(((1 - r / n_rounds) * hist).sum() / hist.sum())


def improvement_points(d: dict) -> list[dict]:
    b = d["base"]
    base_ler = b["errors"] / b["kept"]
    out = []
    for q in d["points"]:
        if q["errors"] is None or q["errors"] < MIN_ERRORS:
            continue
        ler = q["errors"] / q["kept"]
        out.append(dict(q, reject=q["rejected"] / q["candidates"], ler=ler, base_ler=base_ler,
                        improvement=base_ler / ler))
    return out


# ---- panels -----------------------------------------------------------------------------

def draw_improvement(ax, data, scale=1.0, small=False):
    for c in CIRCUITS:
        pts = improvement_points(data[c["cell"]])
        ax.plot([q["reject"] for q in pts], [q["improvement"] for q in pts], zorder=3,
                label=c["label"], **ps.line_style(c["family"], c["dashed"], c["filled"], scale))
    ax.axhline(1, color=ps.INK_MUTED, lw=0.8 * scale, zorder=1)
    ax.text(*((0.85, 1.12) if small else (1.15e-3, 1.12)), "no PGE", fontsize=5.5 if small else 6.5,
            color=ps.INK_SECONDARY, va="bottom", ha="right" if small else "left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-3, 1.0); ax.set_ylim(0.8, 400)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
    ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1×", "10×", "100×"])
    ax.grid(which="minor", visible=False)


def draw_rounds_saved(ax, data, dot_colours, ms=4.6, edge_last=True, step=0.05):
    rows = CIRCUITS[::-1]
    for i, c in enumerate(rows):
        pts = {q["ogs"]: q for q in data[c["cell"]]["points"]}
        v = [rounds_saved(pts[k]["reject_hist"], pts[k]["rounds"]) for k in OVER_GROW_DOTS]
        ax.plot([min(v), max(v)], [i, i], color=ps.RANGE, lw=1.6 * ms / 4.6, zorder=1,
                solid_capstyle="round")
        for j, (col, vv) in enumerate(zip(dot_colours, v)):
            last = j == len(v) - 1
            ax.plot(vv, i, "o", ms=ms, mfc=col, mec=ps.INK if (last and edge_last) else col,
                    mew=0.5, zorder=3)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 0.3)
    ax.set_xticks(np.arange(0, 0.3 + 1e-9, step))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x * 100:.0f}%"))
    ax.grid(axis="y", visible=False)
    return rows


def over_grow_handles(dot_colours, ms=4.6, edge_last=True):
    return [Line2D([], [], ls="none", marker="o", ms=ms, mfc=col,
                   mec=ps.INK if (j == len(dot_colours) - 1 and edge_last) else col, mew=0.5)
            for j, col in enumerate(dot_colours)]


# ---- figures ----------------------------------------------------------------------------

def fig_improvement(data, out):
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.35))
    draw_improvement(ax, data)
    ax.set_xlabel("Shots rejected by PGE")
    ax.set_ylabel("LER improvement")
    ps.boxed_legend(ax, loc="upper left", fontsize=6.3, handlelength=2.4, labelspacing=0.35,
                    borderpad=0.4, borderaxespad=0.4)
    fig.tight_layout()
    return ps.save(fig, out / "ler_improvement.pdf")


def fig_rounds_saved(data, out):
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 1.85))
    rows = draw_rounds_saved(ax, data, ps.BLUE_RAMP3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([ROW_LABEL.get(c["cell"], c["label"]) for c in rows], fontsize=6.5)
    ax.tick_params(axis="y", pad=2, length=0)
    ax.set_xlabel("Rounds saved per rejected shot")
    ps.boxed_legend(ax, over_grow_handles(ps.BLUE_RAMP3), [f"over-grow {k}" for k in OVER_GROW_DOTS],
                    loc="lower left", ncol=3, mode="expand", bbox_to_anchor=(0.0, 1.0, 1.0, 0.1),
                    handletextpad=0.1, columnspacing=1.0, borderpad=0.3, fontsize=6.3,
                    borderaxespad=0.0)
    fig.tight_layout(pad=0.3)
    return ps.save(fig, out / "rounds_saved.pdf")


def fig_combined(data, out):
    """(a) left, (b) right; one circuit legend on top, (b)'s rows named by the same
    line-and-marker handles, grey over-grow dots."""
    s = 0.8   # line / marker scale
    fig = plt.figure(figsize=(ps.COLUMN_WIDTH, 2.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], left=0.105, right=0.965,
                          bottom=0.185, top=0.775, wspace=0.36)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for ax in (ax_a, ax_b):
        ax.tick_params(labelsize=5.8, length=2.5, pad=1.5)

    draw_improvement(ax_a, data, scale=s, small=True)
    ax_a.set_ylabel("LER improvement", fontsize=6.5, labelpad=1)
    ax_a.set_xlabel("Shots rejected by PGE", fontsize=6.5, labelpad=2)

    rows = draw_rounds_saved(ax_b, data, ps.GREY_RAMP3, ms=3.4, step=0.1)
    ax_b.set_yticks(range(len(rows)))
    ax_b.set_yticklabels([])
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_xlabel("Rounds saved per rejection", fontsize=6.5, labelpad=2)
    tr = blended_transform_factory(ax_b.transAxes, ax_b.transData)
    for i, c in enumerate(rows):
        st = ps.line_style(c["family"], c["dashed"], c["filled"], s)
        mk = {k: st.pop(k) for k in ("marker", "mfc", "mec", "mew", "ms")}
        ax_b.plot([-0.21, -0.04], [i, i], transform=tr, clip_on=False, **st)
        ax_b.plot([-0.125], [i], transform=tr, clip_on=False, ls="none", **mk)

    handles, labels = ax_a.get_legend_handles_labels()
    top_leg = ps.boxed_legend(fig, handles, labels, loc="lower left", ncol=3,
                              mode="expand", bbox_to_anchor=(0, 0, 1, 0), fontsize=5.5,
                              handlelength=2.0, handletextpad=0.4, columnspacing=0.6,
                              labelspacing=0.3, borderpad=0.35, borderaxespad=0.0)
    b_leg = ps.boxed_legend(ax_b, over_grow_handles(ps.GREY_RAMP3, ms=3.4),
                            [f"over-grow {OVER_GROW_DOTS[0]}"] + [str(k) for k in OVER_GROW_DOTS[1:]],
                            loc="lower left", ncol=3, mode="expand",
                            bbox_to_anchor=(0.0, 1.0, 1.0, 0.1), fontsize=5.5, handletextpad=0.0,
                            columnspacing=0.4, borderpad=0.25, borderaxespad=0.0, handlelength=1.2)

    # legend on top spanning both panels; (b) shortened so its over-grow box ends level
    # with (a)'s top
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    h_top = top_leg.get_window_extent().transformed(to_fig).height
    h_b = b_leg.get_window_extent().transformed(to_fig).height
    margin, gap = 0.012, 0.03
    pa, pb = ax_a.get_position(), ax_b.get_position()
    top = 1 - margin - h_top - gap
    ax_a.set_position([pa.x0, pa.y0, pa.width, top - pa.y0])
    ax_b.set_position([pb.x0, pb.y0, pb.width, top - h_b - pb.y0])
    top_leg.set_bbox_to_anchor((pa.x0, top + gap, pb.x1 - pa.x0, 0), transform=fig.transFigure)
    for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.text(0.5, 0.012, tag, transform=blended_transform_factory(ax.transAxes, fig.transFigure),
                ha="center", va="bottom", fontsize=7)
    return ps.save(fig, out / "case_a_combined.pdf")


# ---- tables -----------------------------------------------------------------------------

def write_tables(data, out):
    with open(out / "ler_improvement.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["circuit", "cell", "decoder", "mask", "view", "over_grow", "candidates",
                    "rejected", "reject_fraction", "kept", "errors", "ler", "base_kept",
                    "base_errors", "base_ler", "improvement", "sweep"])
        for c in CIRCUITS:
            d = data[c["cell"]]
            for q in improvement_points(d):
                w.writerow([c["label"], c["cell"], c["decoder"], c["mask"], d["view"], q["ogs"],
                            q["candidates"], q["rejected"], f"{q['reject']:.6g}", q["kept"],
                            q["errors"], f"{q['ler']:.6g}", d["base"]["kept"], d["base"]["errors"],
                            f"{q['base_ler']:.6g}", f"{q['improvement']:.6g}", q["sweep"]])
    with open(out / "rounds_saved.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["circuit", "cell", "decoder", "mask", "view", "over_grow", "rounds",
                    "rejected", "rounds_saved_mean", "rejected_per_round", "sweep"])
        for c in CIRCUITS:
            d = data[c["cell"]]
            pts = {q["ogs"]: q for q in d["points"]}
            for k in OVER_GROW_DOTS:
                q = pts[k]
                w.writerow([c["label"], c["cell"], c["decoder"], c["mask"], d["view"], k,
                            q["rounds"], q["rejected"],
                            f"{rounds_saved(q['reject_hist'], q['rounds']):.6g}",
                            " ".join(str(int(x)) for x in q["reject_hist"]), q["sweep"]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "figures" / "case_a")
    ap.add_argument("--from-csv", action="store_true",
                    help="redraw the figures from the CSVs already in --out (no runs/ access)")
    a = ap.parse_args(argv)
    if a.from_csv:
        data = load_csv(a.out)
    else:
        data = {c["cell"]: load_circuit(a.runs_root, c) for c in CIRCUITS}
        a.out.mkdir(parents=True, exist_ok=True)
        write_tables(data, a.out)
    for p in (fig_improvement(data, a.out), fig_rounds_saved(data, a.out),
              fig_combined(data, a.out)):
        print(p)


if __name__ == "__main__":
    main()
