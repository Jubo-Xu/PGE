#!/usr/bin/env python
"""Paper figures, case B: PGE in place of direct post-selection (cultivation protocols).

    plot_case_b.py [--runs-root RUNS] [--data-root DATA] [--out result/figures/case_b]
    plot_case_b.py --from-csv [--out DIR]    redraw from the CSVs in DIR (no runs/ access)

Writes (paper_style.py sizes, PNG preview beside each PDF):
    case_b_ler.pdf          rejection rate (%) vs LER on accepted shots; (a) cultivation 3/9
                            at five p, (b) 3/9, 5/11, fold f3, f5 at p 0.001.  PGE strict
                            points joined in over-grow order, direct post-selection (mask
                            `protocol`) as a star; eta labels on one curve per panel; (b)
                            has a bracket from the f5 star to PGE eta 10
    case_b_rounds_saved.pdf rounds saved per rejected shot (%) vs eta, the circuits of (b)
    ler_points.csv, rounds_saved.csv, direct_ps_reference.csv   every plotted value
Data: the strict row of the B_tesseract__masknone__ogs<k> sweeps (largest view) and the
sweeps' `references` entry of the mask; mask rejection rounds are computed from the
sample (first masked detector that fires, DEM rank rule) and checked against the sweep.
Rounds saved per rejected shot = 1 - E[R_term / R | reject], R_term from 1 (as case A).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from lib import paths                                     # noqa: E402
from lib.instance import Instance                         # noqa: E402
from lib.samples import Samples                           # noqa: E402
from parity_matrix_construct_jit import round_index_from_DEM  # noqa: E402 (paths.PGE_JIT)
import paper_style as ps                                  # noqa: E402
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter  # noqa
from matplotlib.transforms import Bbox                    # noqa: E402

MSC, FOLD = "magic_state_cultivation", "fold_surface_cultivation"
MASK = "protocol"                      # direct post-selection reference
DECODE = "tesseract__masknone"         # B_ sweeps: tesseract on the raw DEM, all shots decoded
# panel (a): one circuit at five noise rates, colour = p
PANEL_A = [(MSC, f"cultivation_d3d9r0p{p}", fr"$p{{=}}{p}$", ps.ETA_COLORS[i], ps.ETA_MARKERS[i])
           for i, p in enumerate(("0.0005", "0.0007", "0.001", "0.0015", "0.002"))]
# panel (b) and the rounds-saved figure: four circuits at p = 0.001
PANEL_B = [(MSC, "cultivation_d3d9r0p0.001", "Colour+surface 3/9", "#eb6834", "^"),
           (MSC, "cultivation_d5d11r0p0.001", "Colour+surface 5/11", "#a8400f", "v"),
           (FOLD, "fold_f3p0.001", "Fold-transversal f3", "#2a78d6", "o"),
           (FOLD, "fold_f5p0.001", "Fold-transversal f5", "#16508f", "s")]
LABEL_CURVE = {"a": "cultivation_d3d9r0p0.0015", "b": "fold_f3p0.001"}   # eta labels
LABEL_PREF = {"a": 250, "b": 210}      # tie-break direction (deg) between equally close spots
NUDGE = {"a": (), "b": (5, 20)}        # labels moved sideways off their own curve
LABEL_ETAS = (1, 5, 20, 50)
BRACKET = ("fold_f5p0.001", 10)        # (b): direct post-selection star -> PGE at this eta
YLIM = {"a": (2e-6, 4e-2), "b": (4e-5, 2.5e-2)}

MS, LW, STAR_MS = 2.6, 0.9, 6.5        # marker, line width, star (pt)
FS_LEGEND, FS_TICK, FS_LABEL = 5.0, 6, 7
ETA_FS = 4.0                           # eta labels: smaller than the legend
MARKER_CLEAR = 0.6                     # pt kept free around every marker / star
LABEL_GAP = 0.9                        # + this = 1.5 pt from a marker's edge to its label ink
CURVE_GAP = 1.0                        # pt from a label's ink to its own curve (nudge rule)


# ---- data ---------------------------------------------------------------------------------
def _view_key(path: pathlib.Path) -> int:
    return int(re.search(r"_n(\d+)$", path.name).group(1))


def strict_points(runs_root: pathlib.Path, family: str, cell: str) -> dict:
    """PGE strict points (every over-grow) and the sweep's reference counts, largest view."""
    views = sorted((runs_root / family / cell / "sweep").glob("s*_n*"), key=_view_key)
    if not views:
        raise FileNotFoundError(f"no sweep for {cell} under {runs_root}")
    view = views[-1]
    files = {int(re.search(r"__ogs(\d+)\.json$", f.name).group(1)): f
             for f in view.glob(f"B_{DECODE}__ogs*.json")}
    if not files:
        raise FileNotFoundError(f"no B_{DECODE} sweep in {view}")
    out = dict(view=view.name, pge=[])
    for k in sorted(files):
        j = json.loads(files[k].read_text())
        n, rounds, s = j["n_candidates"], j["n_rounds"], j["block_shots"][-1]
        if not (math.isinf(float(s["threshold"])) and float(s["threshold"]) > 0):
            raise ValueError(f"{files[k]}: last row is not the strict point")
        rejected = n - s["accepted"]
        # the last bin of term_round_counts also holds every accepted shot
        c = np.asarray(s["term_round_counts"], dtype=np.int64)
        hist = np.append(c[:-1], rejected - c[:-1].sum())
        if hist.min() < 0 or hist.sum() != rejected:
            raise ValueError(f"{files[k]}: inconsistent termination histogram")
        out.setdefault("shots", n)
        out.setdefault("rounds", rounds)
        out.setdefault("references", j["references"])
        out["pge"].append(dict(eta=k, accepted=s["accepted"], errors=s["errors"],
                               rejected=rejected, reject_hist=hist,
                               sweep=str(files[k].relative_to(runs_root))))
    return out


def first_fire_hist(dets: np.ndarray, idx: np.ndarray, det_round: np.ndarray,
                    n_rounds: int) -> np.ndarray:
    """Histogram over rounds of the first round a detector of `idx` fires (rejected shots only)."""
    sub = dets[:, idx]
    fired = sub.any(axis=1)
    first = np.where(sub, det_round[idx][None, :], n_rounds).min(axis=1)[fired]
    return np.bincount(first, minlength=n_rounds)


def mask_point(runs_root: pathlib.Path, data_root: pathlib.Path, family: str, cell: str,
               view: str, refs: dict, n_rounds: int) -> dict:
    """Direct post-selection point: counts from the sweep's reference, rejection rounds from the sample."""
    inst = Instance.load(f"{family}/{cell}", data_root)
    det_round, total = round_index_from_DEM(inst.dem("raw"))
    if total != n_rounds:
        raise ValueError(f"{cell}: {total} rounds in the DEM, {n_rounds} in the sweep")
    seed, n = int(view.split("_")[0][1:]), _view_key(pathlib.Path(view))
    smp = Samples.open(inst, seed, n, runs_root)
    idx = inst.postselect.mask(MASK)
    hist = np.zeros(n_rounds, np.int64)
    for k, lo, hi in smp.chunks():
        dets, _ = smp.chunk_arrays(k)
        hist += first_fire_hist(dets[: hi - lo], idx, det_round, n_rounds)
        del dets
    ref = refs[MASK]
    if n - hist.sum() != ref["accepted"]:
        raise ValueError(f"{cell}: mask {MASK} keeps {n - hist.sum()} shots, sweep says "
                         f"{ref['accepted']}")
    return dict(accepted=ref["accepted"], errors=ref["errors_shots"], rejected=int(hist.sum()),
                reject_hist=hist)


def rounds_saved(hist: np.ndarray, n_rounds: int) -> float:
    """Mean of 1 - r / R over rejected shots, r = rejection round counted from 1."""
    r = np.arange(1, n_rounds + 1)
    return float(((1 - r / n_rounds) * hist).sum() / hist.sum())


def load(runs_root: pathlib.Path, data_root: pathlib.Path) -> dict:
    cells = {c[1]: c for c in PANEL_A + PANEL_B}
    data = {}
    for cell, (family, *_rest) in cells.items():
        d = strict_points(runs_root, family, cell)
        d["ps"] = mask_point(runs_root, data_root, family, cell, d["view"], d["references"],
                             d["rounds"])
        for q in d["pge"] + [d["ps"]]:
            q["reject_pct"] = 100 * q["rejected"] / d["shots"]
            q["ler"] = q["errors"] / q["accepted"]
            q["saved"] = rounds_saved(q["reject_hist"], d["rounds"])
            q["mean_round"] = float((np.arange(1, d["rounds"] + 1) * q["reject_hist"]).sum()
                                    / q["reject_hist"].sum())
            q["early"] = float(q["reject_hist"][:-1].sum() / q["reject_hist"].sum())
        data[cell] = d
        print(f"{cell} {d['view']}: {len(d['pge'])} over-grow values", flush=True)
    return data


def load_csv(out: pathlib.Path) -> dict:
    """Rebuild `data` from the tables write_tables put in `out` (no runs/ or sample access).
    Rounds-saved fields exist for the PANEL_B circuits and the mask points only."""
    data = {}
    with open(out / "ler_points.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            d = data.setdefault(r["cell"], dict(view=r["view"], shots=int(r["shots"]), pge=[]))
            q = dict(accepted=int(r["accepted"]), errors=int(r["errors"]),
                     rejected=int(r["rejected"]))
            q["reject_pct"] = 100 * q["rejected"] / d["shots"]
            q["ler"] = q["errors"] / q["accepted"]
            if r["point"] == "pge":
                d["pge"].append(dict(q, eta=int(r["eta"]), sweep=r["source"]))
            elif r["point"] == "direct_ps_" + MASK:
                d["ps"] = q
    for d in data.values():
        d["pge"].sort(key=lambda q: q["eta"])
    with open(out / "rounds_saved.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            d = data[r["cell"]]
            d["rounds"] = int(r["rounds"])
            (q,) = [q for q in d["pge"] if q["eta"] == int(r["eta"])]
            q.update(saved=float(r["rounds_saved_pct"]) / 100,
                     mean_round=float(r["mean_reject_round"]),
                     early=float(r["early_reject_pct"]) / 100)
    with open(out / "direct_ps_reference.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            d = data[r["cell"]]
            d["rounds"] = int(r["rounds"])
            d["ps"].update(saved=float(r["rounds_saved_pct"]) / 100,
                           mean_round=float(r["mean_reject_round"]))
    missing = [c[1] for c in PANEL_A + PANEL_B if c[1] not in data or "ps" not in data[c[1]]]
    if missing:
        raise FileNotFoundError(f"{out}: no rows for {missing}")
    return data


# ---- label placement (display coordinates) --------------------------------------------------
def seg_hits_box(a, b, bb, n=60) -> bool:
    t = np.linspace(0, 1, n)[:, None]
    p = np.asarray(a) + t * (np.asarray(b) - np.asarray(a))
    return bool(((p[:, 0] >= bb.x0) & (p[:, 0] <= bb.x1)
                 & (p[:, 1] >= bb.y0) & (p[:, 1] <= bb.y1)).any())


def segs_intersect(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (orient(p3, p4, p1) * orient(p3, p4, p2) < 0) and \
        (orient(p1, p2, p3) * orient(p1, p2, p4) < 0)


def box_seg_gap(bb, a, b, n=200) -> float:
    """Smallest distance (pixels) from a box to a segment."""
    t = np.linspace(0, 1, n)[:, None]
    p = np.asarray(a) + t * (np.asarray(b) - np.asarray(a))
    dx = np.maximum.reduce([bb.x0 - p[:, 0], np.zeros(n), p[:, 0] - bb.x1])
    dy = np.maximum.reduce([bb.y0 - p[:, 1], np.zeros(n), p[:, 1] - bb.y1])
    return float(np.hypot(dx, dy).min())


class Scene:
    """What a label must not touch, in pixels: marker / star discs, curve segments, boxes."""

    def __init__(self, ax, pt: float):
        self.ax, self.pt, self.disc, self.seg, self.box = ax, pt, [], [], []

    def add_curve(self, cell: str, d: dict):
        xy = self.ax.transData.transform([(q["reject_pct"], q["ler"]) for q in d["pge"]])
        for q, c in zip(d["pge"], xy):
            self.disc.append((c, (MS / 2 + MARKER_CLEAR) * self.pt, (cell, q["eta"])))
        self.seg += [(a, b, cell) for a, b in zip(xy[:-1], xy[1:])]
        s = d["ps"]
        self.disc.append((self.ax.transData.transform((s["reject_pct"], s["ler"])),
                          (STAR_MS / 2 + MARKER_CLEAR) * self.pt, (cell, "star")))

    def add_box(self, bb, pad=0.6):
        p = pad * self.pt
        self.box.append(Bbox.from_extents(bb.x0 - p, bb.y0 - p, bb.x1 + p, bb.y1 + p))

    def add_segment(self, a, b):
        self.seg.append((np.asarray(a, float), np.asarray(b, float), "annotation"))

    def clear(self, bb) -> bool:
        ax_bb = self.ax.get_window_extent()
        m = 1.0 * self.pt
        if bb.x0 < ax_bb.x0 + m or bb.x1 > ax_bb.x1 - m or bb.y0 < ax_bb.y0 + m or \
                bb.y1 > ax_bb.y1 - m:
            return False
        for c, rad, _ in self.disc:
            if math.hypot(max(bb.x0 - c[0], 0, c[0] - bb.x1),
                          max(bb.y0 - c[1], 0, c[1] - bb.y1)) < rad:
                return False
        if any(seg_hits_box(a, b, bb) for a, b, _ in self.seg):
            return False
        return all(not bb.overlaps(o) for o in self.box)


def eta_text(eta: int) -> str:
    return fr"$\eta{{=}}{eta}$"


_INK = {}


def ink(s: str) -> tuple:
    """(x0, y0, width, height) of the glyph outline in points, origin = baseline start."""
    if s not in _INK:
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        e = TextPath((0, 0), s, size=ETA_FS, prop=FontProperties(size=ETA_FS)).get_extents()
        _INK[s] = (e.x0, e.y0, e.width, e.height)
    return _INK[s]


def touching_box(c, angle: float, s: str, pt: float):
    """Ink box of label s in direction `angle` from marker centre c, as close as the gaps allow."""
    u = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    _, _, w, h = ink(s)
    hw, hh = w * pt / 2, h * pt / 2
    need, t = (MS / 2 + MARKER_CLEAR + LABEL_GAP) * pt, 0.0
    while True:
        ctr = c + u * t
        if math.hypot(max(ctr[0] - hw - c[0], 0, c[0] - ctr[0] - hw),
                      max(ctr[1] - hh - c[1], 0, c[1] - ctr[1] - hh)) >= need:
            return Bbox.from_bounds(ctr[0] - hw, ctr[1] - hh, 2 * hw, 2 * hh)
        t += 0.05 * pt


def place_labels(ax, scene: Scene, cell: str, d: dict, pref: float, nudge=()) -> list:
    """Per labelled eta the clear position closest to its own marker (nearer it than any
    other); labels in `nudge` are then moved sideways until CURVE_GAP off their own curve."""
    pt, by_eta = scene.pt, {q["eta"]: q for q in d["pge"]}
    opts = {}
    for e in LABEL_ETAS:
        own = ax.transData.transform((by_eta[e]["reject_pct"], by_eta[e]["ler"]))
        cands = []
        for a in range(0, 360, 5):
            bb = touching_box(own, a, eta_text(e), pt)
            if not scene.clear(bb):
                continue
            ctr = np.array([(bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2])
            d_own = float(np.linalg.norm(ctr - own))
            if min(np.linalg.norm(ctr - c) for c, _, key in scene.disc if key != (cell, e)) \
                    <= d_own:
                continue
            cands.append((d_own, abs(((a - pref + 180) % 360) - 180), a, bb, own))
        if not cands:
            raise RuntimeError(f"{cell}: no clear place for the eta {e} label")
        opts[e] = sorted(cands, key=lambda t: (t[0], t[1]))[:8]
    best = None
    for combo in itertools.product(*opts.values()):
        if any(x[3].overlaps(y[3]) for x, y in itertools.combinations(combo, 2)):
            continue
        score = sum(t[0] for t in combo)
        if best is None or score < best[0]:
            best = (score, combo)
    if best is None:
        raise RuntimeError(f"{cell}: eta labels overlap in every combination")
    own_segs = [(a, b) for a, b, tag in scene.seg if tag == cell]
    placed = []
    for e, (_, _, a, bb, own) in zip(LABEL_ETAS, best[1]):
        gap = min(box_seg_gap(bb, s0, s1) for s0, s1 in own_segs) / pt
        if e in nudge and gap < CURVE_GAP:
            sign = -1 if (bb.x0 + bb.x1) / 2 < own[0] else 1
            for dx in np.arange(0.25, 4.01, 0.25):
                nb = Bbox.from_extents(bb.x0 + sign * dx * pt, bb.y0, bb.x1 + sign * dx * pt,
                                       bb.y1)
                if scene.clear(nb) and min(box_seg_gap(nb, s0, s1)
                                           for s0, s1 in own_segs) / pt >= CURVE_GAP:
                    bb = nb
                    break
            else:
                raise RuntimeError(f"{cell}: eta {e} label cannot clear its own curve")
        placed.append((e, bb))
    return placed


def draw_labels(ax, placed: list, pt: float):
    """Text drawn from its baseline origin so that its ink lands exactly in the box."""
    inv = ax.transData.inverted()
    for e, bb in placed:
        x0, y0, _, _ = ink(eta_text(e))
        ax.text(*inv.transform((bb.x0 - x0 * pt, bb.y0 - y0 * pt)), eta_text(e),
                fontsize=ETA_FS, ha="left", va="baseline", color=ps.INK_SECONDARY, zorder=7)


# ---- figure 1: rejection vs LER --------------------------------------------------------------
def style_ler_axes(ax, ylim):
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax.xaxis.set_minor_locator(FixedLocator(range(0, 101, 5)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", color=ps.GRID, lw=0.45)
    ax.tick_params(labelsize=FS_TICK, length=2.4, pad=1.5)
    ax.tick_params(which="minor", length=1.3)
    ax.set_xlabel("Rejection rate (%)", fontsize=FS_LABEL, labelpad=1.5)


def draw_curve(ax, d: dict, label: str, col: str, mk: str):
    ax.plot([q["reject_pct"] for q in d["pge"]], [q["ler"] for q in d["pge"]], color=col,
            lw=LW, marker=mk, ms=MS, mfc=col,
            mec=ps.INK_SECONDARY if col == ps.ETA_COLORS[4] else col, mew=0.3, zorder=3,
            label=label)
    s = d["ps"]
    ax.plot(s["reject_pct"], s["ler"], marker="*", ms=STAR_MS, mfc=col, mec="black",
            mew=0.55, ls="none", zorder=6)


def ler_legend(ax, **kw):
    star = Line2D([], [], marker="*", ms=STAR_MS - 0.5, mfc="white", mec="black", mew=0.55,
                  ls="none")
    h, l = ax.get_legend_handles_labels()
    return ps.boxed_legend(ax, h + [star], l + ["Direct post-selection"], fontsize=FS_LEGEND,
                           handlelength=1.6, labelspacing=0.2, borderpad=0.3,
                           borderaxespad=0.3, handletextpad=0.4, **kw)


def bracket(ax, d: dict, eta: int, y: float, pt: float):
    """Guides from the star and PGE at `eta` up to y, an arrow between them and the
    rejection difference above; returns (text, segments in pixels, difference in pp)."""
    m = d["ps"]
    (q,) = [q for q in d["pge"] if q["eta"] == eta]
    gap = m["reject_pct"] - q["reject_pct"]
    if abs(gap - 100 * (q["accepted"] - m["accepted"]) / d["shots"]) > 1e-9:
        raise ValueError("rejection difference does not match the raw counts")
    tr = ax.transData
    up = lambda x, y0, r: tr.inverted().transform(tr.transform((x, y0)) + (0, r * pt))[1]  # noqa
    y_star, y_q = up(m["reject_pct"], m["ler"], STAR_MS / 2 + 0.3), \
        up(q["reject_pct"], q["ler"], MS / 2 + 0.4)
    guide = dict(color=ps.INK_SECONDARY, lw=0.45, ls=(0, (1.6, 1.2)), zorder=8)
    ax.plot([m["reject_pct"]] * 2, [y_star, y * 1.06], **guide)
    ax.plot([q["reject_pct"]] * 2, [y_q, y * 1.06], **guide)
    ax.annotate("", xy=(q["reject_pct"], y), xytext=(m["reject_pct"], y),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=ps.INK, mutation_scale=4.5,
                                shrinkA=0, shrinkB=0), zorder=8)
    txt = ax.annotate(f"{gap:.1f} pp less rejection", ((q["reject_pct"] + m["reject_pct"]) / 2, y),
                      xytext=(0, 1.3), textcoords="offset points", fontsize=FS_LEGEND,
                      ha="center", va="bottom", color=ps.INK, zorder=8)
    segs = [(tr.transform((m["reject_pct"], y_star)), tr.transform((m["reject_pct"], y * 1.06))),
            (tr.transform((q["reject_pct"], y_q)), tr.transform((q["reject_pct"], y * 1.06))),
            (tr.transform((q["reject_pct"], y)), tr.transform((m["reject_pct"], y)))]
    return txt, segs, gap


def build_ler(data: dict, bracket_y: float):
    fig = plt.figure(figsize=(ps.COLUMN_WIDTH, 1.9))
    pt = fig.dpi / 72
    gs = fig.add_gridspec(1, 2, left=0.12, right=0.975, bottom=0.17, top=0.92, wspace=0.28)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for _, cell, lab, col, mk in PANEL_A:
        draw_curve(ax_a, data[cell], lab, col, mk)
    style_ler_axes(ax_a, YLIM["a"])
    ax_a.set_ylabel("LER on accepted shots", fontsize=FS_LABEL, labelpad=1.5)
    ler_legend(ax_a, loc="lower right", ncol=2, columnspacing=0.7, framealpha=0.85)
    for _, cell, lab, col, mk in PANEL_B:
        draw_curve(ax_b, data[cell], lab, col, mk)
    style_ler_axes(ax_b, YLIM["b"])
    ler_legend(ax_b, loc="upper right", framealpha=0.8)
    for ax, t in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.set_title(t, fontsize=FS_LABEL, pad=2)
    fig.canvas.draw()
    txt, segs, gap = bracket(ax_b, data[BRACKET[0]], BRACKET[1], bracket_y, pt)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    scenes = {}
    for key, ax, panel in (("a", ax_a, PANEL_A), ("b", ax_b, PANEL_B)):
        s = Scene(ax, pt)
        for _, cell, *_r in panel:
            s.add_curve(cell, data[cell])
        s.add_box(ax.get_legend().get_window_extent(rend))
        scenes[key] = s
    # the bracket itself must be clear (checked before it joins the obstacles)
    tb = txt.get_window_extent(rend)
    ok = scenes["b"].clear(tb) and not any(segs_intersect(*segs[2], a, b)
                                           for a, b, _ in scenes["b"].seg)
    scenes["b"].add_box(tb)
    for a, b in segs:
        scenes["b"].add_segment(a, b)
    return fig, (ax_a, ax_b), scenes, pt, ok, gap


def fig_ler(data: dict, out: pathlib.Path) -> tuple:
    """The lowest bracket height (scanning upward) whose text and arrow are clear."""
    for y in np.geomspace(6.5e-4, 2.0e-3, 30):
        fig, axes, scenes, pt, ok, gap = build_ler(data, y)
        if ok:
            break
        plt.close(fig)
    else:
        raise RuntimeError("no clear height for the bracket")
    labels = {}
    for key, ax in zip("ab", axes):
        cell = LABEL_CURVE[key]
        labels[key] = place_labels(ax, scenes[key], cell, data[cell], LABEL_PREF[key],
                                   NUDGE[key])
        draw_labels(ax, labels[key], pt)
    return ps.save(fig, out / "case_b_ler"), gap, y


# ---- figure 2: rounds saved per rejected shot ------------------------------------------------
def fig_rounds_saved(data: dict, out: pathlib.Path) -> pathlib.Path:
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 1.45))
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.22, top=0.96)
    etas, ymax = set(), 0.0
    for _, cell, lab, col, mk in PANEL_B:
        p = data[cell]["pge"]
        etas |= {q["eta"] for q in p}
        ymax = max(ymax, max(100 * q["saved"] for q in p))
        ax.plot([q["eta"] for q in p], [100 * q["saved"] for q in p], color=col, lw=LW,
                marker=mk, ms=MS + 0.4, mfc=col, mec=col, mew=0.3, label=lab, zorder=3)
    ax.set_xlim(-1, 52)
    ax.set_ylim(0, 5 * np.ceil(ymax / 5 + 0.6))       # modest headroom
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 20, 30, 40, 50]))
    ax.xaxis.set_minor_locator(FixedLocator(sorted(etas)))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", which="major", color=ps.GRID, lw=0.45)
    ax.tick_params(labelsize=FS_TICK, length=2.4, pad=1.5)
    ax.tick_params(which="minor", length=1.3)
    ax.set_xlabel(r"Over-grow size $\eta$", fontsize=FS_LABEL, labelpad=1.5)
    ax.set_ylabel("Rounds saved per\nrejected shot", fontsize=FS_LABEL, labelpad=1.5,
                  linespacing=0.95)
    ps.boxed_legend(ax, loc="lower center", ncol=2, fontsize=FS_LEGEND, handlelength=1.6,
                    labelspacing=0.2, borderpad=0.3, borderaxespad=0.3, handletextpad=0.4,
                    columnspacing=0.8, framealpha=0.85)
    return ps.save(fig, out / "case_b_rounds_saved")


# ---- tables ---------------------------------------------------------------------------------
def write_tables(data: dict, out: pathlib.Path):
    names = {c[1]: c[2] for c in PANEL_B}
    names.update({c[1]: f"Colour+surface 3/9, {c[2].strip('$').replace('{=}', ' = ')}"
                  for c in PANEL_A})
    panel = {c[1]: "a" for c in PANEL_A}
    for c in PANEL_B:
        panel[c[1]] = panel.get(c[1], "") + "b"
    with open(out / "ler_points.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "circuit", "cell", "view", "point", "eta", "shots", "accepted",
                    "errors", "rejected", "reject_pct", "ler_accepted", "source"])
        for cell, d in data.items():
            rows = [("direct_ps_" + MASK, "", d["ps"], f"references[{MASK}] of the sweeps")] + \
                [("pge", q["eta"], q, q["sweep"]) for q in d["pge"]]
            for kind, eta, q, src in rows:
                w.writerow([panel[cell], names[cell], cell, d["view"], kind, eta, d["shots"],
                            q["accepted"], q["errors"], q["rejected"], f"{q['reject_pct']:.6f}",
                            f"{q['ler']:.6e}", src])
    with open(out / "rounds_saved.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["circuit", "cell", "view", "eta", "rounds", "rejected", "reject_pct",
                    "mean_reject_round", "rounds_saved_pct", "early_reject_pct", "sweep"])
        for _, cell, lab, *_r in PANEL_B:
            d = data[cell]
            for q in d["pge"]:
                w.writerow([lab, cell, d["view"], q["eta"], d["rounds"], q["rejected"],
                            f"{q['reject_pct']:.6f}", f"{q['mean_round']:.6f}",
                            f"{100 * q['saved']:.4f}", f"{100 * q['early']:.4f}", q["sweep"]])
    with open(out / "direct_ps_reference.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["circuit", "cell", "view", "mask", "rounds", "accepted", "errors",
                    "rejected", "reject_pct", "ler_accepted", "mean_reject_round",
                    "rounds_saved_pct"])
        for cell, d in data.items():
            s = d["ps"]
            w.writerow([names[cell], cell, d["view"], MASK, d["rounds"], s["accepted"],
                        s["errors"], s["rejected"], f"{s['reject_pct']:.6f}", f"{s['ler']:.6e}",
                        f"{s['mean_round']:.6f}", f"{100 * s['saved']:.4f}"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "figures" / "case_b")
    ap.add_argument("--from-csv", action="store_true",
                    help="redraw the figures from the CSVs already in --out (no runs/ access)")
    a = ap.parse_args(argv)
    if a.from_csv:
        data = load_csv(a.out)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        data = load(a.runs_root, a.data_root)
    pdf, gap, y = fig_ler(data, a.out)
    print(pdf, f"(bracket {gap:.1f} pp at LER {y:.3g})")
    print(fig_rounds_saved(data, a.out))
    if not a.from_csv:
        write_tables(data, a.out)
        print("tables written to", a.out)


if __name__ == "__main__":
    main()
