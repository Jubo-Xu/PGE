"""Static frames, videos and timelines of a trace with matplotlib (same geometry and colours as the web app).

    frame_slice(trace, shot, event, round)   one round as a 2D slice
    frames_slice(trace, shot, event)         every round of one event side by side
    frame_3d(trace, shot, event)             the 3D view (x, y, round)
    timeline(trace)                          one row per shot on a round axis
    video(trace, shot, path, view=...)       a shot's events as mp4 (ffmpeg) or gif (Pillow)

``shot`` = position in ``trace.shots``; every function takes an :class:`Options`
and an optional axes.  CLI: ``python -m pge.visualization.export --help``.
"""

from __future__ import annotations

import argparse
import math
import os
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import geometry as G
from . import palette as P
from .trace import Trace, gap_value

FONT = "DejaVu Sans"


@dataclass(frozen=True)
class Options:
    """The web app's view options."""
    future: bool = True          # draw detectors / hyperedges of rounds not yet arrived
    boundary: bool = True        # halos on boundary detectors
    labels: bool = True          # cluster labels
    nullvec: bool = True         # highlight the logical null vectors of this step
    keep_null: bool = False      # keep every logical null vector found so far
    frontier: bool = True        # syndrome frontier plane (3D)
    envelope: str = "3d"         # "3d" | "rounds" | "none": boundary of valid clusters
    background: str = "all"      # "all" | "arrived" | "none": hyperedges of the model
    colour: str = "cluster"      # "cluster" | "phase"
    round_spacing: float = 1.0   # 3D: spacing of the round planes (1 = default)
    size: float = 1.0            # marker / line scale
    labels_round_status: bool = True


# ---------------------------------------------------------------- shared per-frame state
@dataclass
class Scene:
    trace: dict[str, Any]
    shot: dict[str, Any]
    event: int
    ev: dict[str, Any]
    L: G.Layout
    rp: G.Replay
    by_id: dict[int, dict[str, Any]]
    fired: set[int]
    outlines: list[G.Outline]
    envelopes: list[G.Envelope]
    opt: Options

    def colour_of(self, c: dict[str, Any]) -> str:
        if self.opt.colour == "phase":
            return P.PHASE_COLOUR["paused"] if c["paused"] else P.PHASE_COLOUR[c["phase"]]
        return P.cluster_colour(c["id"])

    def fault_colour(self, j: int) -> str | None:
        """Colour of an absorbed hyperedge (None when free)."""
        cid = self.rp.cluster[j]
        if cid < 0:
            return None
        base = self.colour_of(self.by_id[cid])
        return P.lighter(base) if self.rp.phase[j] == 2 else base

    def is_null(self, j: int) -> bool:
        return self.opt.nullvec and j in self.rp.null_faults


def _data(trace: Trace | dict[str, Any]) -> dict[str, Any]:
    return trace.data if isinstance(trace, Trace) else trace


def _round_spacing(model: dict[str, Any], opt: Options) -> float:
    return (10 / max(model["total_rounds"] - 1, 1)) * 0.8 * opt.round_spacing


def prepare(trace: Trace | dict[str, Any], shot: int, event: int, opt: Options = Options()) -> Scene:
    """Everything a frame needs: layout, replay, clusters, envelopes."""
    t = _data(trace)
    model = t["model"]
    s = t["shots"][shot]
    event = max(0, min(len(s["events"]) - 1, event))
    ev = s["events"][event]
    L = G.layout(model, _round_spacing(model, opt))
    rp = G.replay(t, s, event, opt.keep_null)
    by_id = {c["id"]: c for c in ev["state"]["clusters"]}
    margin = 0.42 * L.nn_dist
    outlines = G.valid_outlines(model, L, rp, ev["state"]["clusters"], margin) if opt.envelope == "rounds" else []
    envelopes = (G.valid_envelopes(L, rp, ev["state"]["clusters"], margin, min(margin, 0.35 * L.round_spacing), 30)
                 if opt.envelope == "3d" else [])
    return Scene(t, s, event, ev, L, rp, by_id, set(s["fired"]), outlines, envelopes, opt)


def _detector_style(sc: Scene, d: int) -> tuple[float, str, str | None]:
    """(size factor, face colour, rim colour or None) of a detector; size 0 = hidden."""
    model, ev, opt = sc.trace["model"], sc.ev, sc.opt
    arrived = model["det"]["round"][d] <= ev["round"]
    owner = ev["state"]["owner"][d]
    if not arrived:
        return (0.55 if opt.future else 0.0), P.COLOUR["future"], None
    if d in sc.fired:
        rim = sc.colour_of(sc.by_id[owner]) if owner >= 0 else P.COLOUR["firedRim"]
        return 1.15, P.COLOUR["fired"], rim
    if owner >= 0:
        base = sc.colour_of(sc.by_id[owner])
        if sc.rp.det_phase[d] == 2:
            return 1.0, P.lighter(base), None
        return 1.15, base, None
    return 1.0, P.COLOUR["idle"], None


def _boundary_colour(sc: Scene, d: int) -> str | None:
    owner = sc.ev["state"]["owner"][d]
    if not sc.opt.boundary or owner < 0:
        return None
    c = sc.by_id.get(owner)
    return sc.colour_of(c) if c and d in c["boundary"] else None


# ---------------------------------------------------------------- slice (2D)
def frame_slice(trace: Trace | dict[str, Any], shot: int, event: int, round: int | None = None, ax=None,
                opt: Options = Options(), title: bool = True, compact: bool = False):
    """One round of one event as a 2D slice (the app's slice view).  ``round``
    None = the round the app would follow (newest round the step touched)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    sc = prepare(trace, shot, event, opt)
    model, L, rp, ev = sc.trace["model"], sc.L, sc.rp, sc.ev
    R = model["total_rounds"]
    r = G.follow_round(L, ev) if round is None else max(0, min(R - 1, round))
    sd = G.slice_data(model, L, r)
    arrived = r <= ev["round"]
    k = opt.size
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    ax.set_aspect("equal")
    ax.set_xlim(-5.8, 5.8)
    ax.set_ylim(5.8, -5.8)         # detector y grows downwards, as in the app's slice
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#d0d0ca")
    ax.set_facecolor(P.BACKGROUND)

    def seg_xy(s: int):
        return (L.seg_a[s, 0], L.seg_a[s, 2]), (L.seg_b[s, 0], L.seg_b[s, 2])

    # hyperedges of the model inside this round (free ones)
    show_bg = opt.background == "all" or (opt.background == "arrived" and arrived)
    if show_bg:
        segs = [seg_xy(s) for s in sd.segs if rp.cluster[L.seg_fault[s]] < 0]
        if segs:
            ax.add_collection(LineCollection(segs, colors=P.COLOUR["background" if arrived else "backgroundFuture"],
                                             linewidths=0.8, alpha=0.75 if arrived else 0.6, zorder=1))
    # markers of hyperedges continuing into other rounds: strongest state wins
    marks: dict[int, dict[str, Any]] = {}
    for j, d, below, above in sd.cross:
        if sc.is_null(j):
            colour, pri = P.COLOUR["nullvec"], 3
        elif rp.cluster[j] >= 0:
            colour, pri = sc.fault_colour(j), 2
        elif show_bg:
            colour, pri = P.COLOUR["background" if arrived else "backgroundFuture"], 1
        else:
            continue
        m = marks.setdefault(d, {"up": None, "up_pri": 0, "down": None, "down_pri": 0})
        if above and pri > m["up_pri"]:
            m["up"], m["up_pri"] = colour, pri
        if below and pri > m["down_pri"]:
            m["down"], m["down_pri"] = colour, pri
    off = 0.32 * k
    for d, m in marks.items():
        x, z = L.pos[d, 0], L.pos[d, 2]
        if m["up"]:
            ax.scatter([x], [z - off], marker="^", s=(42 if m["up_pri"] >= 2 else 26) * k * k, c=m["up"], linewidths=0, zorder=2)
        if m["down"]:
            ax.scatter([x], [z + off], marker="v", s=(42 if m["down_pri"] >= 2 else 26) * k * k, c=m["down"], linewidths=0, zorder=2)
    # absorbed hyperedges, then null vectors on top
    for s in sd.segs:
        j = L.seg_fault[s]
        if rp.cluster[j] < 0:
            continue
        over = rp.phase[j] == 2
        ax.add_collection(LineCollection([seg_xy(s)], colors=sc.fault_colour(j), linewidths=(2.4 if over else 3.2) * k,
                                         capstyle="round", zorder=3))
    if opt.nullvec:
        segs = [seg_xy(s) for s in sd.segs if L.seg_fault[s] in rp.null_faults]
        if segs:
            ax.add_collection(LineCollection(segs, colors=P.COLOUR["nullvec"], linewidths=4 * k, capstyle="round", zorder=4))
    hubs = {L.seg_fault[s] for s in sd.segs if L.has_hub[L.seg_fault[s]]}
    for j in hubs:
        col = P.COLOUR["nullvec"] if sc.is_null(j) else sc.fault_colour(j)
        if col:
            ax.scatter([L.hub[j, 0]], [L.hub[j, 2]], s=24 * k * k, c=col, linewidths=0, zorder=4)
    # sections of the envelopes / this round's outlines
    polys: list[tuple[list[tuple[float, float]], str]] = []
    if opt.envelope == "3d":
        for en in sc.envelopes:
            poly = G.envelope_section(en, r * L.round_spacing)
            if poly:
                polys.append((poly, sc.colour_of(sc.by_id[en.cluster])))
    elif opt.envelope == "rounds":
        polys = [(o.poly, sc.colour_of(sc.by_id[o.cluster])) for o in sc.outlines if o.round == r]
    for poly, base in polys:
        ax.add_patch(Polygon(poly, closed=True, facecolor=P.with_alpha(base, 0.24),
                             edgecolor=P.with_alpha(P.shade(base, 0.8), 0.8), linewidth=1.0 if opt.envelope == "3d" else 1.6, zorder=5))
    # detectors: halos, rims, discs
    base_s = 48 * k * k
    for d in sd.dets:
        hc = _boundary_colour(sc, d)
        if hc:
            ax.scatter([L.pos[d, 0]], [L.pos[d, 2]], s=base_s * 4.4, c=[P.with_alpha(hc, 0.28)], linewidths=0, zorder=6)
    xs, zs, sizes, faces, edges, lws = [], [], [], [], [], []
    for d in sd.dets:
        f, colour, rim = _detector_style(sc, d)
        if f == 0:
            continue
        xs.append(L.pos[d, 0]); zs.append(L.pos[d, 2]); sizes.append(base_s * f * f)
        faces.append(colour); edges.append(rim or colour); lws.append(2.2 * k if rim else 0)
    if xs:
        ax.scatter(xs, zs, s=sizes, c=faces, edgecolors=edges, linewidths=lws, zorder=7)
    # cluster labels at the centroid of the cluster's detectors in this round
    if opt.labels:
        for c in ev["state"]["clusters"]:
            ds = [d for d in c["dets"] if model["det"]["round"][d] == r]
            if not ds:
                continue
            x, z = L.pos[ds, 0].mean(), L.pos[ds, 2].mean()
            ax.annotate(G.cluster_label(c, sc.trace["params"]["over_grow_step"]), (x, z), xytext=(0, 14 * k), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, zorder=8,
                        bbox=dict(boxstyle="round,pad=0.25", fc=(1, 1, 1, 0.88), ec=sc.colour_of(c), lw=0.8))
    if title:
        status = G.round_status(r, ev, rp)
        if compact:
            status = {"last arrived \u00b7 syndrome frontier": "frontier", "never fed (early rejection)": "never fed",
                      "not yet arrived": "not yet"}.get(status, status)
        colour = "#1f1f1f" if arrived else (P.VERDICT_COLOUR["reject"] if r >= rp.aborted_from else "#9a9a94")
        ax.set_title(f"round {r + 1}/{R} \u00b7 {status}" if opt.labels_round_status else f"round {r + 1}/{R}",
                     loc="left", fontsize=8, color=colour)
    return ax


def frames_slice(trace: Trace | dict[str, Any], shot: int, event: int, rounds: Iterable[int] | str = "all",
                 ncols: int | None = None, panel: float = 2.2, opt: Options = Options()):
    """Several rounds of one event side by side (``rounds`` = "all", "fed" =
    the rounds arrived so far, or a list).  Returns the figure."""
    import matplotlib.pyplot as plt

    t = _data(trace)
    R = t["model"]["total_rounds"]
    if rounds == "all":
        rs = list(range(R))
    elif rounds == "fed":
        rs = list(range(max(1, t["shots"][shot]["events"][event]["round"] + 1)))
    else:
        rs = list(rounds)
    ncols = ncols or min(len(rs), 6)
    nrows = math.ceil(len(rs) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel * ncols, panel * nrows + 0.3), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for i, r in enumerate(rs):
        ax = axes.ravel()[i]
        ax.set_visible(True)
        frame_slice(t, shot, event, r, ax=ax, opt=opt, compact=True)
    s = t["shots"][shot]
    fig.suptitle(textwrap.fill(f"shot {s['index']} \u00b7 event {event + 1}/{len(s['events'])} \u00b7 {_event_line(t, s, event)}", 110),
                 fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def _event_line(t: dict[str, Any], s: dict[str, Any], e: int) -> str:
    """One-line description of an event (for titles)."""
    ev = s["events"][e]
    R = t["model"]["total_rounds"]
    if ev["kind"] == "begin":
        return f"shot begins, {len(s['fired'])} detectors will fire"
    if ev["kind"] == "round":
        return f"round {ev['round'] + 1}/{R} arrived, fired {len(ev['fired'])}" + (f", seeded {len(ev['seeded'])}" if ev["seeded"] else "")
    if ev["kind"] == "step":
        line = f"step {ev['step']}: C{ev['cluster']} absorbed {len(ev['faults'])}"
        if ev["merged"]:
            line += f", merged {', '.join('C%d' % c for c in ev['merged'])}"
        if ev["explained"]:
            line += ", syndrome explained"
        if ev["finished"]:
            line += ", over-grow done"
        if ev["paused"]:
            line += f", waits for round {ev['unblock_round'] + 1}"
        if ev["null_vectors"]:
            line += f", logical null vector (w {min(nv['weight'] for nv in ev['null_vectors']):.2f})"
        return line
    if ev["kind"] == "decision":
        what = "stuck" if ev["stuck"] else ("rejected" if ev["rejected"] else "decided")
        return f"{what} at round {ev['round'] + 1}/{R}, step {ev['step']}"
    return "all rounds fed, " + ("logical error flagged" if s["rejected"] else "accepted") + f", gap {G.fmt_gap(s['gap'])}"


# ---------------------------------------------------------------- 3D
def frame_3d(trace: Trace | dict[str, Any], shot: int, event: int, ax=None, opt: Options = Options(),
             elev: float = 28, azim: float = -55, title: bool = True):
    """The 3D view of one event as a static picture.  Matplotlib axes: X =
    detector x, Y = detector y, Z = round (up)."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    sc = prepare(trace, shot, event, opt)
    model, L, rp, ev = sc.trace["model"], sc.L, sc.rp, sc.ev
    R, k = model["total_rounds"], opt.size
    if ax is None:
        fig = plt.figure(figsize=(5, 4.6))
        ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.line.set_color((0, 0, 0, 0))
        axis.set_ticks([])
    ax.grid(False)
    ax.view_init(elev=elev, azim=azim)
    # explicit zorders: matplotlib's depth sort would put the plane over the clusters
    ax.computed_zorder = False

    def add(col, z):
        col.set_zorder(z)
        ax.add_collection3d(col)
    zmax = max(L.bounds["maxy"], 1e-6)
    ax.set_xlim(-5.6, 5.6); ax.set_ylim(5.6, -5.6); ax.set_zlim(-0.3 * L.round_spacing, zmax + 0.7 * L.round_spacing)
    ax.set_box_aspect((11.2, 11.2, zmax + L.round_spacing))

    def w(p):   # world (x, y=round, z) -> mpl (x, z, y)
        return (p[0], p[2], p[1])

    # round frames + labels
    frames = []
    for r in range(R):
        y = r * L.round_spacing
        sq = [(-5.6, y, -5.6), (5.6, y, -5.6), (5.6, y, 5.6), (-5.6, y, 5.6), (-5.6, y, -5.6)]
        frames += [(w(sq[i]), w(sq[i + 1])) for i in range(4)]
        text, colour = f"round {r + 1}", "#6b6b66"
        if r > ev["round"]:
            if r >= rp.aborted_from:
                text, colour = text + " (not fed)", P.VERDICT_COLOUR["reject"]
            else:
                colour = "#b5b5b0"
        ax.text(5.8, -5.6, y, text, color=colour, fontsize=6, ha="left", va="center", zorder=9)
    add(Line3DCollection(frames, colors="#d0d0ca", linewidths=0.6), 1)
    # hyperedges of the model
    if opt.background != "none":
        below, above = [], []
        for s in range(len(L.seg_fault)):
            j = L.seg_fault[s]
            if rp.cluster[j] >= 0:
                continue
            (above if L.fault_round[j] > ev["round"] else below).append((w(L.seg_a[s]), w(L.seg_b[s])))
        if below:
            add(Line3DCollection(below, colors=P.COLOUR["background"], linewidths=0.5, alpha=0.55), 2)
        if above and opt.background == "all":
            add(Line3DCollection(above, colors=P.COLOUR["backgroundFuture"], linewidths=0.5, alpha=0.3), 2)
    # syndrome frontier (before the clusters: they show through it)
    if opt.frontier:
        fy = (ev["round"] + 0.5) * L.round_spacing
        sq = [(-6.2, -6.2, fy), (6.2, -6.2, fy), (6.2, 6.2, fy), (-6.2, 6.2, fy)]
        add(Poly3DCollection([sq], facecolors=P.with_alpha(P.COLOUR["frontier"], 0.12), edgecolors=P.COLOUR["frontier"], linewidths=0.8), 3)
        label = "no round arrived yet" if ev["round"] < 0 else f"syndrome frontier: rounds 1\u2013{ev['round'] + 1} of {R} arrived"
        ax.text(-6.2, -6.2, fy, label, color="white", fontsize=6, ha="right", va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", fc=P.COLOUR["frontier"], ec="none"))
    # absorbed hyperedges and null vectors
    pre, over, pre_c, over_c, nulls, hubs = [], [], [], [], [], []
    for j in range(model["n_faults"]):
        cid = rp.cluster[j]
        is_null = sc.is_null(j)
        if cid < 0 and not is_null:
            continue
        segs = [(w(L.seg_a[s]), w(L.seg_b[s])) for s in range(L.seg_ptr[j], L.seg_ptr[j + 1])]
        if cid >= 0:
            col = sc.fault_colour(j)
            if rp.phase[j] == 2:
                over += segs; over_c += [col] * len(segs)
            else:
                pre += segs; pre_c += [col] * len(segs)
            if L.has_hub[j]:
                hubs.append((w(L.hub[j]), col))
        if is_null:
            nulls += segs
    if pre:
        add(Line3DCollection(pre, colors=pre_c, linewidths=2.6 * k, capstyle="round"), 4)
    if over:
        add(Line3DCollection(over, colors=over_c, linewidths=2.0 * k, capstyle="round"), 4)
    if nulls:
        add(Line3DCollection(nulls, colors=P.COLOUR["nullvec"], linewidths=3.4 * k, capstyle="round"), 5)
    if hubs:
        ax.scatter([h[0][0] for h in hubs], [h[0][1] for h in hubs], [h[0][2] for h in hubs], s=10 * k * k,
                   c=[h[1] for h in hubs], linewidths=0, depthshade=False, zorder=7)
    # envelopes / outlines (translucent, over the cluster tubes they enclose)
    if opt.envelope == "3d":
        for en in sc.envelopes:
            base = sc.colour_of(sc.by_id[en.cluster])
            tris = [[w(en.points[i]) for i in f] for f in en.faces]
            add(Poly3DCollection(tris, facecolors=P.with_alpha(base, 0.2), edgecolors="none"), 6)
            if en.edges:
                add(Line3DCollection([(w(en.points[u]), w(en.points[v])) for u, v in en.edges],
                                     colors=P.with_alpha(P.shade(base, 0.8), 0.5), linewidths=0.7), 6)
    elif opt.envelope == "rounds":
        for o in sc.outlines:
            base = sc.colour_of(sc.by_id[o.cluster])
            ring = [(p[0], p[1], o.y) for p in o.poly]
            add(Poly3DCollection([ring], facecolors=P.with_alpha(base, 0.22), edgecolors=P.darker(base), linewidths=1.2), 6)
    # detectors (halos as larger translucent markers, rims as thick edges)
    hx, hy, hz, hcol = [], [], [], []
    xs, ys, zs, sizes, faces, edges, lws = [], [], [], [], [], [], []
    base_s = 26 * k * k
    for d in range(model["n_det"]):
        f, colour, rim = _detector_style(sc, d)
        if f == 0:
            continue
        p = w(L.pos[d])
        hc = _boundary_colour(sc, d)
        if hc:
            hx.append(p[0]); hy.append(p[1]); hz.append(p[2]); hcol.append(P.with_alpha(hc, 0.28))
        xs.append(p[0]); ys.append(p[1]); zs.append(p[2]); sizes.append(base_s * f * f)
        faces.append(colour); edges.append(rim or colour); lws.append(1.6 * k if rim else 0)
    if hx:
        ax.scatter(hx, hy, hz, s=base_s * 4.4, c=hcol, linewidths=0, depthshade=False, zorder=7)
    ax.scatter(xs, ys, zs, s=sizes, c=faces, edgecolors=edges, linewidths=lws, depthshade=False, zorder=8)
    # cluster labels
    if opt.labels:
        for c in ev["state"]["clusters"]:
            p = L.pos[c["dets"]].mean(axis=0)
            ax.text(p[0], p[2], p[1] + 0.3, G.cluster_label(c, sc.trace["params"]["over_grow_step"]), fontsize=6, ha="center", va="bottom", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.2", fc=(1, 1, 1, 0.85), ec=sc.colour_of(c), lw=0.6))
    if title:
        ax.set_title(textwrap.fill(f"shot {sc.shot['index']} \u00b7 event {event + 1}/{len(sc.shot['events'])} \u00b7 "
                                   f"{_event_line(sc.trace, sc.shot, event)}", 78), loc="left", fontsize=8)
    return ax


# ---------------------------------------------------------------- timeline
def timeline(trace: Trace | dict[str, Any], ax=None, current: tuple[int, int] | None = None, row_height: float = 0.22):
    """One row per shot on a round axis: rounds consumed (verdict colour), a tick
    per step, a diamond at the decision; ``current`` = (shot, event) draws a cursor."""
    import matplotlib.pyplot as plt

    t = _data(trace)
    rows = G.timeline_rows(t)
    R = t["model"]["total_rounds"]
    if ax is None:
        _, ax = plt.subplots(figsize=(3.4, row_height * len(rows) + 0.6))
    for i, row in enumerate(rows):
        y = -i
        col = P.VERDICT_COLOUR[row.verdict]
        ax.barh(y, R, height=0.36, left=0, color="#e6e6e2", zorder=1)
        ax.barh(y, row.rounds_fed, height=0.36, left=0, color=col, alpha=0.35, zorder=2)
        for e, x, kind in row.ticks:
            if kind == "decision":
                ax.plot([x], [y], marker="D", ms=4.5, mfc=col, mec=col, zorder=4)
            elif kind in ("step", "merge", "null"):
                ax.plot([x, x], [y - (0.22 if kind == "step" else 0.3), y + (0.22 if kind == "step" else 0.3)],
                        color=P.COLOUR["nullvec"] if kind == "null" else col, lw=0.6 if kind == "step" else 1.6, zorder=3)
        if current and current[0] == i:
            x = row.xs[max(0, min(len(row.xs) - 1, current[1]))]
            ax.plot([x, x], [y - 0.45, y + 0.45], color=P.COLOUR["frontier"], lw=1.6, zorder=5)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([f"shot {row.index}" for row in rows], fontsize=7)
    ax.set_xticks([r + 0.5 for r in range(R)])
    ax.set_xticklabels([str(r + 1) for r in range(R)], fontsize=7)
    ax.set_xlabel("round", fontsize=7)
    ax.set_xlim(0, R)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    for r in range(R + 1):
        ax.axvline(r, color="#e4e4df", lw=0.6, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return ax


# ---------------------------------------------------------------- video
def _frame_events(shot: dict[str, Any], every: str) -> list[int]:
    ev = shot["events"]
    if every == "event":
        return list(range(len(ev)))
    keep = {"step": ("step", "decision", "end", "begin"), "round": ("round", "decision", "end", "begin")}[every]
    return [e for e, x in enumerate(ev) if x["kind"] in keep]


def video(trace: Trace | dict[str, Any], shot: int, path: str | os.PathLike, view: str = "3d", fps: float = 4,
          every: str = "event", opt: Options = Options(), dpi: int = 120, figsize: tuple[float, float] | None = None,
          elev: float = 28, azim: float = -55, hold: float = 1.0, round: int | None = None) -> Path:
    """A shot's events as a video: ``view`` "3d" | "slice", ``every`` "event" | "step" | "round",
    last frame held ``hold`` seconds; ``.gif`` via Pillow, other suffixes need ffmpeg."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import animation

    path = Path(path)
    t = _data(trace)
    s = t["shots"][shot]
    frames = _frame_events(s, every)
    if path.suffix.lower() == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        if not animation.FFMpegWriter.isAvailable():
            raise RuntimeError("ffmpeg not found: install it or write a .gif")
        writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    figsize = figsize or ((5, 4.6) if view == "3d" else (4.2, 4.4))
    fig = plt.figure(figsize=figsize)
    with writer.saving(fig, str(path), dpi):
        for n, e in enumerate(frames):
            fig.clear()
            if view == "3d":
                ax = fig.add_subplot(111, projection="3d")
                frame_3d(t, shot, e, ax=ax, opt=opt, elev=elev, azim=azim)
            else:
                ax = fig.add_subplot(111)
                frame_slice(t, shot, e, round, ax=ax, opt=opt)
                ax.text(0.0, -0.02, textwrap.fill(_event_line(t, s, e), 70), transform=ax.transAxes, fontsize=7, va="top", color="#1f1f1f")
            if view == "3d":
                fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.93)   # fixed: labels must not resize the scene
            else:
                fig.tight_layout()
            repeat = max(1, int(round_(hold * fps))) if n == len(frames) - 1 else 1
            for _ in range(repeat):
                writer.grab_frame()
    plt.close(fig)
    return path


def round_(x: float) -> int:
    return int(math.floor(x + 0.5))


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PGE trace -> figures / videos (matplotlib).")
    ap.add_argument("trace", help="trace JSON (pge.visualization.Trace.save)")
    ap.add_argument("--shot", type=int, default=0, help="position in the trace's shots (default 0)")
    ap.add_argument("--event", type=int, default=-1, help="event index (default: last)")
    ap.add_argument("--out", help="output figure (pdf / png / svg)")
    ap.add_argument("--view", choices=["3d", "slice", "slices", "timeline"], default="3d",
                    help="3d frame, one slice, every round as slices, or the multi-shot timeline")
    ap.add_argument("--round", type=int, help="slice: round (1-based); default follows the event")
    ap.add_argument("--rounds", default="all", help="slices: 'all', 'fed' or a comma list (1-based)")
    ap.add_argument("--video", help="write the shot's events as a video to this path (mp4 / gif)")
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--every", choices=["event", "step", "round"], default="event")
    ap.add_argument("--elev", type=float, default=28)
    ap.add_argument("--azim", type=float, default=-55)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--envelope", choices=["3d", "rounds", "none"], default="3d")
    ap.add_argument("--background", choices=["all", "arrived", "none"], default="all")
    ap.add_argument("--colour", choices=["cluster", "phase"], default="cluster")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--no-frontier", action="store_true")
    ap.add_argument("--keep-null", action="store_true")
    ap.add_argument("--size", type=float, default=1.0)
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trace = Trace.load(a.trace)
    opt = Options(envelope=a.envelope, background=a.background, colour=a.colour, labels=not a.no_labels,
                  frontier=not a.no_frontier, keep_null=a.keep_null, size=a.size)
    s = trace.shots[a.shot]
    e = a.event if a.event >= 0 else len(s["events"]) - 1
    if a.video:
        p = video(trace, a.shot, a.video, view="slice" if a.view in ("slice", "slices") else "3d", fps=a.fps, every=a.every,
                  opt=opt, dpi=a.dpi, elev=a.elev, azim=a.azim, round=None if a.round is None else a.round - 1)
        print(p)
    if a.out:
        if a.view == "3d":
            fig = plt.figure(figsize=(5, 4.6))
            frame_3d(trace, a.shot, e, ax=fig.add_subplot(111, projection="3d"), opt=opt, elev=a.elev, azim=a.azim)
        elif a.view == "slice":
            fig, ax = plt.subplots(figsize=(4, 4.2))
            frame_slice(trace, a.shot, e, None if a.round is None else a.round - 1, ax=ax, opt=opt)
        elif a.view == "slices":
            rounds = a.rounds if a.rounds in ("all", "fed") else [int(x) - 1 for x in a.rounds.split(",")]
            fig = frames_slice(trace, a.shot, e, rounds, opt=opt)
        else:
            fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(trace.shots) + 0.6))
            timeline(trace, ax=ax, current=(a.shot, e))
        fig.tight_layout()
        fig.savefig(a.out, dpi=a.dpi)
        print(a.out)
    if not a.video and not a.out:
        ap.error("give --out and/or --video")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
