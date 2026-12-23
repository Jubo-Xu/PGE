"""Geometry of a trace: the Python twin of ``app/app.js`` (``PGEViz.data``), compared by tests/test_geometry.py.

World X = detector x, Z = detector y, Y = round * round_spacing; xy centred and
scaled to 10 units; a 1-detector hyperedge is a stub, 2 a segment, >= 3 a hub plus spokes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .trace import gap_value


# ---------------------------------------------------------------- layout
@dataclass
class Layout:
    pos: np.ndarray            # (n_det, 3) world positions
    seg_a: np.ndarray          # (n_seg, 3) segment starts
    seg_b: np.ndarray          # (n_seg, 3) segment ends
    seg_fault: np.ndarray      # (n_seg,) fault of each segment
    seg_ptr: np.ndarray        # (n_faults + 1,) CSR: segments of fault j are seg_ptr[j]:seg_ptr[j+1]
    hub: np.ndarray            # (n_faults, 3) hub position (hyperedges with >= 3 detectors)
    has_hub: np.ndarray        # (n_faults,) bool
    fault_round: np.ndarray    # (n_faults,) newest round among the fault's detectors (-1: none)
    round_spacing: float
    nn_dist: float             # median nearest-neighbour distance of detectors
    bounds: dict[str, float]


def layout(model: dict[str, Any], round_spacing: float = 1.0) -> Layout:
    n, nf = model["n_det"], model["n_faults"]
    xs = np.asarray(model["det"]["x"], dtype=float)
    ys = np.asarray(model["det"]["y"], dtype=float)
    rs = np.asarray(model["det"]["round"], dtype=int)
    if n:
        extent = max(xs.max() - xs.min(), ys.max() - ys.min(), 1e-9)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    else:
        extent, cx, cy = 1e-9, 0.0, 0.0
    scale = 10 / extent
    pos = np.zeros((n, 3))
    pos[:, 0] = (xs - cx) * scale
    pos[:, 1] = rs * round_spacing
    pos[:, 2] = (ys - cy) * scale

    ptr, fdet = model["fault"]["det_ptr"], model["fault"]["det"]
    seg_a, seg_b, seg_fault = [], [], []
    hub = np.zeros((nf, 3))
    has_hub = np.zeros(nf, dtype=bool)
    fault_round = np.full(nf, -1, dtype=int)
    for j in range(nf):
        dets = fdet[ptr[j]:ptr[j + 1]]
        k = len(dets)
        if k == 0:
            continue
        fault_round[j] = int(rs[dets].max())
        if k == 1:
            d = dets[0]
            dx, dz = pos[d, 0], pos[d, 2]
            ln = math.hypot(dx, dz) or 1.0
            dx, dz = dx / ln, dz / ln
            seg_a.append(pos[d])
            seg_b.append([pos[d, 0] + 0.45 * dx, pos[d, 1] - 0.15 * round_spacing, pos[d, 2] + 0.45 * dz])
            seg_fault.append(j)
        elif k == 2:
            seg_a.append(pos[dets[0]])
            seg_b.append(pos[dets[1]])
            seg_fault.append(j)
        else:
            h = pos[dets].mean(axis=0)
            hub[j] = h
            has_hub[j] = True
            for d in dets:
                seg_a.append(h)
                seg_b.append(pos[d])
                seg_fault.append(j)
    seg_fault_arr = np.asarray(seg_fault, dtype=int)
    seg_ptr = np.zeros(nf + 1, dtype=int)
    np.add.at(seg_ptr, seg_fault_arr + 1, 1)
    seg_ptr = np.cumsum(seg_ptr)

    nn_dist = 1.0
    if n > 1:
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(d2, np.inf)
        nn = np.sort(np.sqrt(d2.min(axis=1)))
        nn_dist = float(nn[len(nn) >> 1])
    return Layout(pos, np.asarray(seg_a, dtype=float).reshape(-1, 3), np.asarray(seg_b, dtype=float).reshape(-1, 3),
                  seg_fault_arr, seg_ptr, hub, has_hub, fault_round, round_spacing, nn_dist,
                  {"minx": -5, "maxx": 5, "minz": -5, "maxz": 5, "miny": 0,
                   "maxy": (model["total_rounds"] - 1) * round_spacing})


# ---------------------------------------------------------------- replay
@dataclass
class Replay:
    """A shot's events replayed up to event ``e`` (see ``app.js`` replay)."""
    phase: np.ndarray          # (n_faults,) 0 free, 1 absorbed while growing, 2 absorbed while over-growing
    step: np.ndarray           # (n_faults,) growth step that absorbed it (-1)
    absorbed_by: np.ndarray    # (n_faults,) cluster id at absorption (-1)
    cluster: np.ndarray        # (n_faults,) current cluster id from the state (-1)
    det_phase: np.ndarray      # (n_det,) 0 untouched, 1 reached while growing (or fired + owned), 2 by over-grow only
    null_faults: set[int]      # faults of the highlighted null vectors
    highlighted: list[dict[str, Any]]
    all_null: list[dict[str, Any]]
    round: int                 # last round fed at this event
    aborted_from: int          # first round never fed (total_rounds when none)


def replay(trace: dict[str, Any], shot: dict[str, Any], e: int, keep_null: bool = False) -> Replay:
    model = trace["model"]
    nf, nd = model["n_faults"], model["n_det"]
    events = shot["events"]
    phase = np.zeros(nf, dtype=np.uint8)
    step = np.full(nf, -1, dtype=int)
    absorbed_by = np.full(nf, -1, dtype=int)
    all_null: list[dict[str, Any]] = []
    for i in range(e + 1):
        ev = events[i]
        if ev["kind"] != "step":
            continue
        pre = bool(ev["explained"]) or (ev["cluster"] is not None and any(
            c["id"] == ev["cluster"] and c["phase"] == "growing" for c in ev["state"]["clusters"]))
        for j in ev["faults"]:
            phase[j] = 1 if pre else 2
            step[j] = ev["step"]
            absorbed_by[j] = ev["cluster"]
        all_null.extend(ev["null_vectors"])
    ev = events[e]
    highlighted: list[dict[str, Any]] = []
    if ev["kind"] == "step":
        highlighted = list(ev["null_vectors"])
    elif ev["kind"] == "decision" and ev.get("null_vector"):
        highlighted = [ev["null_vector"]]
    if keep_null:
        highlighted = all_null
    null_faults = {j for nv in highlighted for j in nv["faults"]}
    cluster = np.full(nf, -1, dtype=int)
    for c in ev["state"]["clusters"]:
        cluster[c["faults"]] = c["id"]
    ptr, fdet = model["fault"]["det_ptr"], model["fault"]["det"]
    det_phase = np.zeros(nd, dtype=np.uint8)
    for j in range(nf):
        p = phase[j]
        if not p:
            continue
        for d in fdet[ptr[j]:ptr[j + 1]]:
            if p == 1 or det_phase[d] == 0:
                det_phase[d] = p
    owner = ev["state"]["owner"]
    for d in shot["fired"]:
        if owner[d] >= 0:
            det_phase[d] = 1
    aborted_from = shot["rounds_fed"] if ev["kind"] == "decision" else model["total_rounds"]
    return Replay(phase, step, absorbed_by, cluster, det_phase, null_faults, highlighted, all_null, ev["round"], aborted_from)


# ---------------------------------------------------------------- hulls
def convex_hull_2d(points: list[tuple[float, float]] | np.ndarray) -> list[tuple[float, float]]:
    """Monotone chain; counter-clockwise, no repeated points."""
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


@dataclass
class Outline:
    cluster: int
    round: int
    y: float
    poly: list[tuple[float, float]]     # [x, z] counter-clockwise


def valid_outlines(model: dict[str, Any], L: Layout, rp: Replay, clusters: list[dict[str, Any]], margin: float) -> list[Outline]:
    """Per valid cluster and round: the convex hull of its growth-phase
    detectors, each padded by a 16-point ring of radius ``margin``."""
    out: list[Outline] = []
    rs = model["det"]["round"]
    ring = [(margin * math.cos(2 * math.pi * k / 16), margin * math.sin(2 * math.pi * k / 16)) for k in range(16)]
    for c in clusters:
        if c["phase"] == "growing":
            continue
        by_round: dict[int, list[int]] = {}
        for d in c["dets"]:
            if rp.det_phase[d] == 1:
                by_round.setdefault(rs[d], []).append(d)
        for r, ds in by_round.items():
            pts = [(L.pos[d, 0] + dx, L.pos[d, 2] + dz) for d in ds for dx, dz in ring]
            out.append(Outline(c["id"], r, r * L.round_spacing, convex_hull_2d(pts)))
    return out


@dataclass
class Envelope:
    cluster: int
    points: np.ndarray     # (N, 3) padded points
    faces: np.ndarray      # (F, 3) hull triangles, counter-clockwise seen from outside
    edges: list[tuple[int, int]] = field(default_factory=list)   # feature edges (u < v)
    volume: float = 0.0


_PAD = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
                + [[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], dtype=float)
_PAD[6:] /= math.sqrt(3)


def valid_envelopes(L: Layout, rp: Replay, clusters: list[dict[str, Any]], margin: float, y_margin: float,
                    angle_deg: float = 30.0) -> list[Envelope]:
    """One 3D hull per valid cluster over its growth-phase detectors, each padded by a
    14-point polyhedron (``margin`` in x / z, ``y_margin`` along the round axis);
    feature edges = adjacent faces bending by more than ``angle_deg``."""
    from scipy.spatial import ConvexHull, QhullError

    out: list[Envelope] = []
    pad = _PAD * np.array([margin, y_margin, margin])
    cos_min = math.cos(math.radians(angle_deg))
    for c in clusters:
        if c["phase"] == "growing":
            continue
        ds = [d for d in c["dets"] if rp.det_phase[d] == 1]
        if not ds:
            continue
        pts = (L.pos[ds][:, None, :] + pad[None, :, :]).reshape(-1, 3)
        try:
            hull = ConvexHull(pts)
        except QhullError:
            continue
        faces = hull.simplices.copy()
        normals = hull.equations[:, :3]
        # orient every triangle counter-clockwise seen from outside
        for i, f in enumerate(faces):
            a, b, q = pts[f[0]], pts[f[1]], pts[f[2]]
            if np.dot(np.cross(b - a, q - a), normals[i]) < 0:
                faces[i] = [f[0], f[2], f[1]]
        owner: dict[tuple[int, int], int] = {}
        for i, f in enumerate(faces):
            for k in range(3):
                owner[(int(f[k]), int(f[(k + 1) % 3]))] = i
        edges: list[tuple[int, int]] = []
        for i, f in enumerate(faces):
            for k in range(3):
                u, w = int(f[k]), int(f[(k + 1) % 3])
                if u > w:
                    continue
                tw = owner.get((w, u))
                if tw is None:
                    continue
                if float(np.dot(normals[i], normals[tw])) < cos_min:
                    edges.append((u, w))
        out.append(Envelope(c["id"], pts, faces, edges, float(hull.volume)))
    return out


def envelope_section(en: Envelope, y: float) -> list[tuple[float, float]] | None:
    """Section of an envelope by the plane y = const: a convex [x, z] polygon
    (counter-clockwise) or None when the plane misses it."""
    P, pts = en.points, []
    for f in en.faces:
        for k in range(3):
            a, b = P[f[k]], P[f[(k + 1) % 3]]
            if (a[1] - y) * (b[1] - y) < 0:
                t = (y - a[1]) / (b[1] - a[1])
                pts.append((a[0] + t * (b[0] - a[0]), a[2] + t * (b[2] - a[2])))
            elif a[1] == y:
                pts.append((a[0], a[2]))
    if len(pts) < 3:
        return None
    poly = convex_hull_2d(pts)
    return poly if len(poly) >= 3 else None


# ---------------------------------------------------------------- slices and timeline
@dataclass
class SliceData:
    round: int
    dets: list[int]
    segs: list[int]                                   # layout segment indices of in-round hyperedges
    cross: list[tuple[int, int, bool, bool]]          # (fault, detector of this round, continues below, continues above)


def slice_data(model: dict[str, Any], L: Layout, r: int) -> SliceData:
    rs = model["det"]["round"]
    ptr, fdet = model["fault"]["det_ptr"], model["fault"]["det"]
    dets = [d for d in range(model["n_det"]) if rs[d] == r]
    segs: list[int] = []
    cross: list[tuple[int, int, bool, bool]] = []
    for j in range(model["n_faults"]):
        here = below = above = False
        for d in fdet[ptr[j]:ptr[j + 1]]:
            q = rs[d]
            if q == r:
                here = True
            elif q < r:
                below = True
            else:
                above = True
        if not here:
            continue
        if not below and not above:
            segs.extend(range(L.seg_ptr[j], L.seg_ptr[j + 1]))
        else:
            cross.extend((j, d, below, above) for d in fdet[ptr[j]:ptr[j + 1]] if rs[d] == r)
    return SliceData(r, dets, segs, cross)


def event_x(shot: dict[str, Any]) -> np.ndarray:
    """Timeline x of every event: the arrival of round r at r, the events that
    follow it spread evenly over (r, r + 1), the begin event at 0."""
    ev = shot["events"]
    xs = np.zeros(len(ev))
    i = 0
    while i < len(ev):
        r = ev[i]["round"]
        k = i
        while k < len(ev) and ev[k]["round"] == r:
            k += 1
        for q in range(i, k):
            xs[q] = 0.0 if r < 0 else r + (q - i) / (k - i)
        i = k
    return xs


@dataclass
class TimelineRow:
    shot: int
    index: int
    rounds_fed: int
    total_rounds: int
    verdict: str                      # reject | flagged | accept
    xs: np.ndarray
    ticks: list[tuple[int, float, str]]   # (event, x, kind)


def timeline_rows(trace: dict[str, Any]) -> list[TimelineRow]:
    R = trace["model"]["total_rounds"]
    rows = []
    for i, s in enumerate(trace["shots"]):
        xs = event_x(s)
        ticks = []
        for e, ev in enumerate(s["events"]):
            kind = ev["kind"]
            if kind == "step":
                kind = "null" if ev["null_vectors"] else ("merge" if ev["merged"] else "step")
            ticks.append((e, float(xs[e]), kind))
        verdict = "reject" if s["decided"] else ("flagged" if s["rejected"] else "accept")
        rows.append(TimelineRow(i, s["index"], s["rounds_fed"], R, verdict, xs, ticks))
    return rows


def follow_round(L: Layout, ev: dict[str, Any]) -> int:
    """The round a slice should show for an event: the newest round touched
    by the hyperedges a step absorbed, else the event's round."""
    if ev["kind"] == "step" and ev["faults"]:
        return int(max(L.fault_round[j] for j in ev["faults"]))
    return max(0, ev["round"])


# ---------------------------------------------------------------- text
def fmt_gap(x: float | str | None) -> str:
    v = gap_value(x)
    if v == math.inf:
        return "\u221e"
    if v == -math.inf:
        return "\u2212\u221e"
    return f"{v:.2f}"


def cluster_label(c: dict[str, Any], over_grow_step: int) -> str:
    text = f"C{c['id']}"
    if c["phase"] == "growing":
        text += " growing"
    elif c["phase"] == "overgrow":
        text += f" \u2713 valid \u00b7 over-grow {c['overgrow_used']}/{over_grow_step}"
    elif c["phase"] == "done":
        text += " \u2713 valid \u00b7 done"
    if c["paused"]:
        text += f" \u00b7 waiting round {c['unblock_round'] + 1}"
    if gap_value(c["gap"]) != math.inf:
        text += f" \u00b7 gap {fmt_gap(c['gap'])}"
    return text


def round_status(r: int, ev: dict[str, Any], rp: Replay) -> str:
    if r == ev["round"]:
        return "last arrived \u00b7 syndrome frontier"
    if r <= ev["round"]:
        return "arrived"
    if r >= rp.aborted_from:
        return "never fed (early rejection)"
    return "not yet arrived"
