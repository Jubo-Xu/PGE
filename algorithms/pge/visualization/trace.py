"""Trace: the event-by-event record of PGE on one or more shots (plain dict, JSON, version TRACE_VERSION).

    model     n_det, n_obs, n_faults, total_rounds
              det {x, y, round}                  per detector (x, y from the DEM coordinates)
              rounds [[det ids]]                 detectors of each round, in word-bit order
              fault {det_ptr, det, weight, obs}  hyperedge CSR, prior weight (nats), observable mask
    params    over_grow_step, bits_per_step, gap_type, aggregate, normalize, quant (repr), threshold
    shots     index, fired [det ids], rounds_fed, n_steps, rejected, stuck, decided,
              decision_round, decision_step, gap, events [...]

Events (each with round = last round fed, step, gap, state):

    begin     the shot starts
    round     round, dets, fired, seeded (new cluster ids), woken (clusters whose round arrived)
    step      cluster, faults (absorbed now), merged (cluster ids), explained, finished,
              paused / unblock_round, null_vectors [{faults, weight, flip}]
    decision  rejected, stuck, null_vector (lightest logical-flipping so far, or null)
    end       all rounds fed, nothing left to grow

state     owner (cluster id per detector, -1 = none); clusters [{id, seed, phase growing |
          overgrow | done, valid, paused, unblock_round, overgrow_used, overgrow_budget, gap,
          n_null_logical, dets, boundary, faults}]
Gaps are numbers or "inf" / "-inf".  Rounds after a decision are not fed (rounds_fed < total_rounds).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np

from ..estimator import PGE, StreamStatus, pack_detectors

TRACE_VERSION = 1


def _gap(x: float) -> float | str:
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x)


def gap_value(x: float | str | None) -> float:
    """Inverse of the trace's gap encoding."""
    if isinstance(x, str):
        return float(x)
    return float("inf") if x is None else float(x)


def _ints(a: Iterable[int]) -> list[int]:
    return [int(v) for v in a]


def _detector_xy(dem: Any, coords: Any, n_det: int) -> tuple[list[float], list[float]]:
    """x, y per detector from a stim DEM, an explicit {det: coords} / (n_det, >=2)
    array, or a default layout (detector index, 0)."""
    if coords is None and dem is not None:
        coords = dem.get_detector_coordinates()
    if coords is None:
        return [float(d) for d in range(n_det)], [0.0] * n_det
    if isinstance(coords, dict):
        xs, ys = [], []
        for d in range(n_det):
            c = list(coords.get(d, []))
            xs.append(float(c[0]) if len(c) > 0 else float(d))
            ys.append(float(c[1]) if len(c) > 1 else 0.0)
        return xs, ys
    arr = np.asarray(coords, dtype=float)
    if arr.shape[0] != n_det or arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"coords must be (n_det, >=2), got {arr.shape}")
    return [float(v) for v in arr[:, 0]], [float(v) for v in arr[:, 1]]


def _model_block(est: PGE, dem: Any, coords: Any) -> dict[str, Any]:
    m = est.model
    xs, ys = _detector_xy(dem, coords, m.n_det)
    weight = np.asarray(m.weight_raw, dtype=float)
    return {
        "n_det": int(m.n_det),
        "n_obs": int(m.n_obs),
        "n_faults": int(m.n_faults),
        "total_rounds": int(m.total_rounds),
        "det": {"x": xs, "y": ys, "round": _ints(m.time_round)},
        "rounds": [_ints(m.round_dets(r)) for r in range(m.total_rounds)],
        "fault": {
            "det_ptr": _ints(m.fault_det_ptr),
            "det": _ints(m.fault_det),
            "weight": [None if math.isinf(w) else round(float(w), 6) for w in weight],
            "obs": _ints(m.obs_mask),
        },
    }


def _cluster_entry(c: dict[str, Any]) -> dict[str, Any]:
    budget = int(c["overgrow_budget"])
    if budget < 0:
        phase = "growing"
    elif c["valid"]:
        phase = "done"
    else:
        phase = "overgrow"
    return {
        "id": int(c["id"]),
        "seed": int(c["seed"]),
        "phase": phase,
        "valid": bool(c["valid"]),
        "paused": bool(c["paused"]),
        "unblock_round": int(c["unblock_round"]),
        "overgrow_budget": budget,
        "gap": _gap(float(c["gap"])),
        "n_null_logical": int(c["n_null_logical"]),
        "dets": _ints(c["dets"]),
        "boundary": _ints(c["boundary"]),
        "faults": _ints(c["faults"]),
    }


def _state(snapshot: dict[str, Any], over_grow_step: int) -> dict[str, Any]:
    clusters = []
    for c in snapshot["clusters"]:
        if not c["active"]:
            continue
        e = _cluster_entry(c)
        e["overgrow_used"] = over_grow_step - e["overgrow_budget"] if e["overgrow_budget"] >= 0 else 0
        clusters.append(e)
    return {"owner": _ints(snapshot["owner"]), "clusters": clusters}


def _null_vector(nv: dict[str, Any]) -> dict[str, Any]:
    return {"cluster": int(nv["cluster"]), "round": int(nv["round"]), "flip": int(nv["flip"]),
            "weight": float(nv["weight"]), "faults": _ints(nv["faults"])}


@dataclass
class Trace:
    """A recorded trace (see the module docstring for the layout)."""
    data: dict[str, Any]

    @property
    def model(self) -> dict[str, Any]:
        return self.data["model"]

    @property
    def params(self) -> dict[str, Any]:
        return self.data["params"]

    @property
    def shots(self) -> list[dict[str, Any]]:
        return self.data["shots"]

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.data, indent=indent, allow_nan=False, separators=(",", ":") if indent is None else None)

    def save(self, path: str | os.PathLike) -> None:
        with open(path, "w") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Trace":
        with open(path) as f:
            data = json.load(f)
        if data.get("version") != TRACE_VERSION:
            raise ValueError(f"trace version {data.get('version')!r}, expected {TRACE_VERSION}")
        return cls(data)

    @classmethod
    def from_json(cls, text: str) -> "Trace":
        data = json.loads(text)
        if data.get("version") != TRACE_VERSION:
            raise ValueError(f"trace version {data.get('version')!r}, expected {TRACE_VERSION}")
        return cls(data)

    def summary(self) -> str:
        m, p = self.model, self.params
        lines = [f"trace {self.data.get('name') or ''}: {m['n_det']} detectors, {m['n_faults']} faults, "
                 f"{m['total_rounds']} rounds; over-grow {p['over_grow_step']}, {p['gap_type']} "
                 f"threshold {p['threshold']}"]
        for s in self.shots:
            if s["decided"]:
                verdict = "stuck" if s["stuck"] else "rejected"
            else:
                verdict = "logical error flagged" if s["rejected"] else "accepted"
            lines.append(f"  shot {s['index']}: {len(s['fired'])} fired, {s['rounds_fed']}/{m['total_rounds']} rounds fed, "
                         f"{s['n_steps']} steps, {len(s['events'])} events, {verdict}"
                         + (f" at round {s['decision_round']} step {s['decision_step']}" if s["decided"] else "")
                         + f", gap {s['gap']}")
        return "\n".join(lines)


def record(est: PGE, dets: np.ndarray, *, dem: Any = None, coords: Any = None,
           threshold: float | None = None, name: str | None = None) -> Trace:
    """Record PGE on every row of ``dets`` ((shots, n_det) bool or stim b8) with batch
    pacing (verdicts == ``decode_batch`` with ``early_stop``).  ``threshold`` as for
    :meth:`PGE.stream`; detector x, y from ``dem`` or ``coords`` ({det: [x, y, ..]} or
    (n_det, >=2)), else by index."""
    m = est.model
    if threshold is None:
        threshold = 0.0 if est.gap_type == "binary" else float("nan")
    packed = pack_detectors(dets, m.n_det)
    bits = np.unpackbits(packed, axis=1, bitorder="little")[:, :m.n_det].astype(bool)
    words = est.split_rounds(packed)
    R = m.total_rounds
    ogs = est.over_grow_step
    s = est.stream(threshold, record_faults=True, record_null=True)

    shots_out = []
    for i in range(bits.shape[0]):
        fired_all = np.flatnonzero(bits[i])
        s.begin()
        st = s.state()
        events: list[dict[str, Any]] = [{"kind": "begin", "round": -1, "step": 0, "gap": _gap(s.gap),
                                         "state": _state(st, ogs)}]
        prev = st
        n_nv = 0
        decided = False
        for r in range(R):
            s.feed_round(words[r][i])
            st = s.state()
            prev_active = {c["id"] for c in prev["clusters"] if c["active"]}
            prev_paused = {c["id"] for c in prev["clusters"] if c["active"] and c["paused"]}
            seeded = [int(c["id"]) for c in st["clusters"] if c["active"] and c["id"] not in prev_active]
            woken = [int(c["id"]) for c in st["clusters"]
                     if c["active"] and c["id"] in prev_paused and not c["paused"]]
            round_dets = m.round_dets(r)
            events.append({"kind": "round", "round": r, "step": int(st["n_steps"]), "gap": _gap(s.gap),
                           "dets": _ints(round_dets), "fired": _ints(round_dets[bits[i, round_dets]]),
                           "seeded": seeded, "woken": woken, "state": _state(st, ogs)})
            prev = st
            while True:
                status = s.step(1)
                st = s.state()
                if st["n_steps"] > prev["n_steps"]:
                    events.append(_step_event(prev, st, s, ogs, n_nv))
                    n_nv = len(st["null_vectors"])
                    prev = st
                if status == StreamStatus.Decided or status == StreamStatus.Stuck:
                    nvs = st["null_vectors"]
                    best = min(nvs, key=lambda v: v["weight"]) if nvs else None
                    events.append({"kind": "decision", "round": int(st["round"]), "step": int(st["n_steps"]),
                                   "gap": _gap(s.gap), "rejected": bool(s.rejected), "stuck": bool(s.stuck),
                                   "null_vector": _null_vector(best) if best is not None else None,
                                   "state": _state(st, ogs)})
                    decided = True
                    break
                if status == StreamStatus.Idle:
                    break
            if decided:
                break
        if not decided:
            events.append({"kind": "end", "round": int(st["round"]), "step": int(st["n_steps"]),
                           "gap": _gap(s.gap), "state": _state(st, ogs)})
        shots_out.append({
            "index": i,
            "fired": _ints(fired_all),
            "rounds_fed": int(s.round) + 1,
            "n_steps": int(s.n_steps),
            "rejected": bool(s.rejected),
            "stuck": bool(s.stuck),
            "decided": bool(s.decided),
            "decision_round": int(s.decision_round),
            "decision_step": int(s.decision_step),
            "gap": _gap(s.gap),
            "events": events,
        })

    data = {
        "version": TRACE_VERSION,
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": _model_block(est, dem, coords),
        "params": {
            "over_grow_step": ogs,
            "bits_per_step": est.bits_per_step,
            "gap_type": est.gap_type,
            "aggregate": est.aggregate,
            "normalize": est.normalize,
            "quant": repr(m.quant),
            "threshold": None if math.isnan(threshold) else float(threshold),
        },
        "shots": shots_out,
    }
    return Trace(data)


def _step_event(prev: dict[str, Any], st: dict[str, Any], s: Any, ogs: int, n_nv: int) -> dict[str, Any]:
    """The growth step between two snapshots: which cluster grew, what it absorbed."""
    prev_by_id = {c["id"]: c for c in prev["clusters"] if c["active"]}
    now_by_id = {c["id"]: c for c in st["clusters"] if c["active"]}
    merged = [cid for cid in prev_by_id if cid not in now_by_id]
    grown = None
    if merged:
        grown = int(st["owner"][prev_by_id[merged[0]]["seed"]])
    else:
        for cid, c in now_by_id.items():
            p = prev_by_id.get(cid)
            if p is None or c["n_faults"] != p["n_faults"] or c["paused"] != p["paused"] \
                    or c["overgrow_budget"] != p["overgrow_budget"]:
                grown = cid
                break
    ev: dict[str, Any] = {"kind": "step", "round": int(st["round"]), "step": int(st["n_steps"]),
                          "gap": _gap(s.gap), "cluster": grown, "faults": [], "merged": _ints(merged),
                          "explained": False, "finished": False, "paused": False, "unblock_round": -1,
                          "null_vectors": [_null_vector(v) for v in st["null_vectors"][n_nv:]]}
    if grown is not None:
        c = now_by_id[grown]
        before = set(prev_by_id[grown]["faults"].tolist()) if grown in prev_by_id else set()
        for cid in merged:
            before.update(prev_by_id[cid]["faults"].tolist())
        ev["faults"] = [int(j) for j in c["faults"] if int(j) not in before]
        p = prev_by_id.get(grown)
        was_explained = p is not None and int(p["overgrow_budget"]) >= 0
        ev["explained"] = int(c["overgrow_budget"]) >= 0 and not was_explained
        ev["finished"] = bool(c["valid"]) and not (p is not None and p["valid"])
        ev["paused"] = bool(c["paused"])
        ev["unblock_round"] = int(c["unblock_round"]) if c["paused"] else -1
    ev["state"] = _state(st, ogs)
    return ev
