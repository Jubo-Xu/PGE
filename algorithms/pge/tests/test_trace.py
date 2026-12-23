"""pge.visualization.record / Trace: verdicts == decode_batch, events consistent
with the model (faults, owners, null vectors), JSON round trip."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import pge
from pge.visualization import Trace, record
from pge.visualization.trace import gap_value

from conftest import PROTOCOLS

SURFACE = PROTOCOLS / "surface_code_memory" / "stim_dem" / "surface_d3r3p0.001.dem"
CULTIVATION = PROTOCOLS / "magic_state_cultivation" / "stim_dem" / "cultivation_d3d9p0.001.dem"


def _case(stim, path, n, *, pick=4, **kw):
    """An estimator, the stim DEM and a few shots: flagged ones first."""
    dem = stim.DetectorErrorModel.from_file(path)
    est = pge.PGE(dem, **kw)
    dets = dem.compile_sampler(seed=3).sample(n)[0]
    res = est.decode_batch(dets)
    sel = list(np.flatnonzero(res.logical_error)[:pick]) + list(np.flatnonzero(~res.logical_error)[:pick])
    return est, dem, dets[sel]


def _check_consistency(tr: Trace, est: pge.PGE, dets: np.ndarray) -> None:
    m = tr.model
    det_ptr, fdet = m["fault"]["det_ptr"], m["fault"]["det"]
    n_det = m["n_det"]
    for shot in tr.shots:
        bits = dets[shot["index"]]
        assert shot["fired"] == [int(d) for d in np.flatnonzero(bits)]
        events = shot["events"]
        assert events[0]["kind"] == "begin" and events[-1]["kind"] in ("end", "decision")
        assert (events[-1]["kind"] == "decision") == shot["decided"]
        rounds = [e["round"] for e in events if e["kind"] == "round"]
        assert rounds == list(range(shot["rounds_fed"]))
        steps = [e for e in events if e["kind"] == "step"]
        assert [e["step"] for e in steps] == list(range(1, shot["n_steps"] + 1))
        absorbed: set[int] = set()
        alive: set[int] = set()
        prev_step = 0
        for e in events:
            assert e["step"] >= prev_step
            prev_step = e["step"]
            state = e["state"]
            owner = state["owner"]
            assert len(owner) == n_det
            ids = {c["id"] for c in state["clusters"]}
            for c in state["clusters"]:
                assert all(owner[d] == c["id"] for d in c["dets"])
                assert set(c["boundary"]) <= set(c["dets"])
                assert c["phase"] in ("growing", "overgrow", "done")
                assert c["valid"] == (c["phase"] == "done")
                if c["phase"] == "growing":
                    assert c["overgrow_budget"] < 0 and c["overgrow_used"] == 0
                else:
                    assert c["overgrow_used"] + c["overgrow_budget"] == tr.params["over_grow_step"]
                # the detectors of every absorbed fault belong to the cluster
                for j in c["faults"]:
                    assert all(owner[d] == c["id"] for d in fdet[det_ptr[j]:det_ptr[j + 1]])
            assert {d for d in range(n_det) if owner[d] >= 0} == {d for c in state["clusters"] for d in c["dets"]}
            if e["kind"] == "round":
                rd = m["rounds"][e["round"]]
                assert e["dets"] == rd
                assert e["fired"] == [d for d in rd if bits[d]]
                for cid in e["seeded"]:
                    c = next(c for c in state["clusters"] if c["id"] == cid)
                    assert bits[c["seed"]] and c["seed"] in rd and c["dets"] == [c["seed"]]
                assert set(e["seeded"]) <= ids and set(e["woken"]) <= ids
                alive |= set(e["seeded"])
            elif e["kind"] == "step":
                assert e["cluster"] in ids
                assert not (set(e["merged"]) & ids)          # merged clusters are gone
                assert all(cid in alive for cid in e["merged"])
                alive -= set(e["merged"])
                assert not (set(e["faults"]) & absorbed)      # a fault is absorbed once
                absorbed |= set(e["faults"])
                c = next(c for c in state["clusters"] if c["id"] == e["cluster"])
                assert set(e["faults"]) <= set(c["faults"])
                assert e["paused"] == c["paused"]
                if e["paused"]:
                    assert e["unblock_round"] > e["round"]
                for nv in e["null_vectors"]:
                    _check_null_vector(nv, m, est)
            elif e["kind"] == "decision":
                assert e["rejected"] == shot["rejected"] and e["stuck"] == shot["stuck"]
                if e["null_vector"] is not None:
                    _check_null_vector(e["null_vector"], m, est)
        final = events[-1]["state"]
        assert absorbed == {j for c in final["clusters"] for j in c["faults"]}
        assert gap_value(shot["gap"]) == gap_value(events[-1]["gap"])


def _check_null_vector(nv, m, est):
    det_ptr, fdet = m["fault"]["det_ptr"], m["fault"]["det"]
    parity = np.zeros(m["n_det"], dtype=int)
    flip = 0
    weight = 0.0
    for j in nv["faults"]:
        parity[fdet[det_ptr[j]:det_ptr[j + 1]]] ^= 1
        flip ^= m["fault"]["obs"][j]
        weight += m["fault"]["weight"][j]
    assert not parity.any()                                  # in the null space
    assert flip == nv["flip"] and flip != 0                  # logical-flipping
    if not est.model.quant.quantized:                        # trace weights are rounded to 1e-6
        assert math.isclose(weight, nv["weight"], abs_tol=1e-6 * len(nv["faults"]))


@pytest.mark.parametrize("quant", [None, (4, 8, 16, 16)])
def test_surface_prior_weight(stim, quant):
    est, dem, dets = _case(stim, SURFACE, 400, over_grow_step=5, bits_per_step=4, quant=quant)
    tr = record(est, dets, dem=dem, name="surface")
    ref = est.decode_batch(dets, stats=True)
    assert len(tr.shots) == len(dets) and tr.params["threshold"] is None
    for s, shot in enumerate(tr.shots):
        assert not shot["decided"] and shot["rounds_fed"] == est.total_rounds
        assert shot["rejected"] == bool(ref.logical_error[s])
        assert gap_value(shot["gap"]) == pytest.approx(ref.gap[s], rel=1e-12)
        assert shot["n_steps"] == ref.stats["n_steps"][s]
    _check_consistency(tr, est, dets)
    # detector coordinates come from the DEM
    coords = dem.get_detector_coordinates()
    assert tr.model["det"]["x"] == [coords[d][0] for d in range(est.n_det)]
    assert tr.model["det"]["round"] == [int(r) for r in est.model.time_round]
    # flagged shots show their null vectors and pass through all phases
    flagged = [s for s in tr.shots if s["rejected"]]
    assert flagged
    for shot in flagged:
        steps = [e for e in shot["events"] if e["kind"] == "step"]
        assert any(e["null_vectors"] for e in steps)
        assert any(e["explained"] for e in steps) and any(e["finished"] for e in steps)


def test_cultivation_binary_early_reject(stim):
    est, dem, dets = _case(stim, CULTIVATION, 40, pick=3, over_grow_step=15, bits_per_step=4, gap_type="binary")
    tr = record(est, dets, dem=dem)
    ref = est.decode_batch(dets, threshold=0.0, early_stop=True)
    assert tr.params["threshold"] == 0.0
    for s, shot in enumerate(tr.shots):
        assert shot["rejected"] == bool(ref.gap[s] == -np.inf) == shot["decided"]
        if shot["decided"]:
            assert shot["decision_round"] == ref.termination_round[s] == shot["rounds_fed"] - 1
            dec = shot["events"][-1]
            assert dec["kind"] == "decision" and dec["null_vector"] is not None
        else:
            assert shot["rounds_fed"] == est.total_rounds and shot["events"][-1]["kind"] == "end"
    assert any(s["rounds_fed"] < est.total_rounds for s in tr.shots)      # an early reject
    _check_consistency(tr, est, dets)
    # pauses: a cluster waiting for a later round is woken by that round
    for shot in tr.shots:
        waiting = {}
        for e in shot["events"]:
            if e["kind"] == "step" and e["paused"]:
                waiting[e["cluster"]] = e["unblock_round"]
            elif e["kind"] == "round":
                for cid in e["woken"]:
                    assert waiting.pop(cid) <= e["round"]


def test_json_round_trip_and_layout_fallback(stim, tmp_path):
    est, dem, dets = _case(stim, SURFACE, 100, pick=1, over_grow_step=2, bits_per_step=1)
    tr = record(est, dets)                      # no coordinates: index layout
    assert tr.model["det"]["x"] == list(map(float, range(est.n_det)))
    text = tr.to_json()
    assert "Infinity" not in text and "NaN" not in text
    json.loads(text)
    assert Trace.from_json(text).data == tr.data
    tr.save(tmp_path / "t.json")
    assert Trace.load(tmp_path / "t.json").data == tr.data
    assert "shot 0" in tr.summary()
    with pytest.raises(ValueError, match="coords"):
        record(est, dets, coords=np.zeros((3, 2)))
    bad = dict(tr.data, version=99)
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="version"):
        Trace.load(tmp_path / "bad.json")
