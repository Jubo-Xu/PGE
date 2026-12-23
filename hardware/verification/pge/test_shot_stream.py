"""test_shot_stream.py - the shot stream reproduces the grow vector sets: round
words == grow_round_word.mem bit for bit, b8 path == sampled path, expected
verdicts == the recorded steps (first step with n_logical != 0 -> reject at
its round + 1).

Run from the basic_quantum env:
    python -m pytest hardware/verification/pge/test_shot_stream.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import pytest
import stim

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import gen_shot_stream as gss  # noqa: E402

_TABLES = os.path.join(_HERE, "tables")
_GROW = os.path.join(_HERE, "grow_vectors")
_SETS = sorted(os.listdir(_GROW))


def _vec_manifest(name):
    with open(os.path.join(_GROW, name, "manifest.json")) as fh:
        return json.load(fh)


def _lines(path):
    with open(path) as fh:
        return fh.read().split("\n")[:-1]


@pytest.fixture(scope="module")
def tablesets():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = gss.TableSet(os.path.join(_TABLES, name))
        return cache[name]
    return get


def _sample(ts, man):
    dets = ts.dem().compile_sampler(seed=man["seed"]).sample(shots=man["shots"], bit_packed=False)[0]
    return np.asarray(dets, dtype=np.uint8)


@pytest.mark.parametrize("vec", _SETS)
def test_round_words_match_grow_vectors(vec, tablesets):
    man = _vec_manifest(vec)
    ts = tablesets(man["tables"])
    assert ts.total_rounds == man["total_rounds"] and ts.width == man["width"]
    ours = gss.round_words(ts, _sample(ts, man))
    disk = _lines(os.path.join(_GROW, vec, "grow_round_word.mem"))
    assert len(ours) == len(disk) == man["n_shots"] * man["total_rounds"]
    assert [int(x, 16) for x in ours] == [int(x, 2) for x in disk]


def test_b8_path_equals_sampled_path(tablesets):
    man = _vec_manifest("surface_d3_og40")
    ts = tablesets(man["tables"])
    dets = _sample(ts, man)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "dets.b8")
        stim.write_shot_data_file(data=dets.astype(bool), path=path, format="b8", num_detectors=ts.n_det)
        loaded = gss.load_dets(path, ts.n_det, None)
        first = gss.load_dets(path, ts.n_det, 7)
    assert np.array_equal(loaded, dets)
    assert np.array_equal(first, dets[:7])
    assert gss.round_words(ts, loaded) == gss.round_words(ts, dets)


def _recorded_verdicts(vec, man):
    """Per shot from the recorded ops: (reject, round + 1 of the first flagged step)."""
    ops = _lines(os.path.join(_GROW, vec, "grow_ops.mem"))
    n_logical = _lines(os.path.join(_GROW, vec, "grow_exp_n_logical.mem"))
    step_round = _lines(os.path.join(_GROW, vec, "grow_step_round.mem"))
    out, step, cur = [], 0, None
    for op in ops:
        kind = int(op, 2)
        if kind == 0:
            if cur is not None:
                out.append(cur)
            cur = (0, 0)
        elif kind == 2:
            if cur[0] == 0 and int(n_logical[step], 2) != 0:
                cur = (1, int(step_round[step], 2) + 1)
            step += 1
    out.append(cur)
    assert len(out) == man["n_shots"]
    return out


@pytest.mark.parametrize("vec", ["surface_d3_og40", "bb_r7", "cultivation_d3d9"])
def test_expected_matches_recorded_steps(vec, tablesets):
    man = _vec_manifest(vec)
    ts = tablesets(man["tables"])
    rej, rnd, summary = gss.expected(ts, _sample(ts, man), man["over_grow"], man["m"])
    ours = [(int(a, 16), int(b, 16)) for a, b in zip(rej, rnd)]
    assert ours == _recorded_verdicts(vec, man)
    assert any(r for r, _ in ours), "set has no rejected shot; test is vacuous"
    assert summary["n_rejected"] == sum(r for r, _ in ours) and summary["n_stuck"] == 0
    assert 0 < summary["slots_q9999"] <= summary["slots_max"] <= summary["max_clusters"] == ts.man["engine"]["max_clusters"]


def test_build_and_write(tablesets, tmp_path):
    man = _vec_manifest("surface_d3_og40")
    ts = tablesets(man["tables"])
    dets = _sample(ts, man)[:5]
    manifest, files = gss.build(ts, dets, {"seed": 7, "shots": 5}, man["over_grow"], None)
    gss.write(str(tmp_path), manifest, files)
    assert manifest["n_shots"] == 5 and manifest["mem_format"] == "hex"
    assert manifest["expected"]["m"] == ts.m
    assert {"n_rejected", "n_stuck", "max_clusters", "slots_max", "slots_q9999"} <= manifest["expected"].keys()
    assert manifest["file_line_counts"] == {"expected_reject": 5, "expected_round": 5,
                                            "round_word": 5 * ts.total_rounds}
    for name in files:
        assert len(_lines(str(tmp_path / f"stream_{name}.mem"))) == manifest["file_line_counts"][name]
    with pytest.raises(ValueError):
        gss.build(ts, dets[:, :-1], {}, None, None)
