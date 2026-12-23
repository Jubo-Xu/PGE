"""Tests for experiments/lib/postselect.py: a synthetic document, then the
real cultivation one written by protocols/magic_state_cultivation/postselect.py.

Run from the repo root:
    python -m pytest -q experiments/tests/test_postselect.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import stim

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "protocols" / "magic_state_cultivation"))
from lib.postselect import Postselect, NONE   # noqa: E402

CULTIV = REPO / "protocols" / "magic_state_cultivation"
NAME = "cultivation_d3d9p0.001"


@pytest.fixture
def synthetic(tmp_path):
    (tmp_path / "derived.dem").write_text("detector D0\ndetector D1\n")
    doc = {
        "n_detectors": 6,
        "masks": {
            "a": {"detectors": [1, 3]},
            "b": {"detectors": [1, 3, 5]},
            "other": {"detectors": [5]},
        },
        "dems": {
            "derived": {"file": "derived.dem", "n_detectors": 8, "requires_mask": "a"},
            "free": {"file": "derived.dem", "n_detectors": 6},
        },
    }
    p = tmp_path / "postselect.json"
    p.write_text(json.dumps(doc))
    return Postselect.load(p)


def test_masks_by_name(synthetic):
    ps = synthetic
    assert ps.mask_names == [NONE, "a", "b", "other"]
    assert ps.mask("a").tolist() == [1, 3]
    assert ps.mask(None).size == 0 and ps.mask(NONE).size == 0
    with pytest.raises(KeyError, match="unknown postselect mask 'zzz'"):
        ps.mask("zzz")


def test_reject_flags(synthetic):
    ps = synthetic
    dets = np.zeros((4, 6), dtype=bool)
    dets[0, 1] = True      # in a and b
    dets[1, 5] = True      # in b and other only
    dets[2, 0] = True      # in no mask
    assert ps.reject_flags(dets, "a").tolist() == [True, False, False, False]
    assert ps.reject_flags(dets, "b").tolist() == [True, True, False, False]
    assert ps.reject_flags(dets, "other").tolist() == [False, True, False, False]
    assert ps.reject_flags(dets, None).tolist() == [False] * 4
    # Padded samples: extra columns are ignored.
    padded = np.concatenate([dets, np.ones((4, 3), dtype=bool)], axis=1)
    assert ps.reject_flags(padded, "a").tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        ps.reject_flags(dets[:, :5], "a")


def test_dem_path_checks_inclusion_not_name(synthetic):
    ps = synthetic
    assert ps.dem_path("derived", "a").name == "derived.dem"
    assert ps.dem_path("derived", "b").name == "derived.dem"      # superset, other name
    assert ps.dem_path("free", None).name == "derived.dem"        # no requirement
    with pytest.raises(ValueError, match="requires mask 'a'"):
        ps.dem_path("derived", "other")
    with pytest.raises(ValueError, match="requires mask 'a'"):
        ps.dem_path("derived", None)
    with pytest.raises(KeyError):
        ps.dem_path("nope", "a")


def test_pad_detectors(synthetic):
    ps = synthetic
    dets = np.ones((3, 6), dtype=bool)
    out = ps.pad_detectors(dets, "derived")
    assert out.shape == (3, 8) and out[:, 6:].sum() == 0 and out[:, :6].all()
    assert ps.pad_detectors(dets, "free") is dets
    with pytest.raises(ValueError):
        ps.pad_detectors(np.ones((3, 9), dtype=bool), "derived")


def test_none():
    ps = Postselect.none(10)
    assert ps.mask_names == [NONE]
    assert not ps.reject_flags(np.ones((5, 10), dtype=bool), None).any()
    assert ps.dems == {}


def test_bad_index_rejected(tmp_path):
    p = tmp_path / "postselect.json"
    p.write_text(json.dumps({"n_detectors": 3, "masks": {"m": {"detectors": [3]}}}))
    with pytest.raises(ValueError, match="outside"):
        Postselect.load(p)


def test_real_cultivation_document(tmp_path):
    import postselect as writer   # protocols/magic_state_cultivation/postselect.py
    circuit = stim.Circuit.from_file(str(CULTIV / "stim_circuit" / f"{NAME}.stim"))
    dem = stim.DetectorErrorModel.from_file(str(CULTIV / "stim_dem" / f"{NAME}.dem"))
    ps = Postselect.load(writer.write(circuit, dem, tmp_path))

    assert ps.n_detectors == dem.num_detectors == 631
    assert ps.mask_names == [NONE, "protocol", "matcher_hidden", "full"]
    dets = circuit.compile_detector_sampler(seed=1).sample(500)
    rej = {m: ps.reject_flags(dets, m) for m in ps.mask_names}
    assert not rej[NONE].any()
    # Nested masks reject nested shot sets.
    assert not (rej["protocol"] & ~rej["matcher_hidden"]).any()
    assert not (rej["matcher_hidden"] & ~rej["full"]).any()
    assert rej["full"].sum() > rej["protocol"].sum() > 0

    # The matchable DEM: usable under full, and under matcher_hidden, not under protocol.
    path = ps.dem_path("matchable", "full")
    assert ps.dem_path("matchable", "matcher_hidden") == path
    with pytest.raises(ValueError):
        ps.dem_path("matchable", "protocol")
    mdem = stim.DetectorErrorModel.from_file(str(path))
    padded = ps.pad_detectors(dets, "matchable")
    assert padded.shape == (500, mdem.num_detectors) == (500, 687)
    import pymatching
    pymatching.Matching.from_detector_error_model(mdem).decode_batch(padded[~rej["full"]])
