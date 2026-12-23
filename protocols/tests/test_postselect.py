"""Tests for protocols/magic_state_cultivation/postselect.py on the stored
cultivation_d3d9p0.001 instance."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pymatching
import pytest
import stim

PROTOCOLS = pathlib.Path(__file__).resolve().parents[1]
CULTIV = PROTOCOLS / "magic_state_cultivation"
sys.path.insert(0, str(CULTIV))
import postselect  # noqa: E402

NAME = "cultivation_d3d9p0.001"


@pytest.fixture(scope="module")
def instance():
    circuit = stim.Circuit.from_file(str(CULTIV / "stim_circuit" / f"{NAME}.stim"))
    dem = stim.DetectorErrorModel.from_file(str(CULTIV / "stim_dem" / f"{NAME}.dem"))
    return circuit, dem.flattened()


@pytest.fixture(scope="module")
def upstream(instance):
    circuit, dem = instance
    ds, sinter = postselect._import_upstream()
    task = sinter.Task(circuit=circuit, detector_error_model=dem)
    return ds, ds.CompiledDesaturationSampler.from_task(task)


def test_masks_nested_and_sized(instance):
    _, dem = instance
    m = postselect.masks(dem)
    assert tuple(m) == postselect.MASK_NAMES
    p, h, f = (set(m[k]) for k in postselect.MASK_NAMES)
    assert p <= h <= f
    assert (len(p), len(h), len(f)) == (20, 22, 26)
    assert all(0 <= d < dem.num_detectors for d in f)


def test_full_matches_upstream(instance, upstream):
    _, dem = instance
    _, sampler = upstream
    assert set(postselect.masks(dem)["full"]) == set(sampler.postselected_detectors)


def test_matchable_dem_round_trips_to_upstream_gap_dem(instance, upstream):
    circuit, dem = instance
    ds, sampler = upstream
    mdem, _ = postselect.matchable_dem(circuit, dem)
    assert mdem.num_detectors == sampler.gap_dem.num_detectors - 1 == 687
    assert mdem.num_observables == 1
    assert ds._dem_with_obs_detector(mdem) == sampler.gap_dem


def test_matchable_dem_decodes_like_upstream(instance, upstream):
    """pymatching on the derived DEM agrees with the upstream gap decoder on shots kept
    by the full mask wherever the on / off weights differ."""
    circuit, dem = instance
    _, sampler = upstream
    mdem, _ = postselect.matchable_dem(circuit, dem)
    full = postselect.masks(dem)["full"]

    dets, obs = circuit.compile_detector_sampler(seed=3).sample(
        2000, separate_observables=True)
    keep = ~dets[:, full].any(axis=1)
    dets, obs = dets[keep], obs[keep]
    assert len(dets) > 100

    pad = np.zeros((len(dets), mdem.num_detectors - dem.num_detectors), dtype=bool)
    padded = np.concatenate([dets, pad], axis=1)
    ours = pymatching.Matching.from_detector_error_model(mdem).decode_batch(padded)[:, 0]

    with_gap_det = np.concatenate([padded, np.zeros((len(dets), 1), dtype=bool)], axis=1)
    packed = np.packbits(with_gap_det, bitorder="little", axis=1)
    theirs, gaps = sampler._decode_batch_overwrite_last_byte(packed)
    decided = gaps > 1e-9
    assert decided.sum() > 100
    assert np.array_equal(ours.astype(bool)[decided], theirs.astype(bool)[decided])
    # Sanity: the decoder is not trivial on these shots.
    assert np.mean(ours.astype(bool) == obs[:, 0]) > 0.9


def test_write_and_cli(instance, tmp_path):
    circuit, dem = instance
    path = postselect.write(circuit, dem, tmp_path)
    doc = json.loads(path.read_text())
    assert doc["n_detectors"] == dem.num_detectors
    assert set(doc["masks"]) == set(postselect.MASK_NAMES)
    assert {k: len(v["detectors"]) for k, v in doc["masks"].items()} == {
        "protocol": 20, "matcher_hidden": 22, "full": 26}
    entry = doc["dems"]["matchable"]
    assert entry["requires_mask"] in doc["masks"] and entry["default_mask"] in doc["masks"]
    mdem = stim.DetectorErrorModel.from_file(str(tmp_path / entry["file"]))
    assert mdem.num_detectors == entry["n_detectors"]
    assert entry["n_virtual"] == mdem.num_detectors - dem.num_detectors == 56

    out2 = tmp_path / "cli"
    postselect.main([str(CULTIV / "stim_circuit" / f"{NAME}.stim"),
                     str(CULTIV / "stim_dem" / f"{NAME}.dem"), "--out", str(out2)])
    assert (out2 / "postselect.json").read_text() == path.read_text()
    assert (out2 / "dem_matchable.dem").read_text() == (tmp_path / "dem_matchable.dem").read_text()
