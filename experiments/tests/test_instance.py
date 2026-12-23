"""Tests for experiments/lib/instance.py and generate/make_instance.py:
creates instances into a temporary data root (surface d3, cultivation d3d9).

Run from the repo root:
    python -m pytest -q experiments/tests/test_instance.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "generate"))
from lib.instance import Instance      # noqa: E402
import make_instance                   # noqa: E402


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="module")
def surface(data_root):
    return Instance.create("surface_code_memory", ["--d", "3", "--p", "0.001"], data_root)


@pytest.fixture(scope="module")
def cultivation(data_root):
    return Instance.create("magic_state_cultivation",
                           ["--d1", "3", "--d2", "9", "--p", "0.001"], data_root)


def test_surface_layout(surface, data_root):
    inst = surface
    assert inst.dir == data_root / "surface_code_memory" / "surface_d3r3p0.001"
    assert sorted(p.name for p in inst.dir.iterdir()) == ["circuit.stim", "dem.dem", "meta.json"]
    assert inst.label == "surface_code_memory/surface_d3r3p0.001"
    assert inst.dem_names == ["raw"]
    # 24 detectors over 4 dense rounds: 4 (first round, Z checks only), 8, 8, 4 (final data).
    assert inst.n_detectors == 24 and inst.n_observables == 1 and inst.total_rounds == 4
    assert inst.circuit.num_detectors == inst.dem().num_detectors == 24
    assert inst.meta["postselect"] is None
    assert inst.postselect.mask_names == ["none"]
    assert inst.meta["generate"] == {"script": "protocols/surface_code_memory/generate.py",
                                     "args": ["--d", "3", "--p", "0.001"]}


def test_cultivation_layout(cultivation, data_root):
    inst = cultivation
    assert inst.dir == data_root / "magic_state_cultivation" / "cultivation_d3d9p0.001"
    assert sorted(p.name for p in inst.dir.iterdir()) == [
        "circuit.stim", "dem.dem", "dem_matchable.dem", "meta.json", "postselect.json"]
    assert inst.dem_names == ["raw", "matchable"]
    assert inst.n_detectors == 631 and inst.total_rounds == 11
    assert inst.meta["dems"]["raw"]["n_faults"] == 11689
    assert inst.meta["dems"]["matchable"]["requires_mask"] == "matcher_hidden"
    assert inst.dem("matchable").num_detectors == 687
    assert inst.postselect.mask_names == ["none", "protocol", "matcher_hidden", "full"]
    assert inst.postselect.dem_path("matchable", "full") == inst.dir / "dem_matchable.dem"
    with pytest.raises(KeyError):
        inst.dem("nope")
    # Same circuit as the protocol's stored instance.
    stored = (REPO / "protocols/magic_state_cultivation/stim_circuit/cultivation_d3d9p0.001.stim")
    assert (inst.dir / "circuit.stim").read_text() == stored.read_text()


def test_fold_layout(data_root):
    inst = Instance.create("fold_surface_cultivation", ["--f", "3"], data_root)
    assert inst.dir == data_root / "fold_surface_cultivation" / "fold_f3p0.001"
    assert sorted(p.name for p in inst.dir.iterdir()) == [
        "circuit.stim", "dem.dem", "meta.json", "postselect.json"]
    assert inst.dem_names == ["raw"]
    assert inst.n_detectors == 325 and inst.n_observables == 1 and inst.total_rounds == 8
    assert inst.meta["dems"]["raw"]["n_faults"] == 4633
    assert inst.postselect.mask_names == ["none", "protocol"]
    assert len(inst.postselect.mask("protocol")) == 26
    stored = REPO / "protocols/fold_surface_cultivation/stim_circuit/fold_f3p0.001.stim"
    assert (inst.dir / "circuit.stim").read_text() == stored.read_text()


def test_load_by_folder_path_and_name(surface, cultivation, data_root):
    assert Instance.load(surface.dir).label == surface.label
    assert Instance.load("surface_code_memory/surface_d3r3p0.001", data_root).label == surface.label
    assert Instance.load("cultivation_d3d9p0.001", data_root).label == cultivation.label
    with pytest.raises(FileNotFoundError):
        Instance.load("nothing_here", data_root)


def test_create_refuses_overwrite_without_force(surface, data_root):
    with pytest.raises(FileExistsError):
        Instance.create("surface_code_memory", ["--d", "3", "--p", "0.001"], data_root)
    with pytest.raises(ValueError):
        Instance.create("surface_code_memory", ["--d", "3", "--p", "0.001", "--no-dem"], data_root)
    meta_before = json.loads((surface.dir / "meta.json").read_text())
    again = Instance.create("surface_code_memory", ["--d", "3", "--p", "0.001"], data_root,
                            force=True)
    meta_after = json.loads((again.dir / "meta.json").read_text())
    assert meta_after["dems"] == meta_before["dems"]


def test_cli(data_root, capsys):
    make_instance.main(["bb_code_memory", "--data-root", str(data_root),
                        "--", "--code", "[[72,12,6]]", "--p", "0.001"])
    out = capsys.readouterr().out
    assert "bb_n72d6r6p0.001" in out and "detectors 252" in out and "observables 12" in out
    inst = Instance.load("bb_n72d6r6p0.001", data_root)
    assert inst.n_observables == 12 and inst.total_rounds == 7
