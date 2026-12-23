"""Tests for experiments/lib/samples.py (sample streams) and generate/sample.py on the
real data/ instances, writing into a temporary runs root."""

from __future__ import annotations

import pathlib
import shutil
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "generate"))
from lib.instance import Instance      # noqa: E402
from lib.samples import Samples        # noqa: E402
import sample as sample_cli            # noqa: E402


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


def _stim(inst, seed, shots):
    return inst.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)


@pytest.mark.parametrize("name, seed, shots", [
    ("surface_d3r3p0.001", 7, 1000),
    ("cultivation_d3d9p0.001", 3, 300),
    ("bb_n72d6r6p0.001", 11, 500),
])
def test_get_matches_direct_stim_sample(runs_root, name, seed, shots):
    inst = Instance.load(name)
    s = Samples.get(inst, seed, shots, runs_root)
    assert s.dir == runs_root / inst.protocol / inst.name / "samples" / f"s{seed}"
    assert s.key == f"s{seed}_n{shots}" and s.shots == shots == s.available
    assert s.chunk_shots == shots and s.n_chunks == 1 and s.chunks() == [(0, 0, shots)]
    assert (s.dir / "chunk0.npz").exists() and (s.dir / "meta.json").exists()
    assert s.dets.shape == (shots, inst.n_detectors) and s.dets.dtype == bool
    assert s.obs.shape == (shots, inst.n_observables) and s.obs.dtype == bool
    dets, obs = _stim(inst, seed, shots)             # chunk 0 is sampler seed `seed`
    assert np.array_equal(s.dets, dets) and np.array_equal(s.obs, obs)
    assert np.array_equal(np.unpackbits(s.dets_packed, axis=1, bitorder="little")[:, :inst.n_detectors], dets)
    r = Samples.open(inst, seed, shots, runs_root)
    assert np.array_equal(r.dets, s.dets) and r.meta == s.meta
    with pytest.raises(FileExistsError, match="exists"):
        Samples.create(inst, seed, shots, runs_root)


def test_grow_in_chunks_and_prefix_views(runs_root):
    inst = Instance.load("surface_d3r3p0.001")
    s = Samples.get(inst, 7, 1000, runs_root)           # chunk 0 from the test above
    grown = Samples.get(inst, 7, 2500, runs_root)       # grows to 3 chunks, views 2500
    assert grown.n_chunks == 3 and grown.available == 3000 and grown.shots == 2500
    assert grown.chunks() == [(0, 0, 1000), (1, 1000, 2000), (2, 2000, 2500)]
    assert grown.key == "s7_n2500"
    # chunk k is sampler seed 7 + k with 1000 shots; a prefix view is a prefix
    d1, o1 = _stim(inst, 8, 1000)
    d2, _ = _stim(inst, 9, 1000)
    assert np.array_equal(grown.dets[1000:2000], d1) and np.array_equal(grown.obs[1000:2000], o1)
    assert np.array_equal(grown.dets[2000:], d2[:500])
    assert np.array_equal(grown.dets[:1000], s.dets)
    c1d, c1o = grown.chunk_arrays(1)
    assert np.array_equal(c1d, d1) and np.array_equal(c1o, o1)
    # ensure is append-only and idempotent
    full = Samples.open(inst, 7, None, runs_root)
    assert full.shots == 3000 and full.ensure(3000, inst) == []
    mtimes = {p.name: p.stat().st_mtime for p in full.dir.glob("chunk*.npz")}
    assert Samples.get(inst, 7, 1500, runs_root).shots == 1500
    assert {p.name: p.stat().st_mtime for p in full.dir.glob("chunk*.npz")} == mtimes
    with pytest.raises(ValueError, match="stored"):
        Samples(full.dir, 3001)
    # the view's arrays are cut at n, also for the 0-shot view
    empty = Samples(full.dir, 0)
    assert empty.dets.shape == (0, inst.n_detectors) and empty.obs.shape == (0, 1)


def test_one_stream_per_chunk_size(runs_root):
    inst = Instance.load("surface_d3r3p0.001")
    # stream 7 has chunk size 1000: another stream of that size would share shots
    with pytest.raises(FileExistsError, match="grow that stream"):
        Samples.create(inst, 8, 1000, runs_root)
    with pytest.raises(FileExistsError, match="grow that stream"):
        Samples.get(inst, 2, 1000, runs_root)
    # a different chunk size is a different draw and allowed (smoke streams)
    smoke = Samples.get(inst, 7 + 100, 40, runs_root)
    assert smoke.chunk_shots == 40 and smoke.seed == 107
    # explicit chunk size on creation
    s = Samples.get(inst, 5, 250, runs_root, chunk_shots=100)
    assert s.chunk_shots == 100 and s.n_chunks == 3 and s.shots == 250
    with pytest.raises(ValueError, match="at least 1"):
        Samples.create(inst, 6, 0, runs_root)


def test_open_rejects_other_instance_and_changed_circuit(runs_root, tmp_path):
    surface = Instance.load("surface_d3r3p0.001")
    bb = Instance.load("bb_n72d6r6p0.001")
    s = Samples(Samples.dir_for(surface, 7, runs_root))
    with pytest.raises(ValueError, match="not bb_code_memory"):
        s.check(bb)
    copy = tmp_path / "surface_code_memory" / "surface_d3r3p0.001"
    shutil.copytree(surface.dir, copy)
    with open(copy / "circuit.stim", "a") as f:
        f.write("\n# changed\n")
    changed = Instance.load(copy)
    assert changed.label == surface.label
    with pytest.raises(ValueError, match="circuit changed"):
        Samples.open(changed, 7, 1000, runs_root)
    with pytest.raises(ValueError, match="circuit changed"):
        Samples.get(changed, 7, 5000, runs_root)        # ensure checks before drawing
    assert Samples(Samples.dir_for(surface, 7, runs_root)).n_chunks == 3


def test_cli(runs_root, capsys):
    sample_cli.main(["surface_d3r3p0.001", "--seed", "5", "--shots", "450",
                     "--runs-root", str(runs_root)])
    out = capsys.readouterr().out
    assert "500 shots stored in 5 chunk(s) of 100 (200 drawn now)" in out and "first 450" in out
    assert Samples.open(Instance.load("surface_d3r3p0.001"), 5, 450, runs_root).shots == 450
    sample_cli.main(["surface_d3r3p0.001", "--seed", "21", "--shots", "60", "--chunk-shots", "30",
                     "--runs-root", str(runs_root)])
    assert "60 shots stored in 2 chunk(s) of 30 (60 drawn now)" in capsys.readouterr().out
