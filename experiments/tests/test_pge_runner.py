"""Tests for experiments/lib/pge_runner.py and generate/run_pge.py: small runs on the
real data/ instances into a temporary runs root, checked against the backend called directly."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "generate"))
from lib.instance import Instance                              # noqa: E402
from lib.samples import Samples                                # noqa: E402
from lib.pge_runner import CPP_COLUMNS, PGEConfig, PGERun, _backend   # noqa: E402
import run_pge                                                 # noqa: E402

SHOTS = 48


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


def _direct(inst, samples, cfg):
    """The backend called by hand, one process, no chunking."""
    import stim
    from parity_matrix_construct_jit import ParityCheckMatricesJIT
    from quantization_hardware import QuantConfig
    mod = _backend(cfg.backend)
    pcm = ParityCheckMatricesJIT.from_DEM(inst.dem(cfg.dem_name))
    cl = mod.build_clustering(pcm, quant=None if cfg.quant is None
                              else QuantConfig.fixed(*cfg.quant))
    return mod.run_batch(cl, samples.dets.astype(np.uint8),
                         over_grow_step=cfg.over_grow_step, bits_per_step=cfg.bits_per_step,
                         gap_type=cfg.gap_type, aggregate=cfg.aggregate,
                         normalize=cfg.normalize, collect_stats=True)


def test_run_name():
    cfg = PGEConfig()
    assert cfg.run_name("s7") == \
        "python_sync_hardware__prior_weight_min__ogs5_bps4__q4.16.16__s7"
    cfg = PGEConfig(backend="python_sync_global_hardware", gap_type="binary", quant=None,
                    ones=True, dem_name="matchable", normalize=True, over_grow_step=2,
                    bits_per_step=1)
    assert cfg.run_name("s1") == \
        "python_sync_global_hardware__binary_min_norm__ogs2_bps1__float__ones__demmatchable__s1"


def test_check_rejects_unsupported():
    with pytest.raises(ValueError, match="supports gap types"):
        PGEConfig(backend="python_sync_global_hardware", gap_type="prior_weight").check()
    with pytest.raises(ValueError, match="backend"):
        PGEConfig(backend="python_sync").check()
    assert PGEConfig().per_obs
    assert PGEConfig(backend="python_sync_global_hardware", gap_type="binary").per_obs
    assert not PGEConfig(gap_type="num_check").per_obs
    pytest.importorskip("pge")
    with pytest.raises(ValueError, match="supports gap types"):
        PGEConfig(backend="cpp", gap_type="hamming").check()
    PGEConfig(backend="cpp", gap_type="num_fault").check()
    assert PGEConfig(backend="cpp", gap_type="binary").per_obs
    assert PGEConfig(backend="cpp").per_obs
    assert not PGEConfig(backend="cpp", gap_type="num_fault").per_obs
    assert PGEConfig(backend="cpp").run_name("s3") == \
        "cpp__prior_weight_min__ogs5_bps4__q4.16.16__s3"


@pytest.mark.parametrize("name, cfg", [
    ("bb_n72d6r6p0.001", PGEConfig()),
    ("bb_n72d6r6p0.001", PGEConfig(backend="python_sync_global_hardware", gap_type="binary")),
    ("cultivation_d3d9p0.001", PGEConfig()),
    ("surface_d3r3p0.001", PGEConfig(gap_type="num_check", quant=None)),
])
def test_run_matches_backend(runs_root, name, cfg):
    inst = Instance.load(name)
    samples = Samples.get(inst, 3, SHOTS, runs_root)
    run = PGERun.ensure(inst, samples, cfg, runs_root)
    assert run.dir == runs_root / inst.protocol / inst.name / "pge" / cfg.run_name("s3")
    assert run.computed == [0] and (run.dir / "chunk0.npz").exists()
    assert run.gap_trajectory.shape == (SHOTS, inst.total_rounds)
    assert run.rounds == inst.total_rounds and run.shots == SHOTS == run.available
    assert run.config["pge"]["gap_type"] == cfg.gap_type
    assert run.config["sample_meta"] == samples.meta and run.config["seed"] == 3
    assert run.config["chunk_shots"] == SHOTS and run.on(samples)
    meta = run.chunk_meta(0)
    assert meta["shots"] == SHOTS and meta["rounds"] == inst.total_rounds and meta["seconds"] > 0
    assert run.seconds == meta["seconds"]

    direct = _direct(inst, samples, cfg)
    assert np.array_equal(run.final_gap, np.array([s["final_gap"] for s in direct],
                                                  dtype=np.float32))
    assert np.array_equal(run.gap_trajectory,
                          np.array([s["gap_trajectory"] for s in direct], dtype=np.float32))
    assert np.array_equal(run.arrays["n_total_logical_errors"],
                          [s["n_total_logical_errors"] for s in direct])
    assert "max_cluster_rref_rows" in run.arrays and "final_gap" not in run.arrays
    if cfg.per_obs:
        po = run.gap_per_obs_trajectory
        assert po.shape == (SHOTS, inst.total_rounds, inst.n_observables)
        assert np.array_equal(po.min(axis=2), run.gap_trajectory)   # aggregate min
    else:
        assert run.gap_per_obs_trajectory is None
    le = run.arrays["n_total_logical_errors"] > 0
    if cfg.gap_type == "prior_weight":
        # The prior-weight gap is finite exactly when a cluster has a logical error.
        assert np.array_equal(np.isfinite(run.final_gap), le)
    elif cfg.gap_type == "binary":
        assert np.array_equal(run.final_gap == -np.inf, le)
    # None-valued scalars become float32 columns with NaN.
    fr = run.arrays["first_round_logical_error_anywhere"]
    assert fr.dtype == np.float32 and np.array_equal(np.isnan(fr), ~le)


def test_workers_and_chunks_give_identical_arrays(runs_root):
    inst = Instance.load("bb_n72d6r6p0.001")
    samples = Samples.get(inst, 3, SHOTS, runs_root)
    cfg = PGEConfig(over_grow_step=2)
    one = PGERun.ensure(inst, samples, cfg, runs_root, workers=1, chunk=7)
    again = PGERun.ensure(inst, samples, cfg, runs_root)
    assert one.computed == [0] and again.computed == []          # stored chunk reused
    two = PGERun.ensure(inst, samples, cfg, runs_root, workers=2, chunk=5, force=True)
    assert two.computed == [0]
    assert sorted(one.arrays) == sorted(two.arrays)
    for k in one.arrays:
        assert np.array_equal(one.arrays[k], two.arrays[k], equal_nan=True), k


def test_grows_with_the_stream(runs_root):
    """A larger view computes only the new chunks; a prefix view of the grown run
    equals the earlier run; a folder of another configuration is refused."""
    inst = Instance.load("surface_d3r3p0.001")
    cfg = PGEConfig(gap_type="num_check", quant=None)
    small = Samples.get(inst, 3, SHOTS, runs_root)
    first = PGERun.ensure(inst, small, cfg, runs_root)
    big = Samples.get(inst, 3, 2 * SHOTS + 10, runs_root)        # 3 chunks of SHOTS
    assert big.n_chunks == 3
    grown = PGERun.ensure(inst, big, cfg, runs_root, workers=2, chunk=10)
    assert grown.computed == [1, 2] and grown.shots == 2 * SHOTS + 10 and grown.available == 3 * SHOTS
    assert np.array_equal(grown.gap_trajectory[:SHOTS], first.gap_trajectory)
    direct = _direct(inst, big, cfg)
    assert np.array_equal(grown.final_gap, np.array([s["final_gap"] for s in direct], dtype=np.float32))
    view = PGERun(grown.dir, SHOTS)
    assert view.shots == SHOTS and np.array_equal(view.final_gap, first.final_gap)
    assert PGERun(grown.dir).shots == 3 * SHOTS
    with pytest.raises(ValueError, match="stored"):
        PGERun(grown.dir, 3 * SHOTS + 1)
    # same folder name, different configuration: refused, nothing written
    (grown.dir / "config.json").write_text(json.dumps({**grown.config, "dem_n_detectors": 1}))
    with pytest.raises(ValueError, match="stored config differs in \\['dem_n_detectors'\\]"):
        PGERun.ensure(inst, big, cfg, runs_root)


def test_cli_samples_when_missing(runs_root, capsys):
    inst = Instance.load("surface_d3r3p0.001")
    assert not Samples.dir_for(inst, 9, runs_root).exists()
    run_pge.main(["surface_d3r3p0.001", "--seed", "9", "--shots", "30", "--ogs", "1",
                  "--bps", "1", "--runs-root", str(runs_root), "--workers", "2"])
    out = capsys.readouterr().out
    assert "ogs1_bps1__q4.16.16__s9" in out and "30 shots, 4 rounds, chunks computed now [0]" in out
    assert (Samples.dir_for(inst, 9, runs_root) / "chunk0.npz").exists()
    run_pge.main(["surface_d3r3p0.001", "--seed", "9", "--shots", "30", "--ogs", "1",
                  "--bps", "1", "--runs-root", str(runs_root)])
    assert "chunks computed now []" in capsys.readouterr().out
    pytest.importorskip("pge")
    run_pge.main(["surface_d3r3p0.001", "--seed", "9", "--shots", "30", "--ogs", "1",
                  "--bps", "1", "--runs-root", str(runs_root), "--backend", "cpp"])
    out = capsys.readouterr().out
    assert "cpp__prior_weight_min__ogs1_bps1__q4.16.16__s9" in out and "computed now [0]" in out
    cpp = PGERun(Samples.dir_for(inst, 9, runs_root).parent.parent / "pge"
                 / "cpp__prior_weight_min__ogs1_bps1__q4.16.16__s9")
    py = PGERun(cpp.dir.parent / "python_sync_hardware__prior_weight_min__ogs1_bps1__q4.16.16__s9")
    assert np.array_equal(cpp.gap_trajectory, py.gap_trajectory)


@pytest.mark.parametrize("name, kw, python_backend", [
    ("bb_n72d6r6p0.001", {}, "python_sync_hardware"),
    ("cultivation_d3d9p0.001", {"quant": None, "over_grow_step": 15}, "python_sync_hardware"),
    ("bb_n72d6r6p0.001", {"gap_type": "binary"}, "python_sync_global_hardware"),
    ("surface_d3r3p0.001", {"gap_type": "num_check", "quant": None, "ones": True},
     "python_sync_hardware"),
])
def test_cpp_matches_python_backend(runs_root, name, kw, python_backend):
    """cpp backend == the Python model's columns (fixed point exact, float at float32
    precision); binary compares with the global model."""
    pytest.importorskip("pge")
    inst = Instance.load(name)
    samples = Samples.get(inst, 3, SHOTS, runs_root)
    cpp_cfg = PGEConfig(backend="cpp", **kw)
    py_cfg = PGEConfig(backend=python_backend, **kw)
    cpp = PGERun.ensure(inst, samples, cpp_cfg, runs_root, workers=2)
    py = PGERun.ensure(inst, samples, py_cfg, runs_root)
    assert cpp.dir.name.startswith("cpp__") and cpp.config["pge"]["backend"] == "cpp"
    assert cpp.computed == [0] and cpp.rounds == inst.total_rounds
    assert cpp.chunk_meta(0)["shots"] == SHOTS and cpp.seconds > 0
    # the global model has no per-cluster row count
    assert set(cpp.arrays) - set(py.arrays) <= {"max_total_rref_rows"}
    exact = cpp_cfg.quant is not None
    for col in ("gap_trajectory", "gap_per_obs_trajectory", *CPP_COLUMNS):
        a, b = cpp.arrays.get(col), py.arrays.get(col)
        if col not in py.arrays:
            continue
        if col == "gap_per_obs_trajectory":
            assert (a is None) == (not cpp_cfg.per_obs) == (b is None)
            if a is None:
                continue
        assert a.dtype == b.dtype and a.shape == b.shape, col
        if exact or a.dtype != np.float32:
            assert np.array_equal(a, b, equal_nan=True), col
        else:
            assert np.array_equal(np.isfinite(a), np.isfinite(b)), col
            assert np.array_equal(a[~np.isfinite(a)], b[~np.isfinite(b)], equal_nan=True), col
            assert np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-6, atol=0), col
    if cpp_cfg.per_obs:
        assert np.array_equal(cpp.gap_per_obs_trajectory.min(axis=2), cpp.gap_trajectory)
    # threads do not change the result
    again = PGERun.ensure(inst, samples, cpp_cfg, runs_root, workers=1, force=True)
    for k in cpp.arrays:
        assert np.array_equal(cpp.arrays[k], again.arrays[k], equal_nan=True), k
