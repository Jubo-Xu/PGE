"""The one-time migration (experiments/tools/migrate_streams.py) on a fabricated
legacy layout: per-(seed, shots) sample files and run folders become streams and
chunked runs that the current library loads, byte for byte; bad layouts are
skipped untouched; the result is idempotent."""

from __future__ import annotations

import json
import pathlib
import shutil
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "tools"))
from lib.instance import Instance                      # noqa: E402
from lib.samples import Samples, circuit_sha256        # noqa: E402
from lib.pge_runner import PGERun                      # noqa: E402
from lib.decoders import DecodeRun                     # noqa: E402
import migrate_streams                                 # noqa: E402

NAME = "surface_d3r3p0.001"
N = 50
PGE = "python_sync_hardware__prior_weight_min__ogs5_bps4__float"
DEC = "pymatching__demraw__masknone"


def _legacy_sample(inst, cell, seed, shots):
    dets, obs = inst.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True,
                                                                        bit_packed=True)
    meta = {"instance": inst.label, "seed": seed, "shots": shots, "n_detectors": inst.n_detectors,
            "n_observables": inst.n_observables, "circuit_sha256": circuit_sha256(inst),
            "created": "2026-11-01"}
    (cell / "samples").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cell / "samples" / f"s{seed}_n{shots}.npz", dets=dets, obs=obs, meta=json.dumps(meta))
    return meta


def _legacy_run(cell, kind, prefix, seed, shots, smeta, arrays, extra):
    d = cell / kind / f"{prefix}__s{seed}_n{shots}"
    d.mkdir(parents=True)
    config = {"instance": smeta["instance"], "sample": f"s{seed}_n{shots}", "sample_meta": smeta,
              "dem": "raw", "run_name": d.name, "shots": shots, "workers": 4, "seconds": 1.5 + seed,
              "created": f"2026-11-0{seed}T00:00:00", "n_observables": 1, **extra}
    (d / "config.json").write_text(json.dumps(config))
    np.savez_compressed(d / "result.npz", **arrays)
    return d


@pytest.fixture()
def legacy(tmp_path):
    inst = Instance.load(NAME)
    rng = np.random.default_rng(0)
    cell = tmp_path / "runs" / inst.protocol / inst.name
    arrays = {}
    for seed in (1, 2, 3):
        smeta = _legacy_sample(inst, cell, seed, N)
        arrays[seed] = {"gap_trajectory": rng.normal(size=(N, 4)).astype(np.float32),
                        "n_total_clusters": rng.integers(0, 5, size=N)}
        _legacy_run(cell, "pge", PGE, seed, N, smeta,
                    arrays[seed], {"pge": {"over_grow_step": 5}, "rounds": 4, "columns": ["a"]})
        if seed == 1:
            _legacy_run(cell, "decode", DEC, seed, N, smeta,
                        {"predictions": np.zeros((N, 1), bool), "error": np.zeros((N, 1), bool),
                         "reject": np.zeros(N, bool), "decoded": np.ones(N, bool)},
                        {"decoder": "pymatching", "mask": "none", "n_rejected": 0, "n_decoded": N})
    smoke = _legacy_sample(inst, cell, 7, 20)                           # another chunk size
    _legacy_run(cell, "pge", PGE, 7, 20, smoke, {"gap_trajectory": np.ones((20, 4), np.float32)},
                {"pge": {"over_grow_step": 5}, "rounds": 4, "columns": ["a"]})
    (cell / "sweep" / "s1_n50").mkdir(parents=True)
    (cell / "sweep" / "s1_n50" / "A_x__masknone__ogs5.json").write_text("{}")
    return inst, tmp_path / "runs", cell, arrays


def test_dry_run_touches_nothing(legacy, capsys):
    inst, runs, cell, _ = legacy
    before = {str(p): p.stat().st_mtime for p in runs.rglob("*") if p.is_file()}
    migrate_streams.main(["--runs-root", str(runs)])
    out = capsys.readouterr().out
    assert "2 stream(s), 4 sample chunk(s), 3 run folder(s) from 5, 1 sweep dir(s)" in out
    assert "s1: chunk size 50, chunks [0, 1, 2]" in out and "s7: chunk size 20, chunks [0]" in out
    assert {str(p): p.stat().st_mtime for p in runs.rglob("*") if p.is_file()} == before


def test_apply_and_load(legacy, capsys):
    inst, runs, cell, arrays = legacy
    migrate_streams.main(["--runs-root", str(runs), "--verify", "--apply"])
    out = capsys.readouterr().out
    assert out.count("verified") == 4 and "attention" not in out
    # samples: one stream per chunk size, chunk k == stim seed stream + k, legacy files gone
    assert sorted(p.name for p in (cell / "samples").iterdir()) == ["s1", "s7"]
    s = Samples.open(inst, 1, None, runs)
    assert s.chunk_shots == N and s.n_chunks == 3 and s.meta["created"] == "2026-11-01"
    for k in range(3):
        dets, _ = inst.circuit.compile_detector_sampler(seed=1 + k).sample(N, separate_observables=True)
        assert np.array_equal(s.dets[k * N:(k + 1) * N], dets)
    with np.load(s.chunk_path(0)) as z:
        assert sorted(z.files) == ["dets", "obs"]
    assert Samples.open(inst, 7, None, runs).chunk_shots == 20
    # runs: merged into one folder per stream, arrays moved untouched, meta appended
    assert sorted(p.name for p in (cell / "pge").iterdir()) == [f"{PGE}__s1", f"{PGE}__s7"]
    run = PGERun(cell / "pge" / f"{PGE}__s1")
    assert run.shots == 3 * N and run.seed == 1 and run.chunk_shots == N
    assert run.config["sample"] == "s1" and run.config["sample_meta"] == s.meta
    assert run.config["created"] == "2026-11-01T00:00:00" and "shots" not in run.config
    assert run.config["run_name"] == f"{PGE}__s1" and run.config["pge"] == {"over_grow_step": 5}
    for k, seed in enumerate((1, 2, 3)):
        assert np.array_equal(run.gap_trajectory[k * N:(k + 1) * N], arrays[seed]["gap_trajectory"])
        assert np.array_equal(run.arrays["n_total_clusters"][k * N:(k + 1) * N], arrays[seed]["n_total_clusters"])
        m = run.chunk_meta(k)
        assert m == {"shots": N, "seconds": 1.5 + seed, "workers": 4, "created": f"2026-11-0{seed}T00:00:00",
                     "rounds": 4, "columns": ["a"]}
    assert run.seconds == pytest.approx(2.5 + 3.5 + 4.5)
    view = PGERun(run.dir, N)
    assert np.array_equal(view.final_gap, arrays[1]["gap_trajectory"][:, -1])
    dec = DecodeRun(cell / "decode" / f"{DEC}__s1")
    assert dec.shots == N and dec.decoded.all() and dec.chunk_meta(0)["n_decoded"] == N
    assert dec.config["decoder"] == "pymatching" and "n_rejected" not in dec.config
    assert not (cell / "sweep").exists() or not list((cell / "sweep").iterdir())
    # the current library grows the migrated stream and run with the stream rule
    grown = Samples.get(inst, 1, 3 * N + 10, runs)
    dets, _ = inst.circuit.compile_detector_sampler(seed=4).sample(N, separate_observables=True)
    assert grown.n_chunks == 4 and np.array_equal(grown.dets[3 * N:], dets[:10])
    # idempotent
    migrate_streams.main(["--runs-root", str(runs)])
    assert "skipped (no legacy sample files)" in capsys.readouterr().out


def test_bad_layouts_are_skipped(legacy, capsys):
    inst, runs, cell, _ = legacy
    # non-contiguous seeds of one chunk size: the cell is left alone and reported
    shutil.move(str(cell / "samples" / "s2_n50.npz"), str(cell / "samples" / "s5_n50.npz"))
    before = {str(p): p.stat().st_mtime for p in runs.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit):
        migrate_streams.main(["--runs-root", str(runs), "--apply"])
    assert "not contiguous" in capsys.readouterr().out
    assert {str(p): p.stat().st_mtime for p in runs.rglob("*") if p.is_file()} == before
    shutil.move(str(cell / "samples" / "s5_n50.npz"), str(cell / "samples" / "s2_n50.npz"))
    # merged runs whose configs disagree
    cfg_path = cell / "pge" / f"{PGE}__s2_n50" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["pge"] = {"over_grow_step": 6}
    cfg_path.write_text(json.dumps(cfg))
    before = {str(p): p.stat().st_mtime for p in runs.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit):
        migrate_streams.main(["--runs-root", str(runs), "--apply"])
    assert "disagree on their config" in capsys.readouterr().out
    assert {str(p): p.stat().st_mtime for p in runs.rglob("*") if p.is_file()} == before
