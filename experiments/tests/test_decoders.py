"""Tests for experiments/lib/decoders.py and generate/run_decoder.py on the
real data/ instances, into a temporary runs root.

Run from the repo root:
    python -m pytest -q experiments/tests/test_decoders.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "generate"))
from lib.instance import Instance                                     # noqa: E402
from lib.samples import Samples                                       # noqa: E402
from lib.decoders import (DECODERS, DecodeConfig, DecodeRun,          # noqa: E402
                          dem_with_obs_detector, make_decoder)
import run_decoder                                                    # noqa: E402

SHOTS = 400


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


def _samples(name, runs_root, shots=SHOTS):
    inst = Instance.load(name)
    return inst, Samples.get(inst, 3, shots, runs_root)


def test_defaults_and_resolve():
    cult = Instance.load("cultivation_d3d9p0.001")
    bb = Instance.load("bb_n72d6r6p0.001")
    assert DecodeConfig("pymatching").resolve(cult) == ("matchable", "full")
    assert DecodeConfig("pymatching", mask="matcher_hidden").resolve(cult) == \
        ("matchable", "matcher_hidden")
    assert DecodeConfig("pymatching").resolve(bb) == ("raw", "none")
    assert DecodeConfig("tesseract").resolve(cult) == ("raw", "none")
    assert DecodeConfig("bposd", mask="protocol").resolve(cult) == ("raw", "protocol")
    with pytest.raises(ValueError, match="requires mask"):
        DecodeConfig("pymatching", mask="protocol").resolve(cult)
    with pytest.raises(KeyError, match="unknown postselect mask"):
        DecodeConfig("bposd", mask="full").resolve(bb)
    with pytest.raises(KeyError, match="no DEM"):
        DecodeConfig("bposd", dem_name="matchable").resolve(bb)
    with pytest.raises(KeyError, match="unknown decoder"):
        DecodeConfig("nope").resolve(bb)
    with pytest.raises(ValueError, match="unknown params"):
        make_decoder("tesseract", bb, nope=1)
    assert DecodeConfig("tesseract", params=(("det_beam", 30),)).run_name(bb, "s3",
                                                                          "det_beam30") == \
        "tesseract__demraw__masknone__det_beam30__s3"


@pytest.mark.parametrize("decoder", sorted(DECODERS))
def test_surface_all_decoders(runs_root, decoder):
    if decoder == "chromobius":
        pytest.skip("chromobius needs colour-annotated detectors; see test_chromobius_color_code")
    inst, samples = _samples("surface_d3r3p0.001", runs_root)
    run = DecodeRun.ensure(inst, samples, DecodeConfig(decoder), runs_root)
    assert run.dir.name == f"{decoder}__demraw__masknone__s3"
    assert run.predictions.shape == run.error.shape == (SHOTS, 1)
    assert run.decoded.all() and not run.reject.any()
    assert np.array_equal(run.error, run.predictions ^ samples.obs)
    assert run.error.mean() < 0.03            # d=3 memory at p=1e-3: a few percent at most
    if DECODERS[decoder].soft_name is None:
        assert run.soft is None and run.config["soft_name"] is None
    else:
        assert run.soft.shape == (SHOTS,) and np.isfinite(run.soft).all()
        assert run.config["soft_name"] == DECODERS[decoder].soft_name
    # Usable gaps: the complementary gap (higher = better) and the cluster norm
    # fraction (lower = better); mle_cost is a by-product.
    assert run.config["soft_is_gap"] == (decoder in ("pymatching_gap", "bplsd_cluster"))
    assert run.config["soft_higher_is_better"] == (decoder != "bplsd_cluster")


def test_chromobius_color_code(runs_root):
    import chromobius
    inst, samples = _samples("color_d5r5p0.001", runs_root)
    run = DecodeRun.ensure(inst, samples, DecodeConfig("chromobius"), runs_root, workers=2,
                           chunk=100)
    assert run.dir.name == "chromobius__demraw__masknone__s3"
    assert run.predictions.shape == (SHOTS, 1) and run.decoded.all()
    assert run.soft is None and run.config["soft_name"] is None
    assert not run.config["soft_is_gap"]
    assert run.error.mean() < 0.03
    dec = chromobius.compile_decoder_for_dem(inst.dem())
    by_hand = dec.predict_obs_flips_from_dets_bit_packed(
        np.packbits(samples.dets, axis=1, bitorder="little"))
    assert np.array_equal(run.predictions[:, 0],
                          np.unpackbits(by_hand, axis=1, bitorder="little")[:, 0].astype(bool))
    with pytest.raises(ValueError, match="4th identifying the basis and color"):
        make_decoder("chromobius", Instance.load("surface_d3r3p0.001"))


def test_bplsd_cluster_matches_upstream(runs_root):
    inst, samples = _samples("bb_n72d6r6p0.001", runs_root, shots=120)
    run = DecodeRun.ensure(inst, samples, DecodeConfig("bplsd_cluster"), runs_root, workers=2,
                           chunk=30)
    assert run.dir.name == "bplsd_cluster__demraw__masknone__s3"
    assert run.predictions.shape == (120, 12)
    assert run.error.any(axis=1).mean() < 0.1
    q = run.soft
    assert q.shape == (120,) and (q >= 0).all() and (q <= 1).all()
    quiet = ~samples.dets.any(axis=1)
    assert (q[quiet] == 0).all() and (q[~quiet] > 0).any()
    # Same answer as the upstream decoder called by hand on the same matrices.
    sys.path.insert(0, str(REPO / "postselectors" / "ldpc_post_selection" / "upstream" / "src"))
    from ldpc_post_selection import SoftOutputsBpLsdDecoder
    from ldpc_post_selection.stim_tools import dem_to_parity_check
    from ldpc_post_selection.cluster_tools import compute_cluster_norm_fraction
    H, obs, p = dem_to_parity_check(inst.dem(), merge_duplicates=True)
    dec = SoftOutputsBpLsdDecoder(H=H, p=p, obs_matrix=obs, max_iter=30, bp_method="minimum_sum",
                                  lsd_method="LSD_0")
    od = obs.toarray().astype(int)
    for i in np.where(~quiet)[0][:20]:
        fp, _, _, out = dec.decode(samples.dets[i].astype(np.uint8))
        assert np.array_equal(run.predictions[i], (od @ np.asarray(fp).astype(int)) % 2)
        assert np.isclose(q[i], compute_cluster_norm_fraction(out["cluster_llrs"], 2.0))
    # The size variant is a different run with different values.
    size = DecodeRun.ensure(inst, samples, DecodeConfig("bplsd_cluster", params=(("method", "size"),)),
                            runs_root)
    assert size.dir.name == "bplsd_cluster__demraw__masknone__methodsize__s3"
    assert not np.allclose(size.soft[~quiet], q[~quiet])
    assert np.array_equal(size.predictions, run.predictions)


def test_pymatching_gap_agrees_with_plain(runs_root):
    inst, samples = _samples("surface_d3r3p0.001", runs_root)
    plain = DecodeRun(runs_root / inst.protocol / inst.name / "decode"
                      / "pymatching__demraw__masknone__s3")
    gap = DecodeRun(runs_root / inst.protocol / inst.name / "decode"
                    / "pymatching_gap__demraw__masknone__s3")
    decided = gap.soft > 1e-6
    assert decided.sum() > SHOTS // 2
    assert np.array_equal(plain.predictions[decided], gap.predictions[decided])
    # The obs detector construction matches the upstream one on the matchable DEM.
    cult = Instance.load("cultivation_d3d9p0.001")
    sys.path.insert(0, str(REPO / "protocols" / "magic_state_cultivation"))
    import postselect as writer
    ds, _ = writer._import_upstream()
    assert dem_with_obs_detector(cult.dem("matchable")) == \
        ds._dem_with_obs_detector(cult.dem("matchable"))


def test_bb_bposd_and_tesseract(runs_root):
    inst, samples = _samples("bb_n72d6r6p0.001", runs_root, shots=120)
    for decoder in ("bposd", "tesseract"):
        run = DecodeRun.ensure(inst, samples, DecodeConfig(decoder), runs_root, workers=2,
                               chunk=25)
        assert run.predictions.shape == (120, 12)
        assert run.error.any(axis=1).mean() < 0.1
    with pytest.raises(ValueError, match="exactly one observable"):
        make_decoder("pymatching_gap", inst)


def test_cultivation_pymatching_under_full(runs_root):
    inst, samples = _samples("cultivation_d3d9p0.001", runs_root)
    run = DecodeRun.ensure(inst, samples, DecodeConfig("pymatching"), runs_root)
    assert run.config["dem"] == "matchable" and run.config["mask"] == "full"
    assert run.config["dem_n_detectors"] == 687
    assert np.array_equal(run.reject, inst.postselect.reject_flags(samples.dets, "full"))
    assert np.array_equal(run.decoded, ~run.reject)
    assert 0 < run.decoded.sum() < SHOTS
    assert not run.predictions[run.reject].any()
    # Same answer as pymatching called by hand on the padded kept shots.
    import pymatching
    m = pymatching.Matching.from_detector_error_model(inst.dem("matchable"))
    kept = inst.postselect.pad_detectors(samples.dets[run.decoded], "matchable")
    assert np.array_equal(run.predictions[run.decoded][:, 0], m.decode_batch(kept)[:, 0])
    # Kept shots decode well; raw shots mostly do not carry a usable magic state.
    assert run.error[run.decoded].mean() < 0.05
    # decode_all is refused on a DEM that requires a mask (rejected shots have
    # no perfect matching there) and allowed on the raw DEM.
    with pytest.raises(ValueError, match="decode_all"):
        DecodeConfig("pymatching", decode_all=True).resolve(inst)
    assert DecodeConfig("bposd", mask="protocol", decode_all=True).resolve(inst) == \
        ("raw", "protocol")


def test_decode_all_on_raw(runs_root):
    inst, samples = _samples("cultivation_d3d9p0.001", runs_root, shots=40)
    kept = DecodeRun.ensure(inst, samples, DecodeConfig("bposd", mask="protocol"), runs_root)
    run_all = DecodeRun.ensure(inst, samples,
                               DecodeConfig("bposd", mask="protocol", decode_all=True),
                               runs_root)
    assert run_all.dir.name == "bposd__demraw__maskprotocol__all__s3"
    assert run_all.decoded.all() and not kept.decoded[kept.reject].any()
    assert np.array_equal(run_all.reject, kept.reject)
    assert np.array_equal(run_all.predictions[kept.decoded], kept.predictions[kept.decoded])


def test_workers_agree_and_force(runs_root):
    inst, samples = _samples("surface_d3r3p0.001", runs_root)
    cfg = DecodeConfig("tesseract", params=(("det_beam", 10),))
    one = DecodeRun.ensure(inst, samples, cfg, runs_root, workers=1, chunk=33)
    assert one.dir.name == "tesseract__demraw__masknone__det_beam10__s3"
    assert one.computed == [0] and DecodeRun.ensure(inst, samples, cfg, runs_root).computed == []
    two = DecodeRun.ensure(inst, samples, cfg, runs_root, workers=2, chunk=50, force=True)
    assert two.computed == [0]
    for k in one.arrays:
        assert np.array_equal(one.arrays[k], two.arrays[k], equal_nan=True), k


def test_cli(runs_root, capsys):
    run_decoder.main(["bb_n72d6r6p0.001", "--seed", "3", "--shots", "120", "--decoder", "bposd",
                      "--param", "max_iter=10", "--runs-root", str(runs_root),
                      "--workers", "2"])
    out = capsys.readouterr().out
    assert "bposd__demraw__masknone__max_iter10__s3" in out
    assert "decoded 120 on DEM 'raw'" in out
