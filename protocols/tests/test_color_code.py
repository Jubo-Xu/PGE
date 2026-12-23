"""Tests for protocols/color_code_memory/generate.py."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
import stim

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "protocols"))
sys.path.insert(0, str(REPO / "protocols" / "color_code_memory"))
import common                                                        # noqa: E402
import generate as cc                                                # noqa: E402

# (d, rounds, basis) -> (qubits, detectors, faults at p=1e-3 uniform depolarizing)
COUNTS = {(3, 3, "Z"): (13, 24, 591), (5, 5, "Z"): (37, 108, 3557), (7, 7, "Z"): (73, 288, 10744)}


@pytest.mark.parametrize("d,rounds,basis", sorted(COUNTS))
def test_counts_and_annotation(d, rounds, basis):
    a = cc.parse_args(["--d", str(d), "--rounds", str(rounds), "--p", "0.001", "--basis", basis])
    circuit = cc.build(a)
    dem = common.make_dem(circuit)
    assert (circuit.num_qubits, dem.num_detectors, dem.num_errors) == COUNTS[(d, rounds, basis)]
    assert dem.num_observables == 1
    coords = dem.get_detector_coordinates()
    assert all(len(c) == 5 for c in coords.values())
    assert {int(c[3]) for c in coords.values()} <= set(range(6))     # chromobius basis/colour
    assert len({c[2] for c in coords.values()}) == rounds + 1         # streaming rounds
    assert cc.default_name(a) == f"color_d{d}r{rounds}p0.001"


def test_chromobius_decodes():
    import chromobius
    circuit = cc.build(cc.parse_args(["--d", "5", "--p", "0.001"]))
    dec = chromobius.compile_decoder_for_dem(common.make_dem(circuit))
    dets, obs = circuit.compile_detector_sampler(seed=1).sample(
        2000, separate_observables=True, bit_packed=True)
    pred = dec.predict_obs_flips_from_dets_bit_packed(dets)
    ler = (np.unpackbits(pred, axis=1, bitorder="little")[:, :1]
           != np.unpackbits(obs, axis=1, bitorder="little")[:, :1]).mean()
    assert ler < 0.02


@pytest.mark.parametrize("basis", ["X", "Y"])
def test_other_bases(basis):
    a = cc.parse_args(["--d", "3", "--p", "0.001", "--basis", basis])
    circuit = cc.build(a)
    assert common.make_dem(circuit).num_observables == 1
    assert cc.default_name(a) == f"color_d3r3p0.001_{basis}"
    assert cc.default_name(cc.parse_args(["--d", "3", "--p", "0.001", "--noise",
                                          "circuit-level-SI1000"])) == "color_d3r3p0.001_si1000"


def test_rejects_even_distance():
    with pytest.raises(SystemExit):
        cc.parse_args(["--d", "4", "--p", "0.001"])


def test_cli_writes_files(tmp_path, capsys):
    cc.main(["--d", "3", "--p", "0.001", "--out-dir", str(tmp_path)])
    circ = tmp_path / "stim_circuit" / "color_d3r3p0.001.stim"
    dem = tmp_path / "stim_dem" / "color_d3r3p0.001.dem"
    assert circ.exists() and dem.exists()
    written = stim.Circuit.from_file(circ)
    assert written == cc.build(cc.parse_args(["--d", "3", "--p", "0.001"])).flattened()
    assert stim.DetectorErrorModel.from_file(dem).num_detectors == 24
